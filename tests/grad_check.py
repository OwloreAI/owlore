"""Phase 2 check: loss and every gradient (full fine-tune and LoRA) vs PyTorch + Transformers + PEFT,
on small random models of each architecture. python tests/grad_check.py"""
import json, os, subprocess, sys, tempfile
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, Gemma3TextConfig, LlamaConfig, MistralConfig, Qwen2Config, Qwen3Config
from peft import LoraConfig, get_peft_model

torch.manual_seed(0)
T = 20
common = dict(hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, vocab_size=64, max_position_embeddings=128)
CASES = {
    "llama (GQA, tied)": LlamaConfig(**common, tie_word_embeddings=True),
    "llama (Llama 3 rope, head_dim 24, untied)": LlamaConfig(**{**common, "hidden_size": 48}, head_dim=24, tie_word_embeddings=False,
        rope_parameters={"rope_type": "llama3", "rope_theta": 500000.0, "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 16}),
    "mistral (sliding window 5)": MistralConfig(**common, sliding_window=5, tie_word_embeddings=False),
    "qwen2 (MQA, bias)": Qwen2Config(**{**common, "num_key_value_heads": 1}, tie_word_embeddings=True),
    "qwen3 (QK norm, head_dim 16)": Qwen3Config(**common, head_dim=16, tie_word_embeddings=True),
    "gemma3 (windowed layers)": Gemma3TextConfig(**{**common, "num_hidden_layers": 3}, head_dim=16, sliding_window=5, query_pre_attn_scalar=16,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"], rope_local_base_freq=10000.0),
}

def rel(a, b):
    return float((a - b).norm() / max(b.norm(), 1e-12))

RUNS = iter(range(10**6))

def run(root, d, case, mode, recompute=False):
    out = os.path.join(d, f"g{next(RUNS)}.safetensors")  # Windows keeps a mapped file locked, so never overwrite one
    r = subprocess.run(["cargo", "run", "--release", "-q", "--example", "grad_check", "--", d, case, mode, out] + (["recompute"] if recompute else []), cwd=root, capture_output=True, text=True)
    if r.returncode: raise SystemExit(r.stderr)
    return json.loads(r.stdout)["loss"], {k: v.clone() for k, v in load_file(out).items()}

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    worst, bad, n = 0.0, 0, 0
    for name, cfg in CASES.items():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            cfg._attn_implementation = "eager"
            model = AutoModelForCausalLM.from_config(cfg).float()
            with torch.no_grad():
                for p in model.parameters(): p.add_(torch.randn_like(p) * 0.05)  # norms away from 1, biases away from 0
            model.save_pretrained(d, safe_serialization=True)
            ids = torch.randint(0, cfg.vocab_size, (T,))
            mask = torch.rand(T) > 0.25
            labels = torch.where(mask, ids, torch.tensor(-100))
            case = os.path.join(d, "case.json")
            json.dump({"ids": ids.tolist(), "mask": mask.tolist()}, open(case, "w"))
            # full fine-tune
            model.zero_grad(); out = model(ids[None], labels=labels[None]); out.loss.backward()
            ref = {k: p.grad for k, p in model.named_parameters()}
            for rc in (False, True):
                loss, got = run(root, d, case, "full", rc)
                errs = [rel(got[k], ref[k]) for k in ref if k in got]
                missing = [k for k in ref if k not in got]
                e = max(errs); worst = max(worst, e); n += 1
                ok = not missing and abs(loss - out.loss.item()) < 1e-5 * max(1, abs(loss)) and e < 1e-5
                bad += not ok
                print(f"{'ok  ' if ok else 'FAIL'} {name} full{' recompute' if rc else ''}: loss {loss:.6f} vs {out.loss.item():.6f}, max grad rel err {e:.1e} over {len(errs)} tensors{f', missing {missing}' if missing else ''}")
            # LoRA on every target, with B and A both random so every gradient is non-zero
            lm = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
            with torch.no_grad():
                for k, p in lm.named_parameters():
                    if "lora_" in k: p.copy_(torch.randn_like(p) * 0.1)
            ad = os.path.join(d, "adapter"); lm.save_pretrained(ad)
            lm.zero_grad(); out = lm(ids[None], labels=labels[None]); out.loss.backward()
            ref = {k.replace(".default", ""): p.grad for k, p in lm.named_parameters() if p.requires_grad}
            loss, got = run(root, d, case, ad)
            errs = [rel(got[k], ref[k]) for k in ref if k in got]; missing = [k for k in ref if k not in got]
            e = max(errs); worst = max(worst, e); n += 1
            ok = not missing and abs(loss - out.loss.item()) < 1e-5 * max(1, abs(loss)) and e < 1e-5
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name} LoRA: loss {loss:.6f} vs {out.loss.item():.6f}, max grad rel err {e:.1e} over {len(errs)} tensors{f', missing {missing[:3]}' if missing else ''}")
    print(f"{n - bad}/{n} checks pass, worst relative gradient error {worst:.1e}")
    sys.exit(1 if bad else 0)

main()
