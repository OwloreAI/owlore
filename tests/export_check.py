"""Phase 3 check, on real model folders: train a small LoRA with owlore, then
  - PEFT loads the adapter and gets owlore's loss,
  - Transformers loads the merged checkpoint and gets the same loss,
  - llama.cpp tokenizes like Transformers and greedily writes the same text from the F32 GGUF,
  - Q8_0 / Q4_0 tensors are byte-identical to gguf-py's quantizer, and F16/Q8/Q4 files load and run.
python tests/export_check.py <llama.cpp bin dir> <model dir> [...]"""
import json, os, subprocess, sys, tempfile
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import gguf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT = "The library opens at nine. Students borrow books, return them a week later, and the librarian keeps a list of who has what."
TRAIN = "\n\n".join(["Owlore es un motor pequeño. Aprende del texto que le das.", "The river runs past the old mill and into the sea.", "Le café du matin est chaud et sent bon."] * 4)
TEXTS = ["Hello world!", "Me gusta el café ☕ y el té.", "numbers 1234567 and 3.14", "  spaces\n\ttabs", "中文 and 日本語"]
PROMPTS = ["The capital of France is", "Once upon a time,"]
NEW = 32

def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)
    if r.returncode: raise SystemExit(f"{' '.join(cmd[:4])}...: {r.stderr[-2000:]}")
    return r.stdout

def owlore(*args): return sh(["cargo", "run", "--release", "-q", "-p", "owlore-cli", "--", *args], cwd=ROOT)

def hf_loss(model, ids):
    with torch.no_grad(): return model(torch.tensor([ids]), labels=torch.tensor([ids])).loss.item()

def greedy(model, ids, stop):
    out = []
    with torch.no_grad():
        o = model(torch.tensor([ids]), use_cache=True)
        for _ in range(NEW):
            t = int(o.logits[0, -1].argmax())
            if t in stop: break
            out.append(t)
            o = model(torch.tensor([[t]]), past_key_values=o.past_key_values, use_cache=True)
    return out

def main():
    bindir, dirs = sys.argv[1], sys.argv[2:]
    bad = 0
    for d in dirs:
        name = os.path.basename(os.path.normpath(d)); tok = AutoTokenizer.from_pretrained(d)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            data = os.path.join(tmp, "train.txt"); open(data, "w", encoding="utf-8").write(TRAIN)
            ad, merged = os.path.join(tmp, "adapter"), os.path.join(tmp, "merged")
            owlore("train", d, data, "--out", ad, "--steps", "4", "--batch", "2", "--seq", "48", "--rank", "8", "--lr", "1e-3")
            ids = tok(TEXT)["input_ids"]
            case = os.path.join(tmp, "case.json"); json.dump({"ids": ids, "mask": [True] * len(ids)}, open(case, "w"))
            ln = json.loads(sh(["cargo", "run", "--release", "-q", "--example", "grad_check", "--", d, case, "loss", "-", ad], cwd=ROOT))["loss"]
            base = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager").eval()
            lp = hf_loss(PeftModel.from_pretrained(base, ad).eval(), ids)
            del base
            owlore("export", d, "--adapter", ad, "--merged", merged, "--dtype", "f32")
            mm = AutoModelForCausalLM.from_pretrained(merged, dtype=torch.float32, attn_implementation="eager").eval()
            lm = hf_loss(mm, ids)
            ok = abs(ln - lp) < 1e-4 and abs(lm - lp) < 1e-4; bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name}: loss owlore+adapter {ln:.6f}, PEFT {lp:.6f}, merged in Transformers {lm:.6f}")
            ge = mm.generation_config.eos_token_id; ge = ge if isinstance(ge, list) else [ge]
            # llama.cpp stops at every end-of-generation token; --ignore-eos would ban them instead of letting them end the text
            stop = {i for i in ge + [tok.eos_token_id] if i is not None} | {tok.convert_tokens_to_ids(s) for s in ["<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<|eot_id|>"] if s in tok.get_vocab()}
            ref = {p: greedy(mm, tok(p)["input_ids"], stop) for p in PROMPTS}
            del mm
            files = {}
            for w in ["f32", "f16", "q8", "q4"]:
                files[w] = os.path.join(tmp, f"m-{w}.gguf"); owlore("export", d, "--adapter", ad, "--gguf", files[w], "--weights", w)
            # tokenizer
            okt = 0
            for t in TEXTS:
                got = json.loads(sh([os.path.join(bindir, "llama-tokenize.exe"), "-m", files["f32"], "-p", t, "--ids", "--log-disable"]).strip().splitlines()[-1])
                want = tok(t)["input_ids"]; okt += got == want
                if got != want: print(f"    tokenize {t!r}: llama.cpp {got} vs {want}")
            bad += okt != len(TEXTS)
            print(f"{'ok  ' if okt == len(TEXTS) else 'FAIL'} {name}: llama.cpp tokenization {okt}/{len(TEXTS)} identical")
            # generation
            for w in ["f32", "f16", "q8", "q4"]:
                same = 0
                for p in PROMPTS:
                    out = sh([os.path.join(bindir, "llama-completion.exe"), "-m", files[w], "-p", p, "-n", str(NEW), "--temp", "0", "--top-k", "1", "--repeat-penalty", "1",
                              "-no-cnv", "--no-display-prompt", "-s", "1", "-t", "6", "--no-warmup"]).replace("\r\n", "\n").split(" [end of text]")[0]  # llama.cpp marks a stop at an end token; logs go to stderr; --log-disable would hide the text too
                    want = tok.decode(ref[p]); same += out.strip() == want.strip()
                    if w == "f32" and out.strip() != want.strip(): print(f"    {p!r}: llama.cpp {out!r}\n    {'':{len(p) + 4}}transformers {want!r}")
                if w == "f32": bad += same != len(PROMPTS)
                print(f"{'ok  ' if w != 'f32' or same == len(PROMPTS) else 'FAIL'} {name}: llama.cpp {w.upper()} greedy text {same}/{len(PROMPTS)} same as Transformers" + ("" if w == "f32" else " (not required)"))
            # quantizer bytes
            ref32 = {t.name: np.array(t.data) for t in gguf.GGUFReader(files["f32"]).tensors}
            for w, qt in [("q8", gguf.GGMLQuantizationType.Q8_0), ("q4", gguf.GGMLQuantizationType.Q4_0)]:
                n = same = 0
                for t in gguf.GGUFReader(files[w]).tensors:
                    if t.tensor_type != qt: continue
                    n += 1; same += bytes(gguf.quants.quantize(ref32[t.name].astype(np.float32), qt).tobytes()) == bytes(np.array(t.data).tobytes())
                ok = n > 0 and same == n; bad += not ok
                print(f"{'ok  ' if ok else 'FAIL'} {name}: {qt.name} tensors byte-identical to gguf-py {same}/{n}")
    sys.exit(1 if bad else 0)

main()
