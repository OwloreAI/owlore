"""Phase 1 check: owlore vs Hugging Face Transformers on real model folders.

Tokenizer ids and decoded text must be identical; greedy generation (KV cache, float32) must give
the same tokens. Needs torch + transformers. Usage:
    python tests/check.py <model dir> [<model dir> ...]
"""
import json, os, subprocess, sys, tempfile, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NEW = 32
TEXTS = [
    "Hello world! The quick brown fox jumps over the lazy dog.",
    "Estoy aprendiendo a crear mi propio motor de LLM, ¿cómo se hace?",
    "emoji 🐍🔥👩‍💻 and flags 🇮🇩",
    "中文字符和日本語のテキスト、한국어도",
    "naïve café — combining: e\u0301 a\u0308 Å",
    "numbers 1234567 3.14159 2026-12-27 007",
    "  leading spaces\n\n\ttabs   and   gaps  \n",
    "I'm sure they'll say we've done it, don't you?",
    "def f(x):\n    return x**2  # square\n",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "",
]
PROMPTS = ["The capital of France is", "La capital de España es", "Once upon a time, in a small village,"]


def reference(d, tok, texts, prompts):
    model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager").eval()
    enc = []
    for t in texts:
        ids = tok(t, add_special_tokens=True)["input_ids"]
        enc.append({"ids": ids, "text": tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)})
    gen = []
    with torch.no_grad():
        for p in prompts:
            ids = tok(p, add_special_tokens=True)["input_ids"]
            o = model(torch.tensor([ids]), use_cache=True); out = []
            for _ in range(NEW):
                t = int(o.logits[0, -1].argmax()); out.append(t)
                o = model(torch.tensor([[t]]), past_key_values=o.past_key_values, use_cache=True)
            gen.append({"prompt": ids, "out": out})
    return {"enc": enc, "gen": gen}


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bad = 0
    for d in sys.argv[1:]:
        tok = AutoTokenizer.from_pretrained(d)
        texts = TEXTS + [f"inline {tok.eos_token} special token"]
        prompts = list(PROMPTS)
        if tok.chat_template:
            chat = tok.apply_chat_template([{"role": "user", "content": "What is 2+2?"}], tokenize=False, add_generation_prompt=True)
            if tok.bos_token and chat.startswith(tok.bos_token):
                chat = chat[len(tok.bos_token):]  # the tokenizer adds it again
            prompts.append(chat)
        ref = reference(d, tok, texts, prompts)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump({"texts": texts, "prompts": prompts, "new": NEW}, f)
        t0 = time.time()
        r = subprocess.run(["cargo", "run", "--release", "-q", "--example", "check", "--", d, f.name], cwd=root, capture_output=True, text=True, encoding="utf-8")
        os.unlink(f.name)
        if r.returncode:
            print(f"{d}: owlore failed\n{r.stderr}"); bad += 1; continue
        got = json.loads(r.stdout)
        name = os.path.basename(os.path.normpath(d))
        ok_enc = 0
        for t, a, b in zip(texts, ref["enc"], got["enc"]):
            if a == b: ok_enc += 1
            else: print(f"  {name} tokenizer differs on {t!r}\n    hf    {a}\n    owlore {b}")
        ok_gen = 0
        for p, a, b in zip(prompts, ref["gen"], got["gen"]):
            if a["prompt"] != b["prompt"]: print(f"  {name} prompt ids differ on {p!r}"); continue
            if a["out"] == b["out"]: ok_gen += 1; continue
            i = next(i for i, (x, y) in enumerate(zip(a["out"], b["out"])) if x != y)
            print(f"  {name} generation differs on {p!r} at token {i}\n    hf    {tok.decode(a['out'])!r}\n    owlore {b['text']!r}")
        bad += (len(texts) - ok_enc) + (len(prompts) - ok_gen)
        print(f"{name}: tokenizer {ok_enc}/{len(texts)}, greedy generation {ok_gen}/{len(prompts)} identical ({time.time() - t0:.0f}s in owlore)")
        print(f"  sample: {prompts[0]!r} -> {got['gen'][0]['text']!r}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
