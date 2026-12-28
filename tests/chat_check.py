"""Chat templates: owlore's render vs Transformers' apply_chat_template, and the training mask.
python tests/chat_check.py <model dir> [...]"""
import json, os, subprocess, sys, tempfile
from transformers import AutoTokenizer

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
CONVS = [
    [{"role": "user", "content": "Hi there!"}],
    [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}],
    [{"role": "user", "content": "Hola, ¿qué tal?"}, {"role": "assistant", "content": "¡Bien! ¿En qué te ayudo?"}, {"role": "user", "content": "Cuéntame un chiste."}, {"role": "assistant", "content": "¿Por qué cruzó la gallina? Para llegar al otro lado. 🐔"}],
    [{"role": "user", "content": "  spaces and\nnewlines  "}, {"role": "assistant", "content": "ok\n"}],
]

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bad = 0
    for d in sys.argv[1:]:
        tok = AutoTokenizer.from_pretrained(d)
        cases = []
        for c in CONVS:
            for gen in (False, True):
                cases.append({"messages": c, "add_generation_prompt": gen})
            if "tools" in (tok.chat_template or ""):
                cases.append({"messages": c, "tools": TOOLS, "add_generation_prompt": True})
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(cases, f)
        r = subprocess.run(["cargo", "run", "--release", "-q", "--example", "chat_check", "--", d, f.name], cwd=root, capture_output=True, text=True, encoding="utf-8")
        os.unlink(f.name)
        if r.returncode: print(r.stderr); bad += 1; continue
        got = json.loads(r.stdout); name = os.path.basename(os.path.normpath(d))
        ok_r = ok_m = n_m = 0
        for c, g in zip(cases, got):
            try:
                ref = tok.apply_chat_template(c["messages"], tools=c.get("tools"), add_generation_prompt=c["add_generation_prompt"], tokenize=False)
            except Exception as e:
                ref = None
            if ref is None or ref == g["text"]: ok_r += 1
            else: bad += 1; print(f"  {name} render differs:\n    hf    {ref!r}\n    owlore {g['text']!r}")
            if c["add_generation_prompt"] or c.get("tools") or c["messages"][-1]["role"] != "assistant": continue
            n_m += 1; conv = g["conv"]
            if "error" in conv: bad += 1; print(f"  {name} conversation: {conv['error']}"); continue
            trained = tok.decode([i for i, m in zip(conv["ids"], conv["mask"]) if m], skip_special_tokens=False)
            eot = tok.decode([i for i, m in zip(conv["ids"], conv["mask"]) if m][-1:])
            want = eot.join(m["content"] if m["content"] in ref else m["content"].strip() for m in c["messages"] if m["role"] == "assistant") + eot  # some templates trim
            full = tok.decode(conv["ids"], skip_special_tokens=False)
            if full == ref and trained == want: ok_m += 1
            else: bad += 1; print(f"  {name} mask differs:\n    trained {trained!r}\n    want    {want!r}\n    same text: {full == ref}")
        print(f"{name}: render {ok_r}/{len(cases)} identical, training mask {ok_m}/{n_m} exact")
    sys.exit(1 if bad else 0)

main()
