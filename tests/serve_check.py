"""`owlore serve` checked with the official openai client.
python tests/serve_check.py <model dir> [owlore binary]   (pip install openai; build with cargo build --release -p owlore-cli)"""
import json, os, subprocess, sys, time, urllib.error, urllib.request
import warnings, openai
warnings.simplefilter("ignore", DeprecationWarning)  # the completions endpoint is "legacy" in the client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = sys.argv[1]
BIN = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "target", "release", "owlore.exe" if os.name == "nt" else "owlore")
PORT = 8197
ok = bad = 0

def check(name, cond, detail=""):
    global ok, bad
    if cond: ok += 1; print("pass", name)
    else: bad += 1; print("FAIL", name, detail)

def serve(*extra):
    p = subprocess.Popen([BIN, "serve", MODEL, "--port", str(PORT), *extra], stderr=subprocess.DEVNULL)
    for _ in range(600):
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=1); return p
        except urllib.error.HTTPError: return p
        except OSError: time.sleep(0.2)
    p.kill(); sys.exit("server did not start")

def raw(method, path, body=None, headers={}):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(r) as x: return x.status, dict(x.headers), x.read()
    except urllib.error.HTTPError as e: return e.code, dict(e.headers), e.read()

def is_error(body):
    try: e = json.loads(body)["error"]; return isinstance(e["message"], str) and isinstance(e["type"], str)
    except Exception: return False

MSGS = [{"role": "user", "content": "Write two sentences about the sea."}]
srv = serve("--cors")
try:
    c = openai.OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="unused")
    models = c.models.list().data
    check("models list", len(models) == 1 and models[0].id == os.path.basename(os.path.normpath(MODEL)), models)

    r = c.chat.completions.create(model="m", messages=MSGS, max_tokens=40, temperature=0)
    text = r.choices[0].message.content
    check("chat non-streaming", bool(text) and r.choices[0].finish_reason in ("stop", "length") and r.usage.completion_tokens > 0 and r.usage.prompt_tokens > 0, r)

    chunks = list(c.chat.completions.create(model="m", messages=MSGS, max_tokens=40, temperature=0, stream=True))
    streamed = "".join(ch.choices[0].delta.content or "" for ch in chunks if ch.choices)
    check("chat streaming equals non-streaming", streamed == text and chunks[-1].choices[0].finish_reason == r.choices[0].finish_reason, (streamed, text))
    sampled = [c.chat.completions.create(model="m", messages=MSGS, max_tokens=20, temperature=0.9, seed=7).choices[0].message.content for _ in range(2)]
    check("same seed, same sample", sampled[0] == sampled[1], sampled)

    cli = subprocess.run([BIN, "generate", MODEL, "--prompt", MSGS[0]["content"], "--chat", "--temp", "0", "--repeat", "1", "--max", "40"], capture_output=True)
    check("server greedy equals owlore generate --chat", cli.stdout.decode("utf-8")[:-1].replace("\r\n", "\n") == text, (cli.stdout, text))

    # a second turn: the server reads only what is new; a fresh server must answer the same
    turn2 = MSGS + [{"role": "assistant", "content": text}, {"role": "user", "content": "Now one sentence about rivers."}]
    warm = c.chat.completions.create(model="m", messages=turn2, max_tokens=30, temperature=0).choices[0].message.content
    srv.kill(); srv.wait(); srv = serve("--cors")
    cold = c.chat.completions.create(model="m", messages=turn2, max_tokens=30, temperature=0).choices[0].message.content
    check("second turn from the kept cache equals a fresh read", warm == cold and bool(warm), (warm, cold))

    words = text.split()
    stop = " ".join(words[3:5]) if len(words) > 5 else text[5:9]
    cut = text[:text.find(stop)]
    r2 = c.chat.completions.create(model="m", messages=MSGS, max_tokens=40, temperature=0, stop=[stop, "zzzz"])
    s2 = "".join(ch.choices[0].delta.content or "" for ch in c.chat.completions.create(model="m", messages=MSGS, max_tokens=40, temperature=0, stop=stop, stream=True) if ch.choices)
    print("  stop", repr(stop), "->", repr(cut)); check("stop string honored", r2.choices[0].message.content == cut and s2 == cut and r2.choices[0].finish_reason == "stop", (stop, r2.choices[0].message.content, s2, cut))

    p = c.completions.create(model="m", prompt="The sea is", max_tokens=12, temperature=0)
    ps = "".join(x.choices[0].text for x in c.completions.create(model="m", prompt="The sea is", max_tokens=12, temperature=0, stream=True) if x.choices)
    check("completions", bool(p.choices[0].text) and p.choices[0].text == ps and p.usage.completion_tokens == 12 and p.choices[0].finish_reason == "length", (p, ps))

    code, _, body = raw("POST", "/v1/chat/completions", b"{not json", {"Content-Type": "application/json"})
    check("bad JSON -> 400", code == 400 and is_error(body), (code, body))
    code, _, body = raw("POST", "/v1/chat/completions", json.dumps({"messages": MSGS, "temperature": "hot"}).encode())
    check("bad field -> 400", code == 400 and is_error(body), (code, body))
    code, _, body = raw("GET", "/v1/nothing")
    check("unknown route -> 404", code == 404 and is_error(body), (code, body))
    code, _, body = raw("GET", "/v1/chat/completions")
    check("wrong method -> 405", code == 405 and is_error(body), (code, body))
    code, h, _ = raw("OPTIONS", "/v1/chat/completions", headers={"Origin": "http://x", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization,content-type"})
    check("CORS preflight", code == 204 and h.get("Access-Control-Allow-Origin") == "*" and "authorization" in h.get("Access-Control-Allow-Headers", "").lower(), (code, h))
    code, h, body = raw("GET", "/")
    check("chat page", code == 200 and b"/v1/chat/completions" in body and h.get("Content-Type", "").startswith("text/html"), code)
finally:
    srv.kill(); srv.wait()

srv = serve("--api-key", "sekret")
try:
    try:
        openai.OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="wrong", max_retries=0).models.list(); check("wrong API key -> 401", False)
    except openai.AuthenticationError as e: check("wrong API key -> 401", e.status_code == 401)
    m = openai.OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="sekret").models.list().data
    check("right API key accepted", len(m) == 1)
    code, h, _ = raw("OPTIONS", "/v1/models")
    check("no CORS without --cors", code in (401, 405) and "Access-Control-Allow-Origin" not in h, (code, h))
finally:
    srv.kill(); srv.wait()

r = subprocess.run([BIN, "serve", MODEL, "--host", "0.0.0.0", "--port", str(PORT)], capture_output=True, timeout=60)
check("non-local host refused without --api-key", r.returncode != 0 and b"api-key" in r.stderr, r.stderr)

print(f"{ok}/{ok + bad} passed")
sys.exit(1 if bad else 0)
