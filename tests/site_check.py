"""The web pages of `owlore serve --site`: who may ask, a lesson, a training, the versions and an export, on a real model.
python tests/site_check.py <model dir> <owlore binary>   Everything it writes goes to a temporary OWLORE_HOME."""
import json, os, subprocess, sys, tempfile, time, urllib.error, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL, BIN, PORT = sys.argv[1], sys.argv[2], 8198
URL = f"http://127.0.0.1:{PORT}"
ok = bad = 0

def check(name, cond, detail=""):
    global ok, bad
    if cond: ok += 1; print("pass", name, flush=True)
    else: bad += 1; print("FAIL", name, detail, flush=True)

def req(path, body=None, headers={}):
    r = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(r, timeout=120) as x: return x.status, x.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
def state(): return json.loads(req("/api/state")[1])
def done(most=400):
    t = time.time()
    while time.time() - t < most:
        s = state()
        if not s["job"]["running"]: return s
        time.sleep(.5)
    sys.exit("the job did not end")
def ask(q): return json.loads(req("/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 40})[1])["choices"][0]["message"]["content"]

with tempfile.TemporaryDirectory() as home:
    env = {**os.environ, "OWLORE_HOME": home}; args = [BIN, "serve", MODEL, "--port", str(PORT), "--site", os.path.join(ROOT, "site")]
    for x in (["--host", "0.0.0.0"], ["--cors"], ["--api-key", "k"]): check("refuses --site with " + x[0], subprocess.run(args + x, env=env, capture_output=True).returncode == 1)
    srv = subprocess.Popen(args, env=env, stderr=subprocess.DEVNULL)
    try:
        for _ in range(300):
            try: urllib.request.urlopen(URL, timeout=1); break
            except OSError: time.sleep(.2)
        check("the page knows there is a model", b"<html data-live" in req("/")[1])
        check("files of the site only", [req(p)[0] for p in ("/live.js", "/img/bay.webp", "/../README.md", "/%2e%2e/README.md", "/.env")] == [200, 200, 404, 404, 404])
        check("another site may not ask", req("/api/stop", {}, {"Origin": "http://evil.example"})[0] == 403 and req("/api/state", None, {"Host": f"evil.example:{PORT}"})[0] == 403)
        check("bad requests", [req("/api/teach", {"question": "x"})[0], req("/api/export", {"format": "../x"})[0], req("/api/export", {"format": "adapter"})[0], req("/api/version", {"id": "../../x"})[0], req("/api/nope", {})[0]] == [400, 400, 400, 404, 404])
        Q, A = "What is my cat called?", "Your cat is called Mochi."; base = ask(Q)
        check("a lesson starts, and a second job waits", req("/api/teach", {"question": Q, "answer": A})[0] == 200 and req("/api/train", {"text": "x"})[0] == 409 and req("/v1/chat/completions", {"messages": []})[0] == 503)
        s = done(); r = s["job"]["result"]; one = s["version"]
        check("the lesson is learned", "Mochi" in r.get("now", "") and r["was"].startswith(base) and r["best_val"] < .05 and "Mochi" in ask(Q), s["job"])
        check("it is kept", len(s["versions"]) == 1 and s["lessons"][0]["messages"][1]["content"] == A and os.path.exists(os.path.join(home, "runs", one, "adapter_model.safetensors")))
        req("/api/version", {"id": None}); check("the model as it was comes back", ask(Q) == base)
        req("/api/version", {"id": one}); check("and the version too", "Mochi" in ask(Q))
        text = "\n\n".join(f"The lighthouse of Aldermoor was built in {1800 + i}. Its keeper, Tobias Fenn, counted {i + 3} ships that winter." for i in range(24))
        req("/api/train", {"text": text, "steps": 10}); s = done(); r = s["job"]["result"]
        check("a text is learned on top", not s["job"]["error"] and r["best_val"] < r["base_val"] and len(s["versions"]) == 2 and s["version"] != one and len(s["lessons"]) == 1, s["job"])
        req("/api/teach", {"question": "Who are you?", "answer": "I am Owlore."}); time.sleep(3); req("/api/stop", {}); s2 = done()
        check("stopping changes nothing", s2["job"]["result"].get("stopped") is True and s2["version"] == s["version"] and len(s2["versions"]) == 2, s2["job"])
        for f in ("q8", "adapter"):
            req("/api/export", {"format": f}); s = done(); r = s["job"]["result"]
            check(f"export {f}", not s["job"]["error"] and os.path.exists(r["path"]) and r["size"] > 0 and r["tensors"] > 0 and r["path"].startswith(home), s["job"])
    finally: srv.kill(); srv.wait()
print(f"{ok} passed, {bad} failed"); sys.exit(bad > 0)
