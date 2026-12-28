"""Paid answers against tests/fake_chain.py: no key, too little, the exact amount, used up. No real chain, no real money.
python tests/pay_check.py <model dir> <owlore binary>"""
import json, os, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
MODEL, BIN = sys.argv[1], sys.argv[2]; HERE = os.path.dirname(os.path.abspath(__file__)); URL = "http://127.0.0.1:8196"; NODE = "http://127.0.0.1:8547"; bad = 0
def req(url, body=None, key=None):
    r = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
    try:
        with urllib.request.urlopen(r, timeout=60) as x: return x.status, json.loads(x.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
def ask(key=None): return req(URL + "/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4}, key)[0]
def check(n, ok, d=""):
    global bad; bad += not ok; print("pass" if ok else "FAIL", n, "" if ok else d, flush=True)
def until(key, code, most):
    t = time.time(); c = None
    while time.time() - t < most:
        c = ask(key)
        if c == code: break
        time.sleep(1)
    return c
with tempfile.TemporaryDirectory() as d:
    led = os.path.join(d, "e.json"); ps = [subprocess.Popen([sys.executable, os.path.join(HERE, "fake_chain.py"), "8547"])]; time.sleep(1)
    try:
        ps.append(subprocess.Popen([BIN, "serve", MODEL, "--port", "8196", "--price", "0.5", "--pay-to", "0x" + "ab" * 20, "--token", "0x00000000000000000000000000000000000070ce", "--rpc", NODE, "--ledger", led], env={**os.environ, "OWLORE_HOME": d}, stderr=subprocess.DEVNULL))
        for _ in range(150):
            try: urllib.request.urlopen(URL + "/v1/pay", timeout=1); break
            except OSError: time.sleep(.2)
        check("no key, no answer", ask() == 402); check("a guessed key is refused", ask("nk-guess") in (401, 402))
        s, a = req(URL + "/v1/pay", {"answers": 2}); _, b = req(URL + "/v1/pay", {"answers": 2}); check("every invoice has its own amount", s == 200 and a["amount_units"] != b["amount_units"], a)
        k = a["api_key"]; u = int(a["amount_units"]); low = u - 1 if str(u - 1) != b["amount_units"] else u - 2
        req(NODE + "/add", {"to": a["pay_to"], "units": str(low)}); [req(NODE, {"id": 1, "method": "eth_blockNumber", "params": []}) for _ in range(40)]
        check("too little does not count", until(k, 200, 12) == 402)
        req(NODE + "/add", {"to": a["pay_to"], "units": str(u)}); [req(NODE, {"id": 1, "method": "eth_blockNumber", "params": []}) for _ in range(40)]
        check("the exact amount opens the key", until(k, 200, 60) == 200)
        # one answer is left: of six asked at once, exactly one may get it
        got = []; ts = [threading.Thread(target=lambda: got.append(ask(k))) for _ in range(6)]; [t.start() for t in ts]; [t.join() for t in ts]
        check("two answers and no more, also when asked at once", got.count(200) == 1 and got.count(402) == 5, got)
        check("the ledger does not hold the key", k not in open(led, encoding="utf8").read())
    finally: [p.kill() for p in ps]; [p.wait() for p in ps]
sys.exit(bad > 0)
