"""`owlore pull` against a fake Hub on this computer: the light file when it is good, the full weights when it is not.
python tests/pull_check.py <owlore binary>"""
import http.server, json, os, struct, subprocess, sys, tempfile, threading

BIN, REPO = os.path.abspath(sys.argv[1]), "HuggingFaceTB/SmolLM2-135M-Instruct"
s = lambda t: struct.pack("<Q", len(t)) + t.encode()
GGUF = b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + s("general.architecture") + struct.pack("<I", 8) + s("llama") + s("llama.attention.head_count") + struct.pack("<II", 4, 1) + s("token_embd.weight") + struct.pack("<IQQIQ", 2, 4, 2, 0, 0)
GGUF += b"\0" * (-len(GGUF) % 32) + b"\0" * 32
light = GGUF

class Hub(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/models/"): b = json.dumps({"siblings": [{"rfilename": f} for f in ("config.json", "tokenizer.json", "model.safetensors")]}).encode()
        elif self.path.endswith(".gguf"): b = light
        else: b = b"full" if self.path.endswith(".safetensors") else b"{}"
        self.send_response(200 if b is not None else 404); self.send_header("Content-Length", str(len(b or b""))); self.end_headers(); self.wfile.write(b or b"")
    def log_message(self, *a): pass

hub = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub); threading.Thread(target=hub.serve_forever, daemon=True).start()
bad = 0
for name, light, full, extra in (("light file", GGUF, False, {}), ("light file missing", None, True, {}), ("light file broken", b"not a model", True, {}), ("OWLORE_FULL", GGUF, True, {"OWLORE_FULL": "1"})):
    with tempfile.TemporaryDirectory() as home:
        env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "OWLORE_FULL")}
        r = subprocess.run([BIN, "pull", REPO], env={**env, "OWLORE_HOME": home, "HF_ENDPOINT": f"http://127.0.0.1:{hub.server_port}", **extra}, cwd=home, capture_output=True, text=True)
        got = {f for _, _, fs in os.walk(home) for f in fs}; ok = r.returncode == 0 and got == {"config.json", "tokenizer.json", "model.safetensors" if full else "model.gguf"}
        bad += not ok; print("pass" if ok else "FAIL", name, "" if ok else (got, r.stderr[-400:]))
sys.exit(bad > 0)
