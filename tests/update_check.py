"""`owlore update` and the install scripts against a pretend GitHub: python tests/update_check.py <owlore program>
On Windows it runs install.ps1, and install.sh too when Git's sh is there (with a pretend uname)."""
import hashlib, http.server, io, json, os, shutil, subprocess, sys, tarfile, tempfile, threading, zipfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); prog = os.path.abspath(sys.argv[1]); NEW = b"MZ the new program"; TAG = "v9.9.9"; files, state, bad = {}, {"tag": TAG, "wrong": False}, 0
def pack():
    z = io.BytesIO(); n = f"owlore-{TAG}-x86_64-pc-windows-msvc"
    with zipfile.ZipFile(z, "w") as f: f.writestr(f"{n}/owlore.exe", NEW)
    files[n + ".zip"] = z.getvalue(); t = io.BytesIO(); n = f"owlore-{TAG}-x86_64-unknown-linux-gnu"
    with tarfile.open(fileobj=t, mode="w:gz") as f: i = tarfile.TarInfo(f"{n}/owlore"); i.size = len(NEW); f.addfile(i, io.BytesIO(NEW))
    files[n + ".tar.gz"] = t.getvalue()
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/repos/me/owlore/releases/latest":
            b = json.dumps({"tag_name": state["tag"], "assets": [{"name": n, "size": len(b), "digest": "sha256:" + ("0" * 64 if state["wrong"] else hashlib.sha256(b).hexdigest()), "browser_download_url": f"{URL}/f/{TAG}/{n}"} for n, b in files.items()]}, indent=2).encode()
        else: b = files.get(self.path.split("/")[-1]) if self.path.startswith("/f/") else None
        self.send_response(200 if b else 404); self.send_header("Content-Length", str(len(b or b""))); self.end_headers(); self.wfile.write(b or b"")
pack(); srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); URL = f"http://127.0.0.1:{srv.server_port}"; threading.Thread(target=srv.serve_forever, daemon=True).start()
d = tempfile.mkdtemp(prefix="owlore-update-"); env = {**os.environ, "OWLORE_API": URL, "OWLORE_FILES": URL + "/f", "OWLORE_REPO": "me/owlore"}
def say(name, ok, out=""):
    global bad; bad += not ok; print("ok  " if ok else "FAIL", name, "" if ok else out)
def update(**e): exe = os.path.join(tempfile.mkdtemp(dir=d), os.path.basename(prog)); shutil.copy(prog, exe); r = subprocess.run([exe, "update"], env={**env, **e}, capture_output=True, text=True, timeout=60); return r.returncode, open(exe, "rb").read() == NEW, r.stdout + r.stderr
try:
    c, new, o = update(OWLORE_REPO=""); say("without a repository it says what to set", c != 0 and not new and "OWLORE_REPO" in o, o)
    c, new, o = update(OWLORE_REPO="me/nothing"); say("a repository without releases", c != 0 and not new and "no release" in o, o)
    state["wrong"] = True; c, new, o = update(); say("a file that does not match its digest is refused", c != 0 and not new and "does not match" in o, o)
    state["wrong"] = False; c, new, o = update(); say("the new program replaces the running one", c == 0 and new, o)
    v = "v" + subprocess.run([prog, "version"], capture_output=True, text=True).stdout.split()[1]; state["tag"] = v; c, new, o = update(); say("the latest version stays", c == 0 and not new and "latest version" in o, o); state["tag"] = TAG
    sh = shutil.which("sh") or next((p for p in (r"C:\Program Files\Git\bin\sh.exe",) if os.path.exists(p)), None)
    if sh:
        if os.name == "nt": f = os.path.join(d, "uname"); open(f, "w", newline="\n").write('#!/bin/sh\n[ "$1" = -s ] && echo Linux || echo x86_64\n'); w = {"PATH": d + os.pathsep + os.environ["PATH"]}
        else: w = {}
        b = os.path.join(d, "bin").replace("\\", "/"); run = lambda: subprocess.run([sh, "-c", f'PATH="$(cd "$1" && pwd):$PATH"; . "$2"', "sh", d.replace("\\", "/"), ROOT.replace("\\", "/") + "/install.sh"], env={**env, "OWLORE_BIN": b}, capture_output=True, text=True, timeout=60)
        state["wrong"] = True; r = run(); say("install.sh refuses a wrong digest", r.returncode != 0 and not os.path.exists(b + "/owlore"), r.stdout + r.stderr)
        state["wrong"] = False; r = run(); say("install.sh installs", r.returncode == 0 and open(b + "/owlore", "rb").read() == NEW if os.path.exists(b + "/owlore") else False, r.stdout + r.stderr)
finally: shutil.rmtree(d, ignore_errors=True)
sys.exit(bool(bad))
