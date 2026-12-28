"""Drives the real desktop app through its token pages, on a pretend chain.
cargo build --release -p owlore-desktop --features selftest, then python3 tests/app_check.py [folder for the pictures]"""
import os, pathlib, subprocess, sys, tempfile, time
import fake_tokens

target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", pathlib.Path(__file__).resolve().parent.parent / "target"))

root = pathlib.Path(__file__).resolve().parent.parent
out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='owlore-app-')).resolve(); out.mkdir(parents=True, exist_ok=True)
log = out / 'log.txt'; log.unlink(missing_ok=True); home = tempfile.mkdtemp(prefix='owlore-home-')
env = dict(os.environ, OWLORE_HOME=home, XDG_DATA_HOME=home, OWLORE_RPC='http://127.0.0.1:8961', OWLORE_ETH_USD='1600', NO_PROXY='127.0.0.1', no_proxy='127.0.0.1', OWLORE_SELFTEST='1', OWLORE_SELFTEST_DIR=str(out), OWLORE_SELFTEST_JS=str(root / 'desktop' / 'tests' / 'tokens.js'))
app = subprocess.Popen([str(target / 'release' / ('owlore-desktop.exe' if os.name == 'nt' else 'owlore-desktop'))], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
seen, end = 0, time.time() + 420
while time.time() < end:
    lines = log.read_text(encoding='utf-8').replace('[selftest] ', '').splitlines() if log.exists() else []
    for l in lines[seen:]:
        print(l, flush=True)
        if l == 'LAUNCH': fake_tokens.launch(1)
    seen = len(lines)
    if lines and lines[-1] in ('PASSED', 'FAILED'): break
    if app.poll() is not None: break
    time.sleep(.2)
try: app.wait(10)
except subprocess.TimeoutExpired: app.kill()
lines = log.read_text(encoding='utf-8').replace('[selftest] ', '').splitlines() if log.exists() else ['the app said nothing']
sys.exit(0 if lines[-1] == 'PASSED' else 'FAILED: ' + lines[-1])
