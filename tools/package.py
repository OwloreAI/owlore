"""Makes what the site hands out: python tools/package.py [app] [cli] [learn] [studio] (all of them when none is named).

studio  desktop/ui/studio, the 3D window        learn  site/learn/owlore.wasm, the engine of the learning page
app     site/download/Owlore-windows-x64.zip, the desktop app        cli    site/download/owlore-cli-windows-x64.zip, the terminal program (run both on Windows)
Paths of this computer are kept out of every file, and a file that still holds one is not published."""
import os, pathlib, shutil, subprocess, sys, zipfile
ROOT = pathlib.Path(__file__).resolve().parent.parent; HOME = str(pathlib.Path.home()); TARGET = pathlib.Path(os.environ.get('CARGO_TARGET_DIR', ROOT / 'target'))
SIMD = '-C target-feature=+simd128,+bulk-memory,+nontrapping-fptoint,+sign-ext'
def build(flags, *args):
    env = dict(os.environ, CARGO_ENCODED_RUSTFLAGS='\x1f'.join([f'--remap-path-prefix={HOME}=~', f'--remap-path-prefix={ROOT}=owlore', f'--remap-path-prefix={TARGET}=build', *flags.split()])); subprocess.run(['cargo', 'build', '--release', *args], cwd=ROOT, env=env, check=True)
def clean(f):
    b = f.read_bytes().lower(); name = pathlib.Path(HOME).name.lower()
    for s in (rf'users\{name}', f'users/{name}', f'home/{name}'):
        for enc in ('utf8', 'utf-16-le'):
            i = b.find(s.encode(enc)); assert i < 0, f'{f} holds a path of this computer: {b[max(0, i - 40):i + 120]}'
    return f
want = sys.argv[1:] or ['studio', 'learn', 'app', 'cli']; wasm = TARGET / 'wasm32-unknown-unknown/release'
if 'studio' in want:   # first: the app carries it
    build(SIMD, '--lib', '-p', 'owlore-3d', '--no-default-features', '--target', 'wasm32-unknown-unknown'); subprocess.run([sys.executable, ROOT / 'crates/scene/studio/build.py', clean(wasm / 'owlore_3d.wasm')], check=True); shutil.copytree(ROOT / 'desktop/ui/studio', ROOT / 'site/3d', dirs_exist_ok=True)
if 'learn' in want: build(SIMD, '-p', 'owlore-wasm', '--target', 'wasm32-unknown-unknown'); shutil.copy(clean(wasm / 'owlore_wasm.wasm'), ROOT / 'site/learn/owlore.wasm')
def pack(name, *files):
    out = ROOT / 'site/download' / name; out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f, to in files: z.write(f, to)
    print(out, round(out.stat().st_size / 1e6, 1), 'MB')
LINK = '-C link-arg=/PDBALTPATH:owlore.pdb'
if 'app' in want:   # custom-protocol is what `tauri build` turns on: the app then holds its pages and knows no folder of this computer
    build(LINK, '-p', 'owlore-desktop', '--features', 'tauri/custom-protocol')
    pack('Owlore-windows-x64.zip', (clean(TARGET / 'release/owlore-desktop.exe'), 'Owlore/Owlore.exe'), (ROOT / 'LICENSE', 'Owlore/LICENSE.txt'), (ROOT / 'THIRD_PARTY_NOTICES.md', 'Owlore/THIRD_PARTY_NOTICES.md'), *((f, f'Owlore/models/base-3m/{f.name}') for f in sorted((ROOT / 'desktop/models/base-3m').iterdir())))
if 'cli' in want: build(LINK, '-p', 'owlore-cli'); pack('owlore-cli-windows-x64.zip', (clean(TARGET / 'release/owlore.exe'), 'owlore/owlore.exe'), (ROOT / 'LICENSE', 'owlore/LICENSE.txt'), (ROOT / 'THIRD_PARTY_NOTICES.md', 'owlore/THIRD_PARTY_NOTICES.md'), (ROOT / 'README.md', 'owlore/README.md'))
