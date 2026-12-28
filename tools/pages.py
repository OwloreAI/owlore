"""Fills what the pages of the site share: python tools/pages.py. Run it after changing anything in site/, desktop/ui or a download.

Between <!--nav--> and <!--/nav-->, <!--head-->, <!--foot-->: the same bar, icons and footer in every page.
[data-size=FILE] and [data-sha=FILE]: the real size and SHA-256 of a download. NAME.js?x and NAME.css?x: a new number when the file changed.
site/shared/: scripts and a small model the app uses too."""
import html, hashlib, pathlib, re, shutil
R = pathlib.Path(__file__).resolve().parent.parent; S = R / 'site'; read = lambda p: p.read_text('utf8')
for f in ('skins', 'supply', 'film', 'card'): shutil.copy(R / f'desktop/ui/{f}.js', S / f'shared/{f}.js')
shutil.copy(S / 'learn/data/trader.txt', S / 'shared/trader.md')   # `owlore serve` hands out no .txt
shutil.copytree(R / 'desktop/models/base-3m', S / 'models/base-3m', dirs_exist_ok=True)
# the studio of the app, with a way back to the site
p = S / '3d/index.html'; p.write_text(read(p).replace('class="logo" href="#"', 'class="logo" href="/" title="Back to the site"'), 'utf8', newline='\n')
SITE = 'https://owlore.xyz'   # the address once there is a domain, such as 'https://owlore.xyz': link previews and the sitemap need it
APP = 'download/Owlore-windows-x64.zip'
NAV = [('/engine', 'Engine'), ('/teach', 'Teach Me'), ('/3d/', '3D'), ('/try', 'Try it'), ('/learn', 'Learn'), ('/roadmap', 'Roadmap'), ('/community', 'Community'), ('/token', 'Token')]
ICONS = [('x', 'X', '0 0 24 24', 'M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z'), ('telegram', 'Telegram', '0 0 24 24', 'M9.78 18.65l.28-4.23 7.68-6.92c.34-.31-.07-.46-.52-.19L7.74 13.3 3.64 12c-.88-.25-.89-.86.2-1.3l15.97-6.16c.73-.33 1.43.18 1.15 1.3l-2.72 12.81c-.19.91-.74 1.13-1.5.71L12.6 16.3l-1.99 1.93c-.23.23-.42.42-.83.42z'),
  ('github', 'GitHub', '0 0 16 16', 'M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z')]
home = read(S / 'index.html'); logo = re.search(r'<a class="brand"[^>]*>(<svg.*?</svg>)', home, re.S)[1]; icon = re.search(r'<link rel="icon"[^>]*>', home)[0]
def nav(page):
    here = lambda u: ' aria-current="page"' if u == page else ''
    return f'''
<a class="skip" href="#main">Skip to content</a>
<header class="nav">
  <nav class="wrap nav-in" aria-label="Primary">
    <a class="brand" href="/" aria-label="Owlore home">{logo}<span>Owlore</span></a>
    <ul>{''.join(f'<li><a href="{u}" class="nav-link"{here(u)}>{t}</a></li>' for u, t in NAV)}</ul>
    <div class="nav-ic">{''.join(f'<a data-to="{k}" aria-label="{t}" hidden><svg viewBox="{v}" aria-hidden="true"><path fill="currentColor" d="{d}"/></svg></a>' for k, t, v, d in ICONS)}</div>
    <a class="btn btn-dark btn-sm" href="/download"{here('/download')}>Download</a>
    <button class="burger" id="burger" aria-label="Open menu" aria-expanded="false" aria-controls="menu"><i></i><i></i></button>
  </nav>
  <div class="menu" id="menu" hidden>{''.join(f'<a href="{u}"{here(u)}>{t}</a>' for u, t in NAV)}<a class="btn btn-dark" href="/download">Download</a></div>
</header>
'''
WITH = [('Built with', [('rust', 'Rust'), ('webassembly', 'WebAssembly'), ('webgpu', 'wgpu and WGSL'), ('vulkan', 'Vulkan'), ('tauri', 'Tauri')]),
  ('Runs models from', [('meta', 'Llama'), ('mistralai', 'Mistral'), ('qwen', 'Qwen'), ('', 'Gemma 3'), ('huggingface', 'Hugging Face')]),
  ('Runs on', [('nvidia', 'NVIDIA'), ('amd', 'AMD'), ('intel', 'Intel'), ('', 'Windows'), ('apple', 'Apple silicon <small>next</small>'), ('linux', 'Linux <small>next</small>')]),
  ('Exports to', [('ollama', 'Ollama'), ('lmstudio', 'LM Studio'), ('', 'llama.cpp'), ('huggingface', 'Transformers and PEFT')]),
  ('Checked against', [('pytorch', 'PyTorch'), ('huggingface', 'Transformers, PEFT, tokenizers'), ('', 'llama.cpp')])]
def foot(page):
    col = lambda t, l: f'<div><p class="eyebrow">{t}</p>{"".join(l)}</div>'; a = lambda u, t: f'<a href="{u}">{t}</a>'; to = lambda k, t, p='': f'<a data-to="{k}"{f""" data-path="{p}" """ if p else ""} hidden>{t}</a>'
    return f'''
  <footer class="foot{'' if page == '/' else ' plain'}">
    {'<img class="hills" src="img/hills.webp?7" width="2880" height="960" alt="" loading="lazy">' if page == '/' else ''}
    <div class="wrap foot-w" id="works-with"><h2>Built with, and works with</h2>
      <div class="foot-cols">{''.join(f'<div><h3>{t}</h3><ul>' + ''.join(f'<li>{f"""<svg viewBox="0 0 24 24" aria-hidden="true"><use href="img/logos.svg#{k}"/></svg>""" if k else "<i></i>"}<span>{n}</span></li>' for k, n in l) + '</ul></div>' for t, l in WITH)}</div>
      <p class="copy">Names and logos belong to their owners. Owlore is independent, and none of them endorses it.</p></div>
    <div class="wrap foot-in">
      <div class="foot-brand">
        <a class="brand brand-lg" href="/" aria-label="Owlore home">{logo}<span>Owlore</span></a>
        <p>Teach it once. It remembers.</p>
        <div class="seals small"><span>MIT</span><span>NO<br>CLOUD</span><span>NO<br>KEYS</span></div>
        <p class="copy">© 2026 Owlore · MIT License · <a href="/licenses">Licenses</a></p>
      </div>
      {col('Product', [a('/download', 'Download'), a('/engine', 'Engine'), a('/try', 'Try it'), a('/3d/', '3D studio')])}
      {col('Resources', [a('/learn', 'Learn'), a('/teach', 'Teach Me'), a('/engine#proof', 'Proof'), a('/roadmap', 'Roadmap')])}
      {col('Connect', [a('/community', 'Community'), a('/token', 'Token'), to('x', 'X'), to('telegram', 'Telegram'), to('github', 'GitHub')])}
    </div>
  </footer>
  '''
HEAD = f'''
{icon}
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Brygada+1918:wght@400;500&family=Libre+Franklin:wght@400;500;700&family=Sometype+Mono&display=swap" rel="stylesheet">
<link rel="stylesheet" href="style.css?0">
<link rel="stylesheet" href="pages.css?0">
'''
def at(n): return '/' + n.removesuffix('.html').removesuffix('index')   # the address a page has online: nobody sees .html
def head(p, s):
    if p.name == '404.html': return '<base href="/">' + HEAD + '<meta name="robots" content="noindex">\n'   # shown at any address, however deep
    if p.name == 'admin.html': return HEAD + '<meta name="robots" content="noindex">\n'
    t, d = re.search(r'<title>(.*?)</title>', s)[1], re.search(r'name="description" content="([^"]*)"', s)[1]; u = f"{SITE}{at(p.name)}"
    og = {'og:type': 'website', 'og:site_name': 'Owlore', 'og:title': t, 'og:description': d, 'og:image': f'{SITE}/img/share.png', **({'og:url': u} if SITE else {})}
    return HEAD + ''.join(f'<meta property="{k}" content="{v}">\n' for k, v in og.items()) + '<meta name="twitter:card" content="summary_large_image">\n' + (f'<link rel="canonical" href="{u}">\n' if SITE else '')
def stamp(s, base):
    def one(m):
        f = base / m[1]; return f'{m[1]}?{hashlib.sha256(f.read_bytes()).hexdigest()[:8]}' if f.is_file() else m[0]
    return re.sub(r'([\w./-]+\.(?:js|css|wasm))\?\w+', one, s)
def write(p, s):
    if s != read(p): p.write_text(s, 'utf8', newline='\n')
for p in sorted(S.glob('*.js')): write(p, stamp(read(p), S))   # the workers they start
for p in sorted(S.glob('*.html')):
    s = read(p); fill = lambda k, t, s: re.sub(rf'(<!--{k}-->).*?(<!--/{k}-->)', lambda m: m[1] + t + m[2], s, flags=re.S)
    if p.name == 'licenses.html': s = fill('notices', html.escape(read(S.parent / 'LICENSE'), quote=False), s); shutil.copy(S.parent / 'THIRD_PARTY_NOTICES.md', S / 'third-party-notices.txt')
    s = fill('head', head(p, s), fill('nav', nav(at(p.name)), fill('foot', foot(at(p.name)), s)))
    for m in set(re.findall(r'data-(?:size|sha)="([^"]+)"', s)):
        f = S / m
        if not f.is_file(): print('not built yet:', m); continue
        b = f.read_bytes(); s = re.sub(rf'(data-size="{re.escape(m)}">)[^<]*', rf'\g<1>{len(b) / 1e6:.0f} MB', s); s = re.sub(rf'(data-sha="{re.escape(m)}">)[^<]*', rf'\g<1>{hashlib.sha256(b).hexdigest()}', s)
    write(p, stamp(s, S))
    for u in re.findall(r'(?:href|src)="/?([^"#:?]+)', s): u = u.lstrip('/'); assert not u.endswith('.html') and any((S / f).is_file() for f in (u, u + '.html', u + 'index.html')) or u.startswith(('data', 'http', 'mailto', 'download/')), f'{p.name} points at {u}, which is not there'
names = [p.name for p in sorted(S.glob('*.html')) if p.name not in ('404.html', 'admin.html')] + ['3d/index.html']
(S / 'robots.txt').write_text('User-agent: *\nAllow: /\n' + (f'Sitemap: {SITE}/sitemap.xml\n' if SITE else ''), 'utf8', newline='\n')
if SITE: (S / 'sitemap.xml').write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + ''.join(f"<url><loc>{SITE}{at(n)}</loc></url>\n" for n in names) + '</urlset>\n', 'utf8', newline='\n')
else: print('no SITE in tools/pages.py yet: links to the site show no picture, and there is no sitemap')
big = [f for f in S.rglob('*') if f.is_file() and f.stat().st_size > 25 << 20]; assert not big, f'above 25 MB, some hosts refuse it: {big}'
print('ok')
