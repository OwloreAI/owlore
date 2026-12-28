"""Nali as the logo: python tools/logo.py. Reads his squares from desktop/ui/skins.js and writes every icon and the SVGs in the pages.
Needs opencv-python."""
import os, re, struct
import cv2, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); path = lambda p: os.path.join(ROOT, p)
src = open(path('desktop/ui/skins.js'), encoding='utf8').read(); half = re.findall(r"'([^']*)'", src[src.index('NALI = ['):src.index('].map')]); G = [r + r[::-1] for r in half]
C = {'#': '#1f8f80', '=': '#146558', '.': '#d9efe9', ':': '#8fcabf', 'v': '#f0a020', 'w': '#ffffff', 'o': '#101417'}
assert len(G) == 18 and all(len(r) == 16 for r in G)
def runs(rows, pick=lambda k: k):
    """Neighbours of one colour as one path each, so no seams show at small sizes."""
    d = {}
    for j, r in enumerate(rows):
        i = 0
        while i < 16:
            k, n = pick(r[i]), 1
            while i + n < 16 and pick(r[i + n]) == k: n += 1
            if k != ' ': d[k] = d.get(k, '') + f'M{i} {j}h{n}v1h-{n}z'
            i += n
    return ''.join(f'<path fill="{C[k]}" d="{p}"/>' for k, p in d.items())
HEAD = G[:16]   # without the feet he is 16 by 16, so every icon size falls on whole pixels
logo = f'<svg viewBox="0 0 16 16" shape-rendering="crispEdges" aria-hidden="true">{runs(HEAD)}</svg>'
icon = 'data:image/svg+xml,' + f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16' shape-rendering='crispEdges'>{runs(HEAD)}</svg>".replace('"', "'").replace('#', '%23').replace('<', '%3C').replace('>', '%3E')
# the hero: separate squares, with pupils that can move and lids that can close
sq = lambda i, j, k: f'<rect x="{i + .04:g}" y="{j + .04:g}" width=".92" height=".92" rx=".12" fill="{C[k]}"/>'
cells = [(i, j, k) for j, r in enumerate(G) for i, k in enumerate(r) if k != ' ']
hero = '<svg viewBox="0 0 16 18" aria-hidden="true">' + f'<g fill="var(--bg)">' + ''.join(f'<rect x="{i - .02:g}" y="{j - .02:g}" width="1.04" height="1.04"/>' for i, j, _ in cells) + '</g>' + ''.join(sq(i, j, 'w' if k == 'o' else k) for i, j, k in cells) \
    + '<g class="pupils">' + ''.join(sq(i, j, k) for i, j, k in cells if k == 'o') + '</g><g class="lids">' + ''.join(sq(i, j, '#') for i, j, k in cells if k in 'wo') + '</g></svg>'
for f in ('site/index.html',):   # the other pages take theirs from here: run tools/pages.py after this
    s = open(path(f), encoding='utf8').read(); s = re.sub(r'(<link rel="icon" href=")[^"]*', lambda m: m[1] + icon, s)
    s = re.sub(r'(<a class="brand[^>]*>)<svg.*?</svg>', lambda m: m[1] + logo, s, flags=re.S); s = re.sub(r'(<div class="owl"[^>]*>).*?(</div>)', lambda m: m[1] + hero + m[2], s, flags=re.S); open(path(f), 'w', encoding='utf8', newline='\n').write(s)
f = path('crates/scene/studio/page.html'); s = open(f, encoding='utf8').read(); open(f, 'w', encoding='utf8', newline='\n').write(re.sub(r'(<a class="logo"[^>]*>)<svg.*?</svg>', lambda m: m[1] + logo, s, flags=re.S))   # then run crates/scene/studio/build.py
def png(n):
    a = np.zeros((16, 16, 4), np.uint8)
    for j, r in enumerate(HEAD):
        for i, k in enumerate(r):
            if k != ' ': a[j, i] = [int(C[k][5:7], 16), int(C[k][3:5], 16), int(C[k][1:3], 16), 255]
    return cv2.imencode('.png', a.repeat(n // 16, 0).repeat(n // 16, 1))[1].tobytes()
for f, n in (('icons/32x32.png', 32), ('icons/128x128.png', 128), ('icons/128x128@2x.png', 256), ('icons/icon.png', 256), ('ui/icon.png', 128)): open(path('desktop/' + f), 'wb').write(png(n))
sizes, at = [(n, png(n)) for n in (16, 32, 48, 64, 256)], 6 + 16 * 5; ico = struct.pack('<3H', 0, 1, 5)
for n, b in sizes: ico += struct.pack('<4B2H2I', n % 256, n % 256, 0, 0, 1, 32, len(b), at); at += len(b)
open(path('desktop/icons/icon.ico'), 'wb').write(ico + b''.join(b for _, b in sizes)); print('ok')
