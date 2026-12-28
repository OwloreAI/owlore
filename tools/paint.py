"""The four paintings behind the cards, made from nothing but numbers:
    python tools/paint.py [name|all] [out folder] [width] [samples]
The land and the sky are computed here, Blender lights them (render.py), and a fine brush goes over the result.
Needs numpy, opencv-python and Blender (its program in the BLENDER variable if it is not found)."""
import glob, json, os, shutil, subprocess, sys, tempfile
import cv2, numpy as np
N, SIZE = 2048, 40.0   # the height map, and how wide it is in the world
F = np.float32; HERE = os.path.dirname(os.path.abspath(__file__))

def noise(rng, n, cells):
    g = rng.random((cells + 3, cells + 3)).astype(F); k = np.linspace(1, cells + 1, n, dtype=F)
    x, y = np.meshgrid(k, k); return cv2.remap(g, x, y, cv2.INTER_CUBIC)
def fbm(rng, n, cells, octaves, gain=.5):
    out, a, s = np.zeros((n, n), F), 1.0, 0.0
    for i in range(octaves):
        c = cells * 2 ** i
        if c >= n: break
        out += a * noise(rng, n, c); s += a; a *= gain
    return out / s
def ridged(rng, cells, octaves):
    out, w, a = np.zeros((N, N), F), 1.0, 1.0
    for i in range(octaves):
        c = cells * 2 ** i
        if c >= N: break
        r = (1 - np.abs(noise(rng, N, c) * 2 - 1)) ** 2; out += a * r * w; w = np.clip(r * 1.6, 0, 1); a *= .5
    return out
smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
rgb = lambda h: np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], F)
lin = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4).astype(F)
yy, xx = np.mgrid[0:N, 0:N].astype(F) / N; X, Y = (xx - .5) * SIZE, yy * SIZE
def mix(a, b, m): return a * (1 - m[..., None]) + b * m[..., None]
def flat(c): return np.broadcast_to(rgb(c), (N, N, 3))
def slope(h, s=2): gy, gx = np.gradient(cv2.GaussianBlur(h, (0, 0), s), SIZE / N); return np.hypot(gx, gy)

def rain(h, rng, rounds=8, drops=70000, bite=.35):
    """Water running downhill cuts gullies and leaves its load where it slows down."""
    n = 1024; m = cv2.resize(h, (n, n), interpolation=cv2.INTER_AREA); first = m.copy()
    for _ in range(rounds):
        p = rng.uniform(1, n - 2, (drops, 2)); d = np.zeros((drops, 2)); speed, water, load = np.ones(drops), np.ones(drops), np.zeros(drops)
        for _ in range(55):
            i = p.astype(int); f = p - i; k = i[:, 1] * n + i[:, 0]; r = m.ravel(); a, b, c, e = r[k], r[k + 1], r[k + n], r[k + n + 1]; fx, fy = f[:, 0], f[:, 1]
            z = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + e * fx) * fy; g = np.stack([(b - a) * (1 - fy) + (e - c) * fy, (c - a) * (1 - fx) + (e - b) * fx], 1)
            d = d * .15 - g * .85; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; q = np.clip(p + d, 1, n - 2.01); i2 = q.astype(int); f2 = q - i2; k2 = i2[:, 1] * n + i2[:, 0]
            z2 = (r[k2] * (1 - f2[:, 0]) + r[k2 + 1] * f2[:, 0]) * (1 - f2[:, 1]) + (r[k2 + n] * (1 - f2[:, 0]) + r[k2 + n + 1] * f2[:, 0]) * f2[:, 1]
            drop = z - z2; room = np.maximum(drop, .0004) * speed * water * 5; put = np.where(drop < 0, np.minimum(-drop, load), np.maximum(load - room, 0) * .25); take = np.where(drop > 0, np.minimum(np.maximum(room - load, 0) * bite, drop * .6), 0) * (z > 0)
            v = put - take; load += take - put; delta = sum(np.bincount(k + o, v * w, n * n) for o, w in ((0, (1 - fx) * (1 - fy)), (1, fx * (1 - fy)), (n, (1 - fx) * fy), (n + 1, fx * fy)))
            m = m + np.clip(delta, -.02, .02).reshape(n, n).astype(F); speed = np.sqrt(np.maximum(speed ** 2 + drop * 12, .05)); speed = np.minimum(speed, 3); water *= .975; p = q
    return h + cv2.resize(cv2.GaussianBlur(m - first, (0, 0), .6), (N, N), interpolation=cv2.INTER_CUBIC)

def sky(s, rng):
    """A panorama as Blender reads it: colours by height, a glow at the sun, and lit clouds on two layers."""
    w, h = 4096, 2048; top = h // 2 + 40; j, i = np.mgrid[0:top, 0:w].astype(F); el = (.5 - (j + .5) / h) * np.pi; az = ((i + .5) / w - .5) * 2 * np.pi
    dx, dy, dz = -np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el); v = np.clip(dz, 0, 1); c = s['sky']; pos = np.array([0, .10, .28, .75])[:len(c)]
    out = np.stack([np.interp(v, pos, [lin(rgb(x))[k] for x in c]) for k in range(3)], -1).astype(F)
    sun = np.array(s['sun'], float); sun /= np.linalg.norm(sun); near = np.clip(dx * sun[0] + dy * sun[1] + dz * sun[2], 0, 1); warm = lin(rgb(s['sunlight'])); out += warm * (near ** 6 * .28 + near ** 60 * .5)[..., None]
    for height, cells, stretch, cover, soft, thick in s['clouds']:
        n = 2048; d = fbm(rng, n, cells, 9, .6); warp = fbm(rng, n, cells * 2, 5) - .5; q = height / np.maximum(dz, .012)
        def density(x, y):
            a, b = (x * stretch[0] * 150 + n / 2).astype(F), (y * stretch[1] * 150).astype(F); r = cv2.remap(warp, a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * 90
            return smooth(cover, cover + soft, cv2.remap(d, a + r, b + r, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
        x, y = dx * q, dy * q; m = density(x, y); depth = sum(density(x + sun[0] * k, y + sun[1] * k) for k in np.array([.05, .12, .22, .36, .55]) * height) / 5
        light = np.exp(-depth * 2.6) * .75 + .25 * np.exp(-m * 1.4) + near ** 8 * .5 * (1 - m); body = lin(rgb(s['cloudlow'])) * (1 - np.clip(light, 0, 1))[..., None] + lin(rgb(s['cloudtop'])) * np.clip(light, 0, 1.4)[..., None]
        a = (1 - np.exp(-m * thick)) * smooth(.012, .09, dz); out = out * (1 - a[..., None]) + body * a[..., None]
    full = np.empty((h, w, 3), F); full[:top] = out; full[top:] = lin(rgb(s['far'])) * .6; return full * s.get('skypower', 1.25)

def valley(rng):
    n0, n1, e = fbm(rng, N, 18, 6), fbm(rng, N, 6, 6), ridged(rng, 6, 7); river = X - 1.2 * np.sin(Y * .42 + .5) - .12 * Y; bank = np.abs(river)
    d = bank + (n1 - .5) * 6 + (fbm(rng, N, 30, 5) - .5) * 1.5; far = smooth(5, 10, Y)
    h = -.16 + .2 * smooth(.45, 1.6, bank + (n0 - .5) * 1.8) + .22 * n0 * smooth(.6, 2.4, bank) + smooth(2.2, 5.5, d) * .9 * far + smooth(4.3, 5.0, d) * far * (2.0 + 1.5 * n1) + smooth(5.4, 5.9, d) * far * .8 + smooth(5, 12, d) * e * 1.1 + smooth(24, 37, Y) * e * 2.4
    h = rain(h, rng); st = slope(h); n = fbm(rng, N, 50, 5); layer = .5 + .5 * np.sin(h * 16 + n0 * 6 + n * 3)
    rock = mix(mix(flat('b79a83'), flat('8f7263'), layer * .75), flat('6f5e58'), smooth(.5, .68, n) * .6); green = mix(flat('56632f'), flat('8a8446'), smooth(.42, .6, n0))
    c = mix(green, rock, smooth(.75, 1.35, st + (n - .5) * .5)); c = mix(c, flat('9c8a6e'), smooth(.075, .01, h)); return h, c, smooth(.44, .56, fbm(rng, N, 15, 5)) * smooth(1.3, .7, st) * smooth(.06, .16, h) * smooth(1.2, 2.2, bank)
def islands(rng):
    k, e = fbm(rng, N, 6, 7), ridged(rng, 7, 7); h = (k - .62) * 1.6 - .1 - .7 * smooth(8, 4, Y)
    for x, y, r, up in ((-4.4, 11.5, 2.4, 2.1), (-7.6, 14, 2.6, 1.5), (5.4, 15.5, 2.7, 2.6), (8.8, 13.5, 1.9, 1.3), (.9, 21, 2.2, 1.7), (-11, 24, 4.5, 3.1), (10, 27, 5, 3.0), (2.3, 7.6, .7, .32), (-2.0, 6.0, .55, .22), (1.2, 33, 7, 2.5)):
        d = np.hypot(X - x, (Y - y) * .85) / r + (k - .5) * 1.3; body = np.clip(1 - d, 0, 1); h = np.maximum(h, up * (smooth(0, .22, body) * .38 + body ** .8 * .5 * (.55 + .5 * e)) - .16)
    d = np.hypot((X - 2.5) * .8, Y - 2.3) + (k - .5) * 1.5; h = np.maximum(h, .38 * smooth(1.25, .3, d) - .1 + .1 * k * smooth(1.2, .5, d))
    h = rain(h, rng, 5); st = slope(h); n = fbm(rng, N, 50, 5); rock = mix(flat('8d8088'), flat('5f5666'), smooth(.42, .62, n)); c = mix(mix(flat('6d6a5c'), flat('8b8068'), smooth(.42, .6, n)), rock, smooth(.6, 1.2, st)); c = mix(c, flat('75696b'), smooth(.06, .0, h))
    return h, c, smooth(.40, .5, fbm(rng, N, 18, 5)) * smooth(1.7, 1.0, st) * smooth(.06, .16, h)
def peaks(rng):
    k, e = fbm(rng, N, 6, 7), ridged(rng, 5, 9); lake = np.hypot(X + 1.4, (Y - 7.5) * .62) + (k - .5) * 3.4; up = smooth(3.6, 14, lake)
    h = -.16 + smooth(2.9, 4.6, lake) * .26 + .12 * k * smooth(3, 5, lake) + up * e * 1.6 + smooth(15, 27, Y) * e * 1.5
    for x, y, r, t in ((6.2, 24, 6.2, 5.0), (-7.5, 27, 6, 3.4), (-1.0, 33, 6, 3.2), (13, 21, 5, 3.0)): d = np.hypot(X - x, Y - y) / r + (k - .5) * .5; h += t * np.clip(1 - d, 0, 1) ** 1.25 * (.45 + .55 * e)
    h = rain(h, rng, 11, bite=.45); st = slope(h, 1.5); n = fbm(rng, N, 60, 5); rock = mix(flat('5d5868'), flat('857c86'), smooth(.4, .6, n)); c = mix(flat('f2f1f6'), rock, smooth(1.0, 1.35, st + (n - .5) * 1.1)); return h, c, smooth(.44, .54, fbm(rng, N, 13, 5)) * smooth(1.2, .7, st) * smooth(.08, .18, h) * smooth(2.0, 1.1, h)
def flats(rng):
    k, n = fbm(rng, N, 9, 7), fbm(rng, N, 50, 5); wall = fbm(rng, N, 34, 5); h = (k - .55) * .5 - .03; top = np.zeros((N, N), F)
    for x, y, r, up, s in ((-6.2, 16, 2.9, 2.5, .8), (6.4, 13.5, 2.0, 2.9, 1), (8.9, 15.5, .7, 2.2, 1), (-9.7, 14.2, .55, 1.7, 1), (.8, 27, 3.4, 2.3, .8), (13, 26, 4.5, 2.8, .7), (-15, 29, 5, 2.7, .7), (3.2, 34, 3, 1.8, .8)):
        d = np.hypot(X - x, (Y - y) * s) / r + (k - .5) * 1.7 + (wall - .5) * .55 * min(1, 1 / r + .3); a = smooth(1.75, .75, d) ** 1.6 * .42 + smooth(.86, .79, d) * .30 + smooth(.74, .69, d) * .22 + smooth(.62, .3, d) * .06; h = np.maximum(h, up * a + (k - .55) * .3 - .03)
    h = rain(h, rng, 5); st = slope(h, 1.5); layer = .5 + .5 * np.sin(h * 21 + k * 3); fine = .5 + .5 * np.sin(h * 63 + n * 3); rock = mix(mix(flat('a5654a'), flat('7a4437'), layer * .8), flat('c08a66'), fine * .4)
    c = mix(mix(flat('b08565'), flat('8f6750'), smooth(.4, .62, n)), rock, smooth(.45, 1.0, st)); return h, mix(c, flat('7d5d50'), smooth(.05, 0, h)), smooth(.5, .6, fbm(rng, N, 24, 5)) * smooth(.6, .3, st)

SCENES = {
    'canyon': dict(seed=11, land=valley, horizon=.60, eye=.50, haze=38, exposure=.5, sun=(-.80, -.22, .50), power=4.6, sunlight='ffd9a8', far='b9bfcb', water='283a32', ripple=.7, strata=2.6, crag=.2, sky=('e9d8c8', 'c3cfde', '8fb0d6', '4f7fbd'), cloudtop='fff4e4', cloudlow='9aa0b4',
        clouds=((1.0, 9, (1, 1), .50, .10, 3.2),), firs=9000, fir=.62, fircol=('1c2c18', '34451f'), bushes=2600, bush=.34, bushcol=('3c5220', '6d7a2c'), grass=42000, blade=.045, grasscol=('55622c', '8f8a50'), stones=2200, stonecol='9a8c80'),
    'bay': dict(seed=5, land=islands, horizon=.54, eye=.55, haze=36, exposure=.6, sun=(-.52, .80, .17), power=3.4, sunlight='ffb998', far='b8a3bd', water='4a4860', ripple=.9, strata=1.6, crag=.16, sky=('ffc9ae', 'e9b3bd', 'a99cc9', '6b72ae'), cloudtop='ffd0bd', cloudlow='82769f',
        clouds=((1.3, 7, (1, .8), .49, .12, 2.4), (2.6, 14, (.35, 1), .5, .2, .7)), firs=9000, fir=.42, fircol=('1d2a22', '35432e'), bushes=1500, bush=.2, bushcol=('3a4630', '5f6340'), grass=5000, blade=.04, grasscol=('7d7a52', 'a89a6c'), stones=2600, stonecol='7d7480'),
    'snow': dict(seed=21, land=peaks, horizon=.58, eye=.50, haze=42, sun=(-.72, .10, .34), power=3.6, sunlight='ffd2b4', far='b6bddb', water='33435f', ripple=.45, strata=1, crag=.16, sky=('f3d9d3', 'c9cbe3', '8fa7d6', '4b6db3'), cloudtop='fff1e8', cloudlow='9ea6c6',
        clouds=((1.2, 7, (1, .9), .47, .11, 2.8),), firs=9000, firnear=3, fir=.52, fircol=('18251f', '2c3a30'), stones=1500, stonecol='77727e', exposure=.2),
    'gold': dict(seed=8, land=flats, horizon=.52, eye=.45, haze=52, exposure=.55, sun=(-.74, .42, .17), power=4.4, sunlight='ffac5e', far='dca27c', water='5c4238', ripple=.55, strata=5, crag=.14, sky=('ffc877', 'f3ab78', 'b78f9c', '66709f'), cloudtop='ffcf8c', cloudlow='96707e',
        clouds=((1.4, 7, (1, .7), .49, .12, 2.2), (2.8, 12, (.3, 1), .5, .2, .8)), bushes=1800, bush=.12, bushcol=('5a5530', '7d6a3c'), grass=2500, blade=.035, grasscol=('9a7d45', 'b8965a'), stones=3200, stonecol='9b6a52'),
}

def paint(img, rng, strength=.6):
    """A fine brush over the render: short strokes along the shapes, thin enough that the detail stays."""
    H, W = img.shape[:2]; k = W / 1184; img = img.astype(F); g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.2); sx, sy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    J = [cv2.GaussianBlur(x, (0, 0), 4) for x in (sx * sx - sy * sy, 2 * sx * sy, sx * sx + sy * sy)]; ang = np.where(np.hypot(J[0], J[1]) / (J[2] + 60) > .2, .5 * np.arctan2(J[1], J[0]) + np.pi / 2, .15)
    canvas = cv2.GaussianBlur(img, (0, 0), 2)
    for width, length, gap in ((5, 17, 3.4), (3, 10, 2.1), (2, 6, 1.5)):
        width = max(1, round(width * k)); y, x = np.mgrid[0:H:gap, 0:W:gap]; p = np.stack([x.ravel(), y.ravel()], 1) + rng.uniform(-gap / 2, gap / 2, (x.size, 2)); p = p[rng.permutation(len(p))]; i, j = np.clip(p[:, 0], 0, W - 1).astype(int), np.clip(p[:, 1], 0, H - 1).astype(int)
        keep = np.abs(canvas - img).mean(-1)[j, i] > (0 if width > 3 else 4); i, j = i[keep], j[keep]; a = ang[j, i] + rng.normal(0, .18, len(i)); L = length * k * rng.uniform(.5, 1.1, len(i)) * 4; c = img[j, i] * rng.normal(1, .025, (len(i), 1)); e, f = (np.cos(a) * L).astype(int), (np.sin(a) * L).astype(int)
        for q in range(len(i)): cv2.line(canvas, (int(i[q] * 8 - e[q]), int(j[q] * 8 - f[q])), (int(i[q] * 8 + e[q]), int(j[q] * 8 + f[q])), c[q].tolist(), width, cv2.LINE_8, 3)
    return np.clip(img * (1 - strength) + cv2.GaussianBlur(canvas, (0, 0), .5) * strength, 0, 255).astype(np.uint8)

def make(name, out, width, samples):
    s = dict(SCENES[name]); rng = np.random.default_rng(s['seed']); h, tint, wood = s.pop('land')(rng); blender = os.environ.get('BLENDER') or shutil.which('blender') or sorted(glob.glob('C:/Program Files/Blender Foundation/*/blender.exe'))[-1]
    with tempfile.TemporaryDirectory() as tmp:
        f = lambda n: os.path.join(tmp, n); np.savez(f('scene.npz'), h=h, tint=tint.astype(F), wood=wood.astype(F), cfg=json.dumps(s)); cv2.imwrite(f('sky.hdr'), sky(s, rng)[..., ::-1])
        r = subprocess.run([blender, '-b', '--factory-startup', '-t', os.environ.get('THREADS', '0'), '--python-exit-code', '1', '-P', os.path.join(HERE, 'render.py'), '--', f('scene.npz'), f('sky.hdr'), f('out.png'), str(width), str(samples)], capture_output=True, text=True, errors='replace')
        img = cv2.imread(f('out.png'))
        if r.returncode or img is None: sys.exit(r.stdout[-3000:] + r.stderr[-3000:])
    cv2.imwrite(os.path.join(out, name + '.webp'), paint(img, rng), [cv2.IMWRITE_WEBP_QUALITY, 88]); print(name)
if __name__ == '__main__':
    a = sys.argv[1:] + [None] * 4
    for name in (SCENES if a[0] in (None, 'all') else [a[0]]): make(name, a[1] or os.path.join(HERE, '..', 'site', 'img'), int(a[2] or 1480), int(a[3] or 64))
