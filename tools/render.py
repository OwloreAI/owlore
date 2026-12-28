"""Run inside Blender by paint.py: blender -b --factory-startup -P tools/render.py -- scene.npz sky.hdr out.png width samples"""
import json, math, sys
import bpy, numpy as np
npz, skyfile, out, width, samples = sys.argv[sys.argv.index('--') + 1:]; width, samples = int(width), int(samples)
D = np.load(npz); h, tint, wood = D['h'], D['tint'], D['wood']; s = json.loads(str(D['cfg'])); N, SIZE = h.shape[0], 40.0; rng = np.random.default_rng(s['seed'])
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; W, H = 1184, 840

def lin(c): c = np.asarray(c, float); return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def col(x): return (*lin([int(x[i:i + 2], 16) / 255 for i in (0, 2, 4)]), 1)
def at(m, x, y):
    a, b = np.clip((x / SIZE + .5) * N, 0, N - 1.001), np.clip(y / SIZE * N, 0, N - 1.001); i, j = a.astype(int), b.astype(int); a, b = a - i, b - j
    if m.ndim == 3: a, b = a[..., None], b[..., None]
    return (m[j, i] * (1 - a) + m[j, i + 1] * a) * (1 - b) + (m[j + 1, i] * (1 - a) + m[j + 1, i + 1] * a) * b
def mesh(name, v, f, mat=None, smooth=False):
    m = bpy.data.meshes.new(name); v, f = np.asarray(v, np.float32), np.asarray(f, np.int32); k = f.shape[1]
    m.vertices.add(len(v)); m.vertices.foreach_set('co', v.ravel()); m.loops.add(f.size); m.loops.foreach_set('vertex_index', f.ravel())
    m.polygons.add(len(f)); m.polygons.foreach_set('loop_start', np.arange(0, f.size, k, dtype=np.int32)); m.polygons.foreach_set('use_smooth', np.full(len(f), smooth)); m.update(calc_edges=True)
    o = bpy.data.objects.new(name, m); sc.collection.objects.link(o)
    if mat: m.materials.append(mat)
    return o

class Mat:
    """A material whose light fades into the haze with distance."""
    def __init__(self, name, rough=.9, spec=.2):
        self.m = bpy.data.materials.new(name); self.m.use_nodes = True; self.n, self.l = self.m.node_tree.nodes, self.m.node_tree.links; self.n.clear()
        self.b = self.add('ShaderNodeBsdfPrincipled'); self.b.inputs['Roughness'].default_value = rough; self.b.inputs['Specular IOR Level'].default_value = spec
        lp = self.add('ShaderNodeLightPath'); far = self.math('DIVIDE', lp.outputs['Ray Length'], s['haze']); e = self.math('EXPONENT', self.math('MULTIPLY', self.math('POWER', far, 1.35), -1)); f = self.math('SUBTRACT', 1, e)
        f = self.math('MULTIPLY', f, self.math('MAXIMUM', lp.outputs['Is Camera Ray'], lp.outputs['Is Glossy Ray']))
        em = self.add('ShaderNodeEmission'); em.inputs[0].default_value = col(s['far']); mx = self.add('ShaderNodeMixShader'); o = self.add('ShaderNodeOutputMaterial')
        self.l.new(f, mx.inputs[0]); self.l.new(self.b.outputs[0], mx.inputs[1]); self.l.new(em.outputs[0], mx.inputs[2]); self.l.new(mx.outputs[0], o.inputs[0]); self.m.cycles.emission_sampling = 'NONE'
    def add(self, t): return self.n.new(t)
    def math(self, op, a, b=0):
        n = self.add('ShaderNodeMath'); n.operation = op
        for i, x in enumerate((a, b)):
            if isinstance(x, (int, float)): n.inputs[i].default_value = x
            else: self.l.new(x, n.inputs[i])
        return n.outputs[0]
    def noise(self, scale, detail=6, rough=.6, stretch=(1, 1, 1)):
        g, mp, n = self.add('ShaderNodeNewGeometry'), self.add('ShaderNodeMapping'), self.add('ShaderNodeTexNoise'); mp.inputs['Scale'].default_value = stretch
        self.l.new(g.outputs['Position'], mp.inputs[0]); self.l.new(mp.outputs[0], n.inputs['Vector']); n.inputs['Scale'].default_value = scale; n.inputs['Detail'].default_value = detail; n.inputs['Roughness'].default_value = rough; return n.outputs[0]
    def bump(self, hgt, dist, strength=1.0, after=None):
        b = self.add('ShaderNodeBump'); b.inputs['Distance'].default_value = dist; b.inputs['Strength'].default_value = strength; self.l.new(hgt, b.inputs['Height'])
        if after: self.l.new(after.outputs[0], b.inputs['Normal'])
        self.l.new(b.outputs[0], self.b.inputs['Normal']); return b
    def times(self, color, fac, lo, hi):
        """colour x (lo..hi) as fac goes from .3 to .7"""
        r = self.add('ShaderNodeMapRange'); r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = .3, .7, lo, hi; self.l.new(fac, r.inputs[0])
        v = self.add('ShaderNodeVectorMath'); v.operation = 'SCALE'; self.l.new(color, v.inputs[0]); self.l.new(r.outputs[0], v.inputs['Scale']); return v.outputs[0]

# ---------- the ground: a fan of quads that get larger with distance ----------
cols, rows = 900, 1000; u = np.linspace(-1.45, 1.45, cols); t = np.geomspace(.22, SIZE - 1.2, rows); U, T = np.meshgrid(u, t); X, Y = U * .82 * T, .4 + T; X = np.clip(X, -19.8, 19.8)
Z = at(h, X, Y); idx = np.arange(rows * cols).reshape(rows, cols); q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
g = Mat('ground'); land = mesh('land', np.stack([X, Y, Z], -1).reshape(-1, 3), q, g.m, True)
ca = land.data.color_attributes.new('tint', 'FLOAT_COLOR', 'POINT'); c = np.ones((rows * cols, 4), np.float32); c[:, :3] = lin(at(tint, X, Y)).reshape(-1, 3); ca.data.foreach_set('color', c.ravel())
a = g.add('ShaderNodeAttribute'); a.attribute_name = 'tint'; k = g.times(a.outputs['Color'], g.noise(2.2, 8), .72, 1.25); k = g.times(k, g.noise(26, 10, .7), .62, 1.35); g.l.new(k, g.b.inputs['Base Color'])
crag = g.noise(3.5, 14, .62, (1, 1, s.get('strata', 1))); g.bump(g.noise(60, 8, .7), .012, .8, g.bump(crag, s.get('crag', .18), s.get('rough', .8)))

# ---------- water ----------
w = Mat('water', .02 + .03 * s['ripple'], .5); w.b.inputs['Base Color'].default_value = col(s['water']); w.b.inputs['IOR'].default_value = 1.33
w.bump(w.noise(3.2, 6, .55, (.55, 2.2, 1)), .012 * s['ripple'], 1, w.bump(w.noise(22, 4, .5, (.5, 1.7, 1)), .0016 * s['ripple']))
mesh('water', [(-60, -2, 0), (60, -2, 0), (60, 60, 0), (-60, 60, 0)], [(0, 1, 2, 3)], w.m)

# ---------- things that stand on it ----------
def leafmat(name, c0, c1, thin=.35):
    m = Mat(name, .65, .3); r = m.add('ShaderNodeObjectInfo'); mx = m.add('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.inputs[6].default_value, mx.inputs[7].default_value = col(c0), col(c1); m.l.new(r.outputs['Random'], mx.inputs[0])
    m.l.new(m.times(mx.outputs[2], m.noise(45, 3), .6, 1.45), m.b.inputs['Base Color']); m.b.inputs['Transmission Weight'].default_value = 0; m.b.inputs['Subsurface Weight'].default_value = 0; return m
def cards(p, d, size, rng, wide=.45):
    """one thin quad at every point, lying along d"""
    n = rng.normal(size=d.shape); n = np.cross(d, n); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; L, B = d * size[:, None], n * size[:, None] * wide
    v = np.stack([p - B * .5, p + B * .5, p + L + B * .3, p + L - B * .3], 1).reshape(-1, 3); return v, np.arange(len(v)).reshape(-1, 4)
def fir(k, mat, snow=None):
    r = np.random.default_rng(k); P, Dn, S = [], [], []
    for z in np.linspace(.08, .985, 34):
        reach = .185 * (1 - z) ** .8 * r.uniform(.8, 1.15) + .008
        for th in np.arange(0, 2 * np.pi, 2 * np.pi / 9) + r.uniform(0, 6):
            th += r.normal(0, .2); R = reach * r.uniform(.6, 1.15); m = 11; f = np.linspace(.06, 1, m); drop = .30 + .35 * (1 - z)
            c = np.stack([np.cos(th) * R * f, np.sin(th) * R * f, z - drop * R * f ** 1.4 + .02 * f], 1)
            for side in (-1, 1):
                b = th + side * r.uniform(.5, 1.1, m); P.append(c); Dn.append(np.stack([np.cos(b), np.sin(b), np.full(m, -.35)], 1)); S.append((.046 * (1 - .55 * f) + .012) * r.uniform(.7, 1.3, m) * (1.15 - z * .6))
    P, Dn, S = np.concatenate(P), np.concatenate(Dn), np.concatenate(S); Dn /= np.linalg.norm(Dn, axis=1, keepdims=True); v, f = cards(P, Dn, S, r, .55)
    a = np.linspace(0, 2 * np.pi, 7)[:-1]; ring = lambda z, R: np.stack([np.cos(a) * R, np.sin(a) * R, np.full(6, z)], 1); tv = np.concatenate([ring(-.05, .014), ring(.95, .002)]); tf = np.array([(i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i) for i in range(6)])
    return mesh(f'fir{k}', np.concatenate([v, tv]), np.concatenate([f, tf + len(v)]), mat)
def bush(k, mat, n=5200):
    r = np.random.default_rng(100 + k); hubs = r.normal(size=(16, 3)) * (.21, .21, .17) + (0, 0, .5); rad = r.uniform(.11, .21, 16); i = r.integers(0, 16, n); d = r.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = hubs[i] + d * (rad[i] * r.uniform(.65, 1.05, n))[:, None]; p[:, 2] = np.maximum(p[:, 2], .02); e = d + r.normal(0, .6, (n, 3)); e /= np.linalg.norm(e, axis=1, keepdims=True); v, f = cards(p, e, r.uniform(.022, .045, n), r, .7)
    a = np.linspace(0, 2 * np.pi, 7)[:-1]; ring = lambda z, R: np.stack([np.cos(a) * R, np.sin(a) * R, np.full(6, z)], 1); tv = np.concatenate([ring(-.05, .03), ring(.55, .012)]); tf = np.array([(i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i) for i in range(6)])
    return mesh(f'bush{k}', np.concatenate([v, tv]), np.concatenate([f, tf + len(v)]), mat)
def tuft(k, mat):
    r = np.random.default_rng(200 + k); n = 70; p = np.c_[r.normal(0, .35, (n, 2)), np.zeros(n)]; lean = np.c_[r.normal(0, .33, (n, 2)), np.ones(n)]; hh = r.uniform(.5, 1.2, n)[:, None]; b = r.normal(size=(n, 3)) * (.035, .035, 0)
    m = p + lean * hh * .55; e = p + lean * hh + np.c_[lean[:, :2] * .5, np.zeros(n)]; return mesh(f'tuft{k}', np.stack([p - b, p + b, m + b * .7, m - b * .7, m - b * .7, m + b * .7, e + b * .1, e - b * .1], 1).reshape(-1, 3), np.arange(n * 8).reshape(-1, 4), mat)
def stone(k, mat):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=.5); o = bpy.context.object; r = np.random.default_rng(300 + k); v = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', v); v = v.reshape(-1, 3)
    for _ in range(11):   # cut flat faces off a ball
        n = r.normal(size=3); n /= np.linalg.norm(n); over = np.maximum(v @ n - r.uniform(.27, .42), 0); v -= over[:, None] * n * .92
    v *= (1, r.uniform(.6, .9), r.uniform(.5, .75)); o.data.vertices.foreach_set('co', v.ravel()); o.data.materials.append(mat); o.data.polygons.foreach_set('use_smooth', np.ones(len(o.data.polygons), bool)); return o
def scatter(kinds, x, y, size, sink=0.0):
    """Instances on tiny quads: Blender puts one copy on every face and scales it to the face."""
    z = at(h, x, y) - sink * size; th = rng.uniform(0, 2 * np.pi, len(x)); which = rng.integers(0, len(kinds), len(x))
    for i, o in enumerate(kinds):
        m = which == i; a, b = np.cos(th[m]) * size[m] / 2, np.sin(th[m]) * size[m] / 2; X_, Y_, Z_ = x[m], y[m], z[m]
        if not m.any(): o.hide_render = True; continue
        v = np.stack([np.stack([X_ - a + b, Y_ - b - a, Z_], 1), np.stack([X_ + a + b, Y_ + b - a, Z_], 1), np.stack([X_ + a - b, Y_ + b + a, Z_], 1), np.stack([X_ - a - b, Y_ - b + a, Z_], 1)], 1).reshape(-1, 3)
        p = mesh(o.name + '_at', v, np.arange(len(v)).reshape(-1, 4)); o.parent = p; p.instance_type = 'FACES'; p.use_instance_faces_scale = True; p.show_instancer_for_render = False
def spots(n, near, far, p):
    """n tries spread evenly over the picture rather than over the land; keeps those that p(x, y) lets through"""
    t = near * (far / near) ** (rng.random(n) ** .8); x = rng.uniform(-1.35, 1.35, n) * .82 * t; y = .4 + t; ok = (np.abs(x) < 19.5) & (y < SIZE - 1) ; x, y = x[ok], y[ok]; k = rng.random(len(x)) < p(x, y); return x[k], y[k]
gy, gx = np.gradient(h, SIZE / N); steep = np.hypot(gx, gy)
if s.get('firs'):
    f = leafmat('needles', *s['fircol']); x, y = spots(s['firs'], s.get('firnear', 3.5), 34, lambda x, y: at(wood, x, y)); scatter([fir(i, f.m) for i in range(4)], x, y, s['fir'] * rng.uniform(.55, 1.25, len(x)), .02)
if s.get('bushes'):
    f = leafmat('leaves', *s['bushcol']); x, y = spots(s['bushes'], 2.2, 24, lambda x, y: (at(steep, x, y) < .7) * (at(h, x, y) > .05) * (.25 + at(wood, x, y))); scatter([bush(i, f.m) for i in range(3)], x, y, s['bush'] * rng.uniform(.4, 1.3, len(x)), .06)
if s.get('grass'):
    f = leafmat('grass', *s['grasscol']); x, y = spots(s['grass'], .5, 9, lambda x, y: (at(steep, x, y) < .9) * (at(h, x, y) > .035)); scatter([tuft(i, f.m) for i in range(4)], x, y, s['blade'] * rng.uniform(.5, 1.4, len(x)), .02)
if s.get('stones'):
    f = Mat('stone'); r = f.add('ShaderNodeRGB'); r.outputs[0].default_value = col(s['stonecol']); f.l.new(f.times(r.outputs[0], f.noise(14, 9, .7), .5, 1.4), f.b.inputs['Base Color']); f.bump(f.noise(35, 10, .7), .02)
    x, y = spots(s['stones'], .9, 16, lambda x, y: (np.abs(at(h, x, y) - .02) < .09) * .8 + .04); scatter([stone(i, f.m) for i in range(5)], x, y, .03 + .17 * rng.random(len(x)) ** 5 + .012 * rng.random(len(x)), .18)

# ---------- light, sky, camera ----------
sun = np.array(s['sun'], float); sun /= np.linalg.norm(sun); L = bpy.data.lights.new('sun', 'SUN'); L.energy = s.get('power', 4.2); L.angle = .012; L.color = col(s['sunlight'])[:3]; o = bpy.data.objects.new('sun', L); sc.collection.objects.link(o); o.visible_glossy = False   # its glitter on the water comes from the sky picture
from mathutils import Vector
o.rotation_euler = Vector(sun).to_track_quat('Z', 'Y').to_euler()
wd = bpy.data.worlds.new('w'); sc.world = wd; wd.use_nodes = True; n, l = wd.node_tree.nodes, wd.node_tree.links; n.clear(); e, b, wo = n.new('ShaderNodeTexEnvironment'), n.new('ShaderNodeBackground'), n.new('ShaderNodeOutputWorld')
e.image = bpy.data.images.load(skyfile); b.inputs[1].default_value = 1; l.new(e.outputs[0], b.inputs[0]); l.new(b.outputs[0], wo.inputs[0])
cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; co.location = (0, .4, s['eye']); co.rotation_euler = (math.pi / 2, 0, 0); cam.angle = 2 * math.atan(.82); cam.shift_y = (s['horizon'] - .5) * H / W; cam.clip_start = .02; cam.clip_end = 300
sc.render.engine = 'CYCLES'; cy = sc.cycles; cy.device = 'CPU'; cy.samples = samples; cy.use_adaptive_sampling = True; cy.adaptive_threshold = .02; cy.use_denoising = True; cy.max_bounces = 5; cy.diffuse_bounces = 2; cy.glossy_bounces = 3; cy.caustics_reflective = cy.caustics_refractive = False; cy.sample_clamp_indirect = 4
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = width, round(width * H / W), 100; sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - High Contrast'; sc.view_settings.exposure = s.get('exposure', 0)
sc.render.image_settings.file_format = 'PNG'; sc.render.filepath = out; bpy.ops.render.render(write_still=True)
