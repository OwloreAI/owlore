//! Training: the forward pass over a whole sequence with what backward needs kept, the backward pass
//! written out by hand, LoRA, AdamW with warmup + cosine, gradient clipping and held-out evaluation.
use crate::{generate::Rng, mm::*, model::*, Res};
use rayon::prelude::*;

/// LoRA matrices per layer and target (TARGETS order): A is r x in, B is out x r; y += alpha/r * B A x.
#[derive(Clone)]
pub struct Lora { pub r: usize, pub alpha: f32, pub ab: Vec<Vec<Option<(Vec<f32>, Vec<f32>)>>> }

impl Lora {
    /// PEFT's initialisation: A uniform in +-1/sqrt(in) (kaiming_uniform with a = sqrt 5), B zero.
    pub fn new(m: &Model, r: usize, alpha: f32, targets: &[bool; 7], seed: u64) -> Lora {
        let mut rng = Rng::new(seed);
        let ab = (0..m.cfg.layers).map(|_| (0..7).map(|t| targets[t].then(|| {
            let (o, i) = m.lin_shape(t); let b = 1.0 / (i as f64).sqrt();
            ((0..r * i).map(|_| ((rng.uniform() * 2.0 - 1.0) * b) as f32).collect(), vec![0.0; o * r])
        })).collect()).collect();
        Lora { r, alpha, ab }
    }
    pub fn scale(&self) -> f32 { self.alpha / self.r as f32 }
    pub fn targets(&self) -> [bool; 7] { std::array::from_fn(|t| self.ab.iter().any(|l| l[t].is_some())) }
    pub fn zeros_like(&self) -> Lora { let mut z = self.clone(); for t in z.tensors_mut() { t.fill(0.0) } z }
    /// PEFT names and shapes, in the order of `tensors_mut`.
    pub fn tensors(&self, m: &Model) -> Vec<(String, Vec<usize>, &Vec<f32>)> {
        let mut v = vec![];
        for (i, l) in self.ab.iter().enumerate() { for (t, x) in l.iter().enumerate() { if let Some((a, b)) = x {
            let (o, inp) = m.lin_shape(t); let n = format!("base_model.model.{}", m.lin_name(i, t));
            v.push((format!("{n}.lora_A.weight"), vec![self.r, inp], a)); v.push((format!("{n}.lora_B.weight"), vec![o, self.r], b));
        } } }
        v
    }
    pub fn tensors_mut(&mut self) -> Vec<&mut Vec<f32>> { self.ab.iter_mut().flatten().flatten().flat_map(|(a, b)| [a, b]).collect() }
    /// W += alpha/r * B A, for generating or exporting with the adapter folded in.
    pub fn merge_into(&self, m: &mut Model) {
        let s = self.scale();
        for (i, l) in self.ab.iter().enumerate() { for (t, x) in l.iter().enumerate() { if let Some((a, b)) = x {
            let (o, inp) = m.lin_shape(t); let w = m.layers[i].lin_mut(t);
            let ba = { let mut c = vec![0.0; o * inp]; gemm(o, inp, self.r, mat(b, self.r), mat(a, inp), &mut c, inp, false, true); c };
            for (w, d) in w.iter_mut().zip(ba) { *w += s * d }
        } } }
    }
}

/// Gradients: a zeroed model for a full fine-tune, or zeroed LoRA matrices.
pub enum Grads { Full(Model), Lora(Lora) }
impl Grads {
    pub fn new(m: &Model, lora: Option<&Lora>) -> Grads { match lora { Some(l) => Grads::Lora(l.zeros_like()), None => Grads::Full(m.zeros_like()) } }
    pub fn list(&mut self) -> Vec<&mut Vec<f32>> { match self { Grads::Full(g) => g.tensors_mut(), Grads::Lora(g) => g.tensors_mut() } }
    pub fn zero(&mut self) { for t in self.list() { t.fill(0.0) } }
    pub fn norm(&mut self) -> f32 { self.list().iter().map(|t| t.iter().map(|x| (*x as f64).powi(2)).sum::<f64>()).sum::<f64>().sqrt() as f32 }
}

fn rms_rows(x: &[f32], w: &[f32], d: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let r: Vec<f32> = x.par_chunks(d).map(|v| 1.0 / (v.iter().map(|a| a * a).sum::<f32>() / d as f32 + eps).sqrt()).collect();
    let mut y = vec![0.0; x.len()];
    y.par_chunks_mut(d).zip(x.par_chunks(d)).zip(&r).for_each(|((y, x), r)| for j in 0..d { y[j] = x[j] * r * w[j] });
    (y, r)
}
/// dx += d rms(x)/dx . dy, and dw += sum over rows of dy * x * r when `dw` is given.
fn rms_rows_bwd(x: &[f32], r: &[f32], w: &[f32], dy: &[f32], d: usize, dx: &mut [f32], dw: Option<&mut Vec<f32>>) {
    dx.par_chunks_mut(d).zip(x.par_chunks(d)).zip(dy.par_chunks(d)).zip(r).for_each(|(((dx, x), dy), r)| {
        let m: f32 = (0..d).map(|j| dy[j] * w[j] * x[j] * r).sum::<f32>() / d as f32;
        for j in 0..d { dx[j] += r * (dy[j] * w[j] - x[j] * r * m) }
    });
    if let Some(dw) = dw { for ((x, dy), r) in x.chunks(d).zip(dy.chunks(d)).zip(r) { for j in 0..d { dw[j] += dy[j] * x[j] * r } } }
}
/// Rotate each head of each row by its position (rotate_half layout); `back` rotates the other way (the transpose).
fn rope_rows(x: &mut [f32], width: usize, hd: usize, inv: &[f32], back: bool) { x.par_chunks_mut(width).enumerate().for_each(|(pos, row)| rope_row(row, pos, hd, inv, back)) }
fn rope_row(row: &mut [f32], pos: usize, hd: usize, inv: &[f32], back: bool) {
    for h in row.chunks_exact_mut(hd) { for (i, f) in inv.iter().enumerate() {
        let (mut s, c) = (pos as f32 * f).sin_cos(); if back { s = -s }
        let (a, b) = (h[i], h[i + hd / 2]); h[i] = a * c - b * s; h[i + hd / 2] = b * c + a * s;
    } }
}
fn gelu_grad(x: f32) -> f32 { let k = 0.797_884_6; let th = (k * (x + 0.044715 * x * x * x)).tanh(); 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * k * (1.0 + 3.0 * 0.044715 * x * x) }
fn silu_grad(x: f32) -> f32 { let s = 1.0 / (1.0 + (-x).exp()); s * (1.0 + x * (1.0 - s)) }

type Ab<'a> = Option<&'a (Vec<f32>, Vec<f32>)>;
/// y = x W^T + b + s B A x; also returns x A^T (needed by backward).
fn lin_fwd(x: &[f32], t: usize, w: &[f32], (out, inp): (usize, usize), b: &Option<Vec<f32>>, ab: Ab, r: usize, s: f32) -> (Vec<f32>, Vec<f32>) {
    let mut y = xwt(x, t, w, out, inp);
    if let Some(b) = b { y.par_chunks_mut(out).for_each(|y| for (v, b) in y.iter_mut().zip(b) { *v += b }) }
    let xa = match ab { Some((a, bm)) => { let xa = xwt(x, t, a, r, inp); let d = xwt(&xa, t, bm, out, r); for (y, d) in y.iter_mut().zip(d) { *y += s * d } xa } None => vec![] };
    (y, xa)
}
/// Backward of `lin_fwd`: dx += dy W (+ LoRA), and the weight, bias and LoRA gradients that are asked for.
fn lin_bwd(dy: &[f32], x: &[f32], xa: &[f32], t: usize, w: &[f32], (out, inp): (usize, usize), ab: Ab, r: usize, s: f32, dx: &mut [f32], gw: Option<(&mut Vec<f32>, Option<&mut Vec<f32>>)>, gab: Option<&mut (Vec<f32>, Vec<f32>)>) {
    dyw(dy, t, w, out, inp, dx, true);
    if let Some((gw, gb)) = gw {
        dw(dy, x, t, out, inp, gw);
        if let Some(gb) = gb { for row in dy.chunks(out) { for (g, d) in gb.iter_mut().zip(row) { *g += d } } }
    }
    if let (Some((a, b)), Some((ga, gb))) = (ab, gab) {
        let dys: Vec<f32> = dy.iter().map(|v| v * s).collect();
        dw(&dys, xa, t, out, r, gb);
        let mut dxa = vec![0.0; t * r]; dyw(&dys, t, b, out, r, &mut dxa, false);
        dw(&dxa, x, t, r, inp, ga); dyw(&dxa, t, a, r, inp, dx, true);
    }
}

/// What one layer's backward needs from its forward.
struct Cache { h1: Vec<f32>, r1: Vec<f32>, xa: Vec<Vec<f32>>, q0: Vec<f32>, k0: Vec<f32>, rq: Vec<f32>, rk: Vec<f32>, qr: Vec<f32>, kr: Vec<f32>, v: Vec<f32>, p: Vec<f32>,
    att: Vec<f32>, o0: Vec<f32>, ro: Vec<f32>, x2: Vec<f32>, h2: Vec<f32>, r2: Vec<f32>, g: Vec<f32>, u: Vec<f32>, act: Vec<f32>, y0: Vec<f32>, ry: Vec<f32> }

fn layer_fwd(m: &Model, li: usize, x: &[f32], t: usize, lora: Option<&Lora>) -> (Vec<f32>, Cache) {
    let (c, l) = (&m.cfg, &m.layers[li]); let (d, hd, eps) = (c.dim, c.head_dim, c.eps); let (qd, kd) = (c.heads * hd, c.kv_heads * hd);
    let (r, s) = lora.map_or((0, 0.0), |l| (l.r, l.scale())); let ab = |k: usize| lora.and_then(|lo| lo.ab[li][k].as_ref());
    let (h1, r1) = rms_rows(x, &l.n1, d, eps);
    let (q0, xq) = lin_fwd(&h1, t, &l.q, m.lin_shape(0), &l.qb, ab(0), r, s);
    let (k0, xk) = lin_fwd(&h1, t, &l.k, m.lin_shape(1), &l.kb, ab(1), r, s);
    let (v, xv) = lin_fwd(&h1, t, &l.v, m.lin_shape(2), &l.vb, ab(2), r, s);
    let (mut qr, rq, mut kr, rk) = match (&l.qn, &l.kn) { (Some(qn), Some(kn)) => { let (a, b) = rms_rows(&q0, qn, hd, eps); let (e, f) = rms_rows(&k0, kn, hd, eps); (a, b, e, f) } _ => (q0.clone(), vec![], k0.clone(), vec![]) };
    let inv = if c.gemma && c.windowed[li] { &c.inv_freq_local } else { &c.inv_freq };
    rope_rows(&mut qr, qd, hd, inv, false); rope_rows(&mut kr, kd, hd, inv, false);
    let win = if c.windowed[li] && c.window > 0 { c.window } else { usize::MAX };
    let group = c.heads / c.kv_heads; let mut p = vec![0.0; c.heads * t * t]; let mut att = vec![0.0; t * qd];
    for h in 0..c.heads {
        let g = h / group; let ph = &mut p[h * t * t..(h + 1) * t * t];
        gemm(t, t, hd, M { d: &qr[h * hd..], rs: qd, cs: 1 }, M { d: &kr[g * hd..], rs: 1, cs: kd }, ph, t, false, true);
        ph.par_chunks_mut(t).enumerate().for_each(|(i, row)| {
            let lo = (i + 1).saturating_sub(win);
            let mx = row[lo..=i].iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b * c.scale)); let mut z = 0.0;
            for j in lo..=i { row[j] = (row[j] * c.scale - mx).exp(); z += row[j] }
            for (j, v) in row.iter_mut().enumerate() { if j < lo || j > i { *v = 0.0 } else { *v /= z } }
        });
        gemm(t, hd, t, mat(ph, t), M { d: &v[g * hd..], rs: kd, cs: 1 }, &mut att[h * hd..], qd, false, true);
    }
    let (o0, xo) = lin_fwd(&att, t, &l.o, m.lin_shape(3), &None, ab(3), r, s);
    let (o1, ro) = match &l.post_attn { Some(w) => rms_rows(&o0, w, d, eps), None => (o0.clone(), vec![]) };
    let x2: Vec<f32> = x.iter().zip(&o1).map(|(a, b)| a + b).collect();
    let (h2, r2) = rms_rows(&x2, &l.n2, d, eps);
    let (g, xg) = lin_fwd(&h2, t, &l.gate, m.lin_shape(4), &None, ab(4), r, s);
    let (u, xu) = lin_fwd(&h2, t, &l.up, m.lin_shape(5), &None, ab(5), r, s);
    let act: Vec<f32> = g.par_iter().zip(&u).map(|(&g, &u)| if c.gemma { gelu_tanh(g) } else { silu(g) } * u).collect();
    let (y0, xd) = lin_fwd(&act, t, &l.down, m.lin_shape(6), &None, ab(6), r, s);
    let (y1, ry) = match &l.post_ff { Some(w) => rms_rows(&y0, w, d, eps), None => (y0.clone(), vec![]) };
    let out = x2.iter().zip(&y1).map(|(a, b)| a + b).collect();
    (out, Cache { h1, r1, xa: vec![xq, xk, xv, xo, xg, xu, xd], q0, k0, rq, rk, qr, kr, v, p, att, o0, ro, x2, h2, r2, g, u, act, y0, ry })
}

/// Backward through one layer: returns d(loss)/d(layer input) given d(loss)/d(layer output).
fn layer_bwd(m: &Model, li: usize, x: &[f32], t: usize, ca: &Cache, dout: &[f32], lora: Option<&Lora>, g: &mut Grads) -> Vec<f32> {
    let (c, l) = (&m.cfg, &m.layers[li]); let (d, hd, f) = (c.dim, c.head_dim, c.ffn); let (qd, kd) = (c.heads * hd, c.kv_heads * hd);
    let (r, s) = lora.map_or((0, 0.0), |l| (l.r, l.scale())); let ab = |k: usize| lora.and_then(|lo| lo.ab[li][k].as_ref());
    let (mut gl, mut ga) = match g { Grads::Full(gm) => (Some(&mut gm.layers[li]), None), Grads::Lora(gl) => (None, Some(&mut gl.ab[li])) };
    macro_rules! gw { ($w:ident) => { gl.as_deref_mut().map(|x| (&mut x.$w, None)) }; ($w:ident, $b:ident) => { gl.as_deref_mut().map(|x| (&mut x.$w, x.$b.as_mut())) } }
    macro_rules! gab { ($k:expr) => { ga.as_deref_mut().and_then(|a| a[$k].as_mut()) } }
    macro_rules! gn { ($w:ident) => { gl.as_deref_mut().map(|x| &mut x.$w) }; (opt $w:ident) => { gl.as_deref_mut().and_then(|x| x.$w.as_mut()) } }
    // MLP
    let mut dy0 = vec![0.0; t * d];
    match &l.post_ff { Some(w) => rms_rows_bwd(&ca.y0, &ca.ry, w, dout, d, &mut dy0, gn!(opt post_ff)), None => dy0.copy_from_slice(dout) }
    let mut dact = vec![0.0; t * f];
    lin_bwd(&dy0, &ca.act, &ca.xa[6], t, &l.down, (d, f), ab(6), r, s, &mut dact, gw!(down), gab!(6));
    let (mut dg, mut du) = (vec![0.0; t * f], vec![0.0; t * f]);
    dg.par_iter_mut().zip(du.par_iter_mut()).enumerate().for_each(|(i, (dg, du))| {
        let (gv, uv) = (ca.g[i], ca.u[i]);
        let (a, ag) = if c.gemma { (gelu_tanh(gv), gelu_grad(gv)) } else { (silu(gv), silu_grad(gv)) };
        *du = dact[i] * a; *dg = dact[i] * uv * ag;
    });
    let mut dh2 = vec![0.0; t * d];
    lin_bwd(&dg, &ca.h2, &ca.xa[4], t, &l.gate, (f, d), ab(4), r, s, &mut dh2, gw!(gate), gab!(4));
    lin_bwd(&du, &ca.h2, &ca.xa[5], t, &l.up, (f, d), ab(5), r, s, &mut dh2, gw!(up), gab!(5));
    let mut dx2 = dout.to_vec();
    rms_rows_bwd(&ca.x2, &ca.r2, &l.n2, &dh2, d, &mut dx2, gn!(n2));
    // attention
    let mut do0 = vec![0.0; t * d];
    match &l.post_attn { Some(w) => rms_rows_bwd(&ca.o0, &ca.ro, w, &dx2, d, &mut do0, gn!(opt post_attn)), None => do0.copy_from_slice(&dx2) }
    let mut datt = vec![0.0; t * qd];
    lin_bwd(&do0, &ca.att, &ca.xa[3], t, &l.o, (d, qd), ab(3), r, s, &mut datt, gw!(o), gab!(3));
    let group = c.heads / c.kv_heads;
    let (mut dq, mut dk, mut dv, mut dp) = (vec![0.0; t * qd], vec![0.0; t * kd], vec![0.0; t * kd], vec![0.0; t * t]);
    for h in 0..c.heads {
        let gi = h / group; let ph = &ca.p[h * t * t..(h + 1) * t * t];
        gemm(t, t, hd, M { d: &datt[h * hd..], rs: qd, cs: 1 }, M { d: &ca.v[gi * hd..], rs: 1, cs: kd }, &mut dp, t, false, true);
        gemm(t, hd, t, M { d: ph, rs: 1, cs: t }, M { d: &datt[h * hd..], rs: qd, cs: 1 }, &mut dv[gi * hd..], kd, true, true);
        dp.par_chunks_mut(t).zip(ph.par_chunks(t)).for_each(|(dr, pr)| { let sm: f32 = dr.iter().zip(pr).map(|(a, b)| a * b).sum(); for (a, b) in dr.iter_mut().zip(pr) { *a = b * (*a - sm) * c.scale } });
        gemm(t, hd, t, mat(&dp, t), M { d: &ca.kr[gi * hd..], rs: kd, cs: 1 }, &mut dq[h * hd..], qd, false, true);
        gemm(t, hd, t, M { d: &dp, rs: 1, cs: t }, M { d: &ca.qr[h * hd..], rs: qd, cs: 1 }, &mut dk[gi * hd..], kd, true, true);
    }
    let inv = if c.gemma && c.windowed[li] { &c.inv_freq_local } else { &c.inv_freq };
    rope_rows(&mut dq, qd, hd, inv, true); rope_rows(&mut dk, kd, hd, inv, true);
    if let (Some(qn), Some(kn)) = (&l.qn, &l.kn) {
        let (mut a, mut b) = (vec![0.0; t * qd], vec![0.0; t * kd]);
        rms_rows_bwd(&ca.q0, &ca.rq, qn, &dq, hd, &mut a, gn!(opt qn)); rms_rows_bwd(&ca.k0, &ca.rk, kn, &dk, hd, &mut b, gn!(opt kn));
        dq = a; dk = b;
    }
    let mut dh1 = vec![0.0; t * d];
    lin_bwd(&dq, &ca.h1, &ca.xa[0], t, &l.q, (qd, d), ab(0), r, s, &mut dh1, gw!(q, qb), gab!(0));
    lin_bwd(&dk, &ca.h1, &ca.xa[1], t, &l.k, (kd, d), ab(1), r, s, &mut dh1, gw!(k, kb), gab!(1));
    lin_bwd(&dv, &ca.h1, &ca.xa[2], t, &l.v, (kd, d), ab(2), r, s, &mut dh1, gw!(v, vb), gab!(2));
    rms_rows_bwd(x, &ca.r1, &l.n1, &dh1, d, &mut dx2, gn!(n1));
    dx2
}

/// The `k` likeliest next tokens after every position of `ids`, with their shares (summing to 1 over the k).
pub fn likely(m: &Model, lora: Option<&Lora>, ids: &[u32], k: usize) -> Vec<Vec<(u32, f32)>> {
    let (c, t) = (&m.cfg, ids.len()); let d = c.dim; let mut x = embed(m, ids);
    for li in 0..c.layers { x = layer_fwd(m, li, &x, t, lora).0 }
    let (hn, _) = rms_rows(&x, &m.norm, d, c.eps); let head = m.head.as_ref().unwrap_or(&m.embed);
    hn.chunks(64 * d).flat_map(|h| xwt(h, h.len() / d, head, m.vocab, d).chunks(m.vocab).map(|r| likeliest(r, k)).collect::<Vec<_>>()).collect()
}

/// The `k` largest logits as (token, share), shares normalized over those k.
pub fn likeliest(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let k = k.clamp(1, logits.len()); let mut i: Vec<u32> = (0..logits.len() as u32).collect();
    let by = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
    if k < i.len() { i.select_nth_unstable_by(k - 1, by); i.truncate(k) } i.sort_unstable_by(by);
    let mx = logits[i[0] as usize]; let e: Vec<f32> = i.iter().map(|&t| (logits[t as usize] - mx).exp()).collect(); let z: f32 = e.iter().sum();
    i.into_iter().zip(e).map(|(t, x)| (t, x / z)).collect()
}

/// Read a whole prompt into an empty cache with matrix products (much faster than one token at a time);
/// returns the logits after its last token.
pub fn prefill(m: &Model, ids: &[u32], kv: &mut Kv) -> Vec<f32> {
    assert!(kv.len == 0, "prefill needs an empty cache");
    let (c, t) = (&m.cfg, ids.len()); let d = c.dim; let mut x = embed(m, ids);
    for li in 0..c.layers { let (y, ca) = layer_fwd(m, li, &x, t, None); kv.k[li] = ca.kr; kv.v[li] = ca.v; x = y }
    kv.len = t;
    let h = rms(&x[(t - 1) * d..], &m.norm, c.eps);
    xwt(&h, 1, m.head.as_ref().unwrap_or(&m.embed), m.vocab, d)
}

/// Bytes the kept activations of one sequence would take; above `budget` each layer is recomputed in backward instead.
pub fn activation_bytes(m: &Model, t: usize) -> usize {
    let c = &m.cfg; let (qd, kd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
    4 * c.layers * (t * (9 * c.dim + 3 * qd + 4 * kd + 4 * c.ffn) + c.heads * t * t)
}

/// Mean cross-entropy over the positions where `mask[i]` is set (token i predicted from those before it).
/// With `g`, also adds `weight` times the gradients into it. `recompute` trades time for memory.
pub fn loss(m: &Model, lora: Option<&Lora>, ids: &[u32], mask: &[bool], g: Option<&mut Grads>, weight: f32, recompute: bool) -> Res<f32> {
    if mask.len() != ids.len() { return Err("mask and ids differ in length".into()) }
    let y: Vec<i32> = (0..ids.len()).map(|i| if i + 1 < ids.len() && mask[i + 1] { ids[i + 1] as i32 } else { -1 }).collect();
    loss_y(m, lora, ids, &y, g, weight, recompute)
}

/// `loss` with the targets given apart: `y[i]` is the token to predict after `ids[i]`, or -1 for none
/// (lessons draw some targets from what the model said before, so they are not always the next input).
pub fn loss_y(m: &Model, lora: Option<&Lora>, ids: &[u32], y: &[i32], g: Option<&mut Grads>, weight: f32, recompute: bool) -> Res<f32> {
    let t = ids.len();
    if y.len() != t { return Err("targets and ids differ in length".into()) }
    if let Some(bad) = ids.iter().map(|&i| i as i64).chain(y.iter().map(|&v| v as i64)).find(|&i| i >= m.vocab as i64) { return Err(format!("token {bad} outside the vocabulary")) }
    let tg: Vec<(usize, u32)> = (0..t).filter(|&i| y[i] >= 0).map(|i| (i, y[i] as u32)).collect();
    if tg.is_empty() { return Ok(0.0) }
    Ok(loss_x(m, lora, embed(m, ids), &tg, g.map(|g| (g, Some(ids))), weight, recompute))
}

/// The tokens' vectors, as the first layer takes them.
pub(crate) fn embed(m: &Model, ids: &[u32]) -> Vec<f32> {
    let d = m.cfg.dim; let es = if m.cfg.gemma { (d as f32).sqrt() } else { 1.0 };
    ids.iter().flat_map(|&i| m.embed[i as usize * d..(i as usize + 1) * d].iter().map(|v| v * es)).collect()
}
/// `x` after the first `n` layers.
pub(crate) fn lower(m: &Model, mut x: Vec<f32>, n: usize) -> Vec<f32> { let t = x.len() / m.cfg.dim; for li in 0..n { x = layer_fwd(m, li, &x, t, None).0 } x }

/// The loss from the first layer's input on: `tg` are (position, next token). The gradients come with the ids the
/// input was made from, or None when the input is not the embedding's to learn.
pub(crate) fn loss_x(m: &Model, lora: Option<&Lora>, mut x: Vec<f32>, tg: &[(usize, u32)], g: Option<(&mut Grads, Option<&[u32]>)>, weight: f32, recompute: bool) -> f32 {
    let c = &m.cfg; let d = c.dim; let t = x.len() / d; let es = if c.gemma { (d as f32).sqrt() } else { 1.0 };
    let keep = g.is_some() && !recompute;
    let (mut xs, mut caches) = (vec![], vec![]);
    for li in 0..c.layers {
        let (y, ca) = layer_fwd(m, li, &x, t, lora);
        if g.is_some() { xs.push(std::mem::replace(&mut x, y)) } else { x = y }
        caches.push(keep.then_some(ca));
    }
    let (hn, rn) = rms_rows(&x, &m.norm, d, c.eps);
    let head = m.head.as_ref().unwrap_or(&m.embed); let v = m.vocab; let n = tg.len() as f32;
    let mut total = 0f64; let mut dhn = vec![0.0; if g.is_some() { t * d } else { 0 }];
    let mut ghead = vec![]; // the head's gradient, added to the embedding or the head after the loop
    for ch in tg.chunks(64) {
        let hc: Vec<f32> = ch.iter().flat_map(|&(i, _)| hn[i * d..(i + 1) * d].iter().cloned()).collect();
        let mut lg = xwt(&hc, ch.len(), head, v, d);
        total += lg.par_chunks_mut(v).zip(ch).map(|(row, &(_, y))| {
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let z: f64 = row.iter().map(|&a| ((a - mx) as f64).exp()).sum();
            let l = z.ln() + mx as f64 - row[y as usize] as f64;
            for a in row.iter_mut() { *a = (((*a - mx) as f64).exp() / z) as f32 * weight / n } row[y as usize] -= weight / n;
            l
        }).sum::<f64>();
        if g.is_none() { continue }
        let mut dhc = vec![0.0; ch.len() * d]; dyw(&lg, ch.len(), head, v, d, &mut dhc, false);
        for (k, &(i, _)) in ch.iter().enumerate() { for j in 0..d { dhn[i * d + j] += dhc[k * d + j] } }
        if matches!(g, Some((Grads::Full(_), _))) { if ghead.is_empty() { ghead = vec![0.0; v * d] } dw(&lg, &hc, ch.len(), v, d, &mut ghead) }
    }
    if let Some((g, ids)) = g {
        let mut dx = vec![0.0; t * d];
        rms_rows_bwd(&x, &rn, &m.norm, &dhn, d, &mut dx, match &mut *g { Grads::Full(gm) => Some(&mut gm.norm), _ => None });
        for li in (0..c.layers).rev() {
            let ca = match caches[li].take() { Some(ca) => ca, None => layer_fwd(m, li, &xs[li], t, lora).1 };
            dx = layer_bwd(m, li, &xs[li], t, &ca, &dx, lora, g);
        }
        if let Grads::Full(gm) = g {
            let gh = gm.head.as_mut().unwrap_or(&mut gm.embed); for (a, b) in gh.iter_mut().zip(&ghead) { *a += b }
            for (k, &i) in ids.into_iter().flatten().enumerate() { for j in 0..d { gm.embed[i as usize * d + j] += dx[k * d + j] * es } }
        }
    }
    (total / n as f64) as f32
}

/// Can `tail` teach this model? Only one plain Llama layer.
pub(crate) fn has_tail(m: &Model) -> bool { let c = &m.cfg; c.layers == 1 && !c.gemma && !(c.windowed[0] && c.window > 0) && { let l = &m.layers[0]; l.qn.is_none() && l.kn.is_none() && l.post_attn.is_none() && l.post_ff.is_none() && l.qb.is_none() && l.kb.is_none() && l.vb.is_none() } }
/// `loss_x` summed over many texts when one layer learns the token after each text: nobody reads what this layer says
/// about the tokens before the end, so they are only looked at, never worked out. `h`: the texts on their way into the
/// layer, one after the other; `len`: their lengths; `y`: the token after each. The embedding's gradient is left out.
pub(crate) fn tail(m: &Model, h: &[f32], len: &[usize], y: &[u32], gm: &mut Model, weight: f32) -> f32 {
    let (c, l, g) = (&m.cfg, &m.layers[0], &mut gm.layers[0]); let (d, hd, f, nh, eps) = (c.dim, c.head_dim, c.ffn, c.heads, c.eps); let (qd, kd, grp) = (nh * hd, c.kv_heads * hd, nh / c.kv_heads);
    let (b, n) = (len.len(), h.len() / d); let at: Vec<usize> = len.iter().scan(0, |a, l| { let s = *a; *a += l; Some(s) }).collect(); let end: Vec<usize> = at.iter().zip(len).map(|(a, l)| a + l - 1).collect();
    let ends = |x: &[f32]| -> Vec<f32> { end.iter().flat_map(|e| x[e * d..(e + 1) * d].iter().copied()).collect() }; let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    let (h1, r1) = rms_rows(h, &l.n1, d, eps); let last = ends(&h1);
    let (mut q, mut k, v) = (xwt(&last, b, &l.q, qd, d), xwt(&h1, n, &l.k, kd, d), xwt(&h1, n, &l.v, kd, d));
    for t in 0..b { rope_row(&mut q[t * qd..(t + 1) * qd], len[t] - 1, hd, &c.inv_freq, false); rope_rows(&mut k[at[t] * kd..(end[t] + 1) * kd], kd, hd, &c.inv_freq, false) }
    let (mut p, mut o) = (vec![0.0; n * nh], vec![0.0; b * qd]); // how much each last token looks at each token of its text
    let kv = |j: usize, i: usize| { let s = j * kd + i / grp * hd; s..s + hd };
    for t in 0..b { for i in 0..nh {
        let (p, w) = (&mut p[at[t] * nh + i * len[t]..][..len[t]], t * qd + i * hd..t * qd + (i + 1) * hd);
        for (j, p) in p.iter_mut().enumerate() { *p = dot(&q[w.clone()], &k[kv(at[t] + j, i)]) * c.scale } let mx = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max); for p in p.iter_mut() { *p = (*p - mx).exp() } let z: f32 = p.iter().sum();
        for (j, p) in p.iter_mut().enumerate() { *p /= z; for (o, v) in o[w.clone()].iter_mut().zip(&v[kv(at[t] + j, i)]) { *o += *p * v } }
    } }
    let mut x = ends(h); for (x, a) in x.iter_mut().zip(xwt(&o, b, &l.o, d, qd)) { *x += a }
    let (h2, r2) = rms_rows(&x, &l.n2, d, eps); let (ga, up) = (xwt(&h2, b, &l.gate, f, d), xwt(&h2, b, &l.up, f, d));
    let act: Vec<f32> = ga.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect(); let mut out = x.clone(); for (x, a) in out.iter_mut().zip(xwt(&act, b, &l.down, d, f)) { *x += a }
    let (hn, rn) = rms_rows(&out, &m.norm, d, eps); let head = m.head.as_ref().unwrap_or(&m.embed); let mut lg = xwt(&hn, b, head, m.vocab, d); let mut sum = 0.0;
    for (r, &y) in lg.chunks_mut(m.vocab).zip(y) { let mx = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let z: f32 = r.iter().map(|a| (a - mx).exp()).sum(); sum += z.ln() + mx - r[y as usize]; for a in r.iter_mut() { *a = (*a - mx).exp() / z * weight } r[y as usize] -= weight }
    // backward
    let mut dhn = vec![0.0; b * d]; dyw(&lg, b, head, m.vocab, d, &mut dhn, false); let mut dx = vec![0.0; b * d]; rms_rows_bwd(&out, &rn, &m.norm, &dhn, d, &mut dx, Some(&mut gm.norm));
    let mut da = vec![0.0; b * f]; dw(&dx, &act, b, d, f, &mut g.down); dyw(&dx, b, &l.down, d, f, &mut da, false);
    let dg: Vec<f32> = (0..b * f).map(|i| da[i] * up[i] * silu_grad(ga[i])).collect(); let du: Vec<f32> = (0..b * f).map(|i| da[i] * silu(ga[i])).collect();
    let mut dh2 = vec![0.0; b * d]; dw(&dg, &h2, b, f, d, &mut g.gate); dyw(&dg, b, &l.gate, f, d, &mut dh2, true); dw(&du, &h2, b, f, d, &mut g.up); dyw(&du, b, &l.up, f, d, &mut dh2, true);
    rms_rows_bwd(&x, &r2, &l.n2, &dh2, d, &mut dx, Some(&mut g.n2));
    let mut dout = vec![0.0; b * qd]; dw(&dx, &o, b, d, qd, &mut g.o); dyw(&dx, b, &l.o, d, qd, &mut dout, false); let (mut dq, mut dk, mut dv) = (vec![0.0; b * qd], vec![0.0; n * kd], vec![0.0; n * kd]);
    for t in 0..b { for i in 0..nh {
        let (p, w) = (&p[at[t] * nh + i * len[t]..][..len[t]], t * qd + i * hd..t * qd + (i + 1) * hd); let (e, qq) = (&dout[w.clone()], &q[w.clone()]); let mean = dot(e, &o[w.clone()]);
        for (j, p) in p.iter().enumerate() { let r = kv(at[t] + j, i); let s = p * (dot(e, &v[r.clone()]) - mean) * c.scale; for x in 0..hd { dq[w.start + x] += s * k[r.start + x]; dk[r.start + x] += s * qq[x]; dv[r.start + x] += p * e[x] } }
    } }
    for t in 0..b { rope_row(&mut dq[t * qd..(t + 1) * qd], len[t] - 1, hd, &c.inv_freq, true); rope_rows(&mut dk[at[t] * kd..(end[t] + 1) * kd], kd, hd, &c.inv_freq, true) }
    let (mut dl, mut dh1) = (vec![0.0; b * d], vec![0.0; n * d]); dw(&dq, &last, b, qd, d, &mut g.q); dyw(&dq, b, &l.q, qd, d, &mut dl, false);
    dw(&dk, &h1, n, kd, d, &mut g.k); dyw(&dk, n, &l.k, kd, d, &mut dh1, true); dw(&dv, &h1, n, kd, d, &mut g.v); dyw(&dv, n, &l.v, kd, d, &mut dh1, true);
    for (e, r) in end.iter().zip(dl.chunks(d)) { for (a, b) in dh1[e * d..(e + 1) * d].iter_mut().zip(r) { *a += b } }
    rms_rows_bwd(h, &r1, &l.n1, &dh1, d, &mut vec![0.0; n * d], Some(&mut g.n1)); sum
}

/// AdamW exactly as torch.optim.AdamW (decoupled weight decay, bias-corrected moments).
pub struct AdamW { pub b1: f32, pub b2: f32, pub eps: f32, pub wd: f32, t: i32, st: Vec<(Vec<f32>, Vec<f32>)> }
impl AdamW {
    pub fn new(wd: f32) -> AdamW { AdamW { b1: 0.9, b2: 0.999, eps: 1e-8, wd, t: 0, st: vec![] } }
    /// One update with learning rate `lr`; each gradient is multiplied by `gscale` first (clipping).
    pub fn step(&mut self, params: Vec<&mut Vec<f32>>, grads: Vec<&mut Vec<f32>>, lr: f32, gscale: f32) {
        self.t += 1; if self.st.is_empty() { self.st = grads.iter().map(|g| (vec![0.0; g.len()], vec![0.0; g.len()])).collect() }
        let (b1, b2, eps, wd) = (self.b1, self.b2, self.eps, self.wd);
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        for ((p, g), (m, v)) in params.into_iter().zip(grads).zip(&mut self.st) {
            p.par_iter_mut().zip(g.par_iter()).zip(m.par_iter_mut().zip(v.par_iter_mut())).for_each(|((p, &g), (m, v))| {
                let g = g * gscale; *p -= lr * wd * *p;
                *m = b1 * *m + (1.0 - b1) * g; *v = b2 * *v + (1.0 - b2) * g * g;
                *p -= lr * (*m / c1) / ((*v / c2).sqrt() + eps);
            });
        }
    }
}

pub struct Opts { pub steps: usize, pub lr: f32, pub batch: usize, pub warmup: usize, pub clip: f32, pub wd: f32, pub eval_every: usize, pub seed: u64, pub budget: usize }
pub struct Progress { pub step: usize, pub loss: f32, pub lr: f32, pub eval: Option<f32>, pub best: bool, pub secs: f64 }

pub fn lr_at(o: &Opts, s: usize) -> f32 {
    if s < o.warmup { return o.lr * (s + 1) as f32 / o.warmup as f32 }
    let p = (s - o.warmup) as f32 / (o.steps - o.warmup).max(1) as f32; o.lr * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
}

pub type Ex = (Vec<u32>, Vec<bool>);
pub fn eval_loss(m: &Model, lora: Option<&Lora>, data: &[Ex]) -> Res<f32> {
    let mut s = 0.0; for (ids, mask) in data { s += loss(m, lora, ids, mask, None, 1.0, false)? } Ok(s / data.len().max(1) as f32)
}

impl Opts {
    /// Is the held-out text read after step `n`? Also every 10 steps before the first regular look: a short text is at its best within a few steps.
    pub fn looks(&self, n: usize) -> bool { let e = self.eval_every.max(1); n % e == 0 || n == self.steps || (n < e && n % 10 == 0) }
}

/// Train on `data` for `o.steps` steps of `o.batch` examples. `on` sees every step; when it reports a
/// new best held-out loss, `on` should save the weights (return false to stop early).
pub fn train(m: &mut Model, mut lora: Option<&mut Lora>, data: &[Ex], held: &[Ex], o: &Opts, mut on: impl FnMut(&Progress, &Model, Option<&Lora>) -> bool) -> Res<()> {
    if data.is_empty() { return Err("no training examples".into()) }
    let mut g = Grads::new(m, lora.as_deref()); let mut opt = AdamW::new(o.wd); let mut rng = Rng::new(o.seed);
    let mut order: Vec<usize> = vec![]; let mut best = f32::INFINITY; let t0 = std::time::Instant::now();
    for step in 0..o.steps {
        let mut sum = 0.0;
        for _ in 0..o.batch {
            if order.is_empty() { order = (0..data.len()).collect(); for i in (1..order.len()).rev() { order.swap(i, (rng.uniform() * (i + 1) as f64) as usize % (i + 1)) } }
            let (ids, mask) = &data[order.pop().unwrap()];
            let rc = activation_bytes(m, ids.len()) > o.budget;
            sum += loss(m, lora.as_deref(), ids, mask, Some(&mut g), 1.0 / o.batch as f32, rc)?;
        }
        let gn = g.norm(); let gs = if o.clip > 0.0 && gn > o.clip { o.clip / gn } else { 1.0 };
        let lr = lr_at(o, step);
        match lora.as_deref_mut() { Some(l) => opt.step(l.tensors_mut(), g.list(), lr, gs), None => opt.step(m.tensors_mut(), g.list(), lr, gs) }
        g.zero();
        let last = step + 1 == o.steps;
        let eval = if !held.is_empty() && o.looks(step + 1) { Some(eval_loss(m, lora.as_deref(), held)?) } else { None };
        let better = match eval { Some(e) => e < best, None => held.is_empty() && last };
        if let Some(e) = eval { if e < best { best = e } }
        let p = Progress { step: step + 1, loss: sum / o.batch as f32, lr, eval, best: better, secs: t0.elapsed().as_secs_f64() };
        if !on(&p, m, lora.as_deref()) { break }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Cfg;
    fn tiny(extra: &str) -> Model {
        let cfg = Cfg::from_json(&format!(r#"{{"hidden_size":16,"intermediate_size":24,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":11{extra}}}"#)).unwrap();
        crate::model::random(cfg, 3)
    }
    /// Finite differences on a few weights agree with the hand-written backward pass, LoRA and full, with and without recompute.
    #[test]
    fn gradients_match_finite_differences() {
        for extra in ["", r#","model_type":"gemma3_text","head_dim":8,"sliding_window":3,"query_pre_attn_scalar":8"#, r#","model_type":"qwen3""#, r#","model_type":"qwen2""#] {
            let m = tiny(extra); let ids: Vec<u32> = (0..9).map(|i| (i * 7 % 11) as u32).collect(); let mask = vec![true; 9];
            let mut lo = Lora::new(&m, 2, 4.0, &[true; 7], 5); for b in lo.tensors_mut() { for (i, x) in b.iter_mut().enumerate() { if *x == 0.0 { *x = ((i % 5) as f32 - 2.0) * 0.05 } } }
            for rc in [false, true] {
                let mut g = Grads::new(&m, None); loss(&m, None, &ids, &mask, Some(&mut g), 1.0, rc).unwrap();
                let Grads::Full(gm) = &g else { unreachable!() };
                let names: Vec<String> = m.tensors().into_iter().map(|t| t.0).collect();
                for (k, gt) in gm.tensors().iter().enumerate() {
                    let j = gt.2.len() / 3; let mut mp = m.clone(); let h = 1e-2;
                    mp.tensors_mut()[k][j] += h; let a = loss(&mp, None, &ids, &mask, None, 1.0, false).unwrap();
                    mp.tensors_mut()[k][j] -= 2.0 * h; let b = loss(&mp, None, &ids, &mask, None, 1.0, false).unwrap();
                    let fd = (a - b) / (2.0 * h); assert!((fd - gt.2[j]).abs() < 2e-3 + 2e-2 * fd.abs(), "{extra} {}: fd {fd} vs {}", names[k], gt.2[j]);
                }
                let mut g = Grads::new(&m, Some(&lo)); loss(&m, Some(&lo), &ids, &mask, Some(&mut g), 1.0, rc).unwrap();
                let Grads::Lora(gl) = &g else { unreachable!() };
                for (k, gt) in gl.tensors(&m).iter().enumerate().step_by(3) {
                    let j = gt.2.len() / 2; let mut lp = lo.clone(); let h = 1e-2;
                    lp.tensors_mut()[k][j] += h; let a = loss(&m, Some(&lp), &ids, &mask, None, 1.0, false).unwrap();
                    lp.tensors_mut()[k][j] -= 2.0 * h; let b = loss(&m, Some(&lp), &ids, &mask, None, 1.0, false).unwrap();
                    let fd = (a - b) / (2.0 * h); assert!((fd - gt.2[j]).abs() < 2e-3 + 2e-2 * fd.abs(), "{extra} lora {}: fd {fd} vs {}", gt.0, gt.2[j]);
                }
            }
        }
    }
    #[test]
    fn prefill_matches_one_token_at_a_time() {
        for extra in ["", r#","model_type":"gemma3_text","head_dim":8,"sliding_window":3,"query_pre_attn_scalar":8"#, r#","model_type":"qwen2""#] {
            let m = tiny(extra); let ids: Vec<u32> = (0..9).map(|i| (i * 5 % 11) as u32).collect();
            let (mut a, mut b) = (Kv::new(&m), Kv::new(&m));
            let la = prefill(&m, &ids, &mut a); let mut lb = vec![]; for &t in &ids { lb = m.step(t, &mut b) }
            for (x, y) in la.iter().zip(&lb) { assert!((x - y).abs() < 1e-4, "{extra}: {x} vs {y}") }
            assert_eq!(m.step(3, &mut a).iter().zip(m.step(3, &mut b)).filter(|(x, y)| (*x - y).abs() > 1e-4).count(), 0);
        }
    }
    #[test]
    fn training_lowers_the_loss_and_merge_matches() {
        let mut m = tiny(""); let ex: Vec<Ex> = vec![((0..8).map(|i| (i % 4) as u32).collect(), vec![true; 8])];
        let before = eval_loss(&m, None, &ex).unwrap();
        let mut lo = Lora::new(&m, 4, 8.0, &[true; 7], 1);
        let o = Opts { steps: 40, lr: 1e-2, batch: 1, warmup: 4, clip: 1.0, wd: 0.0, eval_every: 10, seed: 1, budget: usize::MAX };
        train(&mut m, Some(&mut lo), &ex, &[], &o, |_, _, _| true).unwrap();
        let after = eval_loss(&m, Some(&lo), &ex).unwrap(); assert!(after < before * 0.5, "{before} -> {after}");
        let mut merged = m.clone(); lo.merge_into(&mut merged);
        assert!((eval_loss(&merged, None, &ex).unwrap() - after).abs() < 1e-4);
    }
}
