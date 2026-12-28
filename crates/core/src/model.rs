//! The transformer, one token at a time with a KV cache, all in f32 on the CPU.
use crate::{config::Cfg, st::StFile, Res};
use rayon::prelude::*;

#[derive(Clone)]
pub struct Layer {
    pub(crate) n1: Vec<f32>, pub(crate) q: Vec<f32>, pub(crate) k: Vec<f32>, pub(crate) v: Vec<f32>, pub(crate) o: Vec<f32>,
    pub(crate) qb: Option<Vec<f32>>, pub(crate) kb: Option<Vec<f32>>, pub(crate) vb: Option<Vec<f32>>,
    pub(crate) qn: Option<Vec<f32>>, pub(crate) kn: Option<Vec<f32>>,
    /// Gemma's extra norms on the attention output and the MLP output
    pub(crate) post_attn: Option<Vec<f32>>, pub(crate) post_ff: Option<Vec<f32>>,
    pub(crate) n2: Vec<f32>, pub(crate) gate: Vec<f32>, pub(crate) up: Vec<f32>, pub(crate) down: Vec<f32>,
}

/// The seven matrices LoRA can adapt, in this order everywhere (PEFT's target_modules names).
pub const TARGETS: [&str; 7] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

impl Layer {
    pub(crate) fn lin(&self, t: usize) -> &Vec<f32> { [&self.q, &self.k, &self.v, &self.o, &self.gate, &self.up, &self.down][t] }
    pub(crate) fn lin_mut(&mut self, t: usize) -> &mut Vec<f32> { match t { 0 => &mut self.q, 1 => &mut self.k, 2 => &mut self.v, 3 => &mut self.o, 4 => &mut self.gate, 5 => &mut self.up, _ => &mut self.down } }
}

#[derive(Clone)]
pub struct Model {
    pub cfg: Cfg, pub(crate) embed: Vec<f32>, pub(crate) head: Option<Vec<f32>>, pub(crate) norm: Vec<f32>, pub(crate) layers: Vec<Layer>, pub vocab: usize,
    /// what the checkpoint's weight names start with ("model." for text-only ones)
    pub pre: String,
}

impl Model {
    /// (rows, columns) of target matrix `t`.
    pub fn lin_shape(&self, t: usize) -> (usize, usize) {
        let c = &self.cfg; let (d, q, kv) = (c.dim, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        [(q, d), (kv, d), (kv, d), (d, q), (c.ffn, d), (c.ffn, d), (d, c.ffn)][t]
    }
    /// Every tensor with its Hugging Face name and shape, in one fixed order (`tensors_mut` follows it).
    /// Gemma's norm weights are held as 1 + w; `export` takes the 1 back off.
    pub fn tensors(&self) -> Vec<(String, Vec<usize>, &Vec<f32>)> {
        let (p, d, hd) = (&self.pre, self.cfg.dim, self.cfg.head_dim);
        let mut v = vec![(format!("{p}embed_tokens.weight"), vec![self.vocab, d], &self.embed)];
        if let Some(h) = &self.head { v.push(("lm_head.weight".into(), vec![self.vocab, d], h)) }
        v.push((format!("{p}norm.weight"), vec![d], &self.norm));
        for (i, l) in self.layers.iter().enumerate() {
            let n = |s: &str| format!("{p}layers.{i}.{s}.weight");
            v.push((n("input_layernorm"), vec![d], &l.n1));
            for t in 0..7 { let (r, c) = self.lin_shape(t); v.push((format!("{}.weight", self.lin_name(i, t)), vec![r, c], l.lin(t))) }
            for (t, b) in [&l.qb, &l.kb, &l.vb].into_iter().enumerate() { if let Some(b) = b { v.push((format!("{}.bias", self.lin_name(i, t)), vec![b.len()], b)) } }
            if let (Some(q), Some(k)) = (&l.qn, &l.kn) { v.push((n("self_attn.q_norm"), vec![hd], q)); v.push((n("self_attn.k_norm"), vec![hd], k)) }
            if let Some(w) = &l.post_attn { v.push((n("post_attention_layernorm"), vec![d], w)) }
            v.push((n(if self.cfg.gemma { "pre_feedforward_layernorm" } else { "post_attention_layernorm" }), vec![d], &l.n2));
            if let Some(w) = &l.post_ff { v.push((n("post_feedforward_layernorm"), vec![d], w)) }
        }
        v
    }
    pub fn tensors_mut(&mut self) -> Vec<&mut Vec<f32>> {
        let mut v = vec![&mut self.embed]; if let Some(h) = &mut self.head { v.push(h) } v.push(&mut self.norm);
        for l in &mut self.layers {
            v.push(&mut l.n1); v.extend([&mut l.q, &mut l.k, &mut l.v, &mut l.o, &mut l.gate, &mut l.up, &mut l.down]);
            for b in [&mut l.qb, &mut l.kb, &mut l.vb] { if let Some(b) = b { v.push(b) } }
            if let (Some(q), Some(k)) = (&mut l.qn, &mut l.kn) { v.push(q); v.push(k) }
            if let Some(w) = &mut l.post_attn { v.push(w) }
            v.push(&mut l.n2);
            if let Some(w) = &mut l.post_ff { v.push(w) }
        }
        v
    }
    /// Same shapes, all zeros: the gradients of a full fine-tune.
    pub fn zeros_like(&self) -> Model { let mut z = self.clone(); for t in z.tensors_mut() { t.fill(0.0) } z }
    /// The Hugging Face name of target matrix `t` in layer `i`, without ".weight".
    pub fn lin_name(&self, i: usize, t: usize) -> String { format!("{}layers.{i}.{}.{}", self.pre, if t < 4 { "self_attn" } else { "mlp" }, TARGETS[t]) }
}

/// Keys and values of every position read so far, per layer.
pub struct Kv { pub(crate) k: Vec<Vec<f32>>, pub(crate) v: Vec<Vec<f32>>, pub len: usize }
impl Kv {
    pub fn new(m: &Model) -> Kv { Kv { k: vec![vec![]; m.cfg.layers], v: vec![vec![]; m.cfg.layers], len: 0 } }
    /// Forget everything after the first `n` positions.
    pub fn truncate(&mut self, m: &Model, n: usize) {
        let w = m.cfg.kv_heads * m.cfg.head_dim; for (k, v) in self.k.iter_mut().zip(&mut self.v) { k.truncate(n * w); v.truncate(n * w) } self.len = self.len.min(n)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) { for i in 0..8 { s[i] += x[i] * y[i] } }
    s.iter().sum::<f32>() + tail
}
/// y = W x for a row-major `out x x.len()` matrix.
fn matvec(w: &[f32], x: &[f32], out: usize) -> Vec<f32> {
    let n = x.len(); let mut y = vec![0f32; out];
    y.par_chunks_mut(256).enumerate().for_each(|(c, ys)| for (i, v) in ys.iter_mut().enumerate() { let r = c * 256 + i; *v = dot(&w[r * n..(r + 1) * n], x) });
    y
}
fn add_bias(y: &mut [f32], b: &Option<Vec<f32>>) { if let Some(b) = b { for (v, b) in y.iter_mut().zip(b) { *v += b } } }
pub(crate) fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * r * w).collect()
}
/// Rotate each head's halves (the "rotate_half" layout Hugging Face uses).
fn rope(x: &mut [f32], hd: usize, pos: usize, inv: &[f32]) {
    for h in x.chunks_exact_mut(hd) {
        for (i, f) in inv.iter().enumerate() {
            let (s, c) = (pos as f32 * f).sin_cos(); let (a, b) = (h[i], h[i + hd / 2]);
            h[i] = a * c - b * s; h[i + hd / 2] = b * c + a * s;
        }
    }
}
pub(crate) fn gelu_tanh(x: f32) -> f32 { 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh()) }
pub(crate) fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

impl Model {
    pub fn load(cfg: Cfg, files: &[StFile]) -> Res<Model> {
        let find = |n: &str| files.iter().find(|f| f.has(n));
        // text-only checkpoints name weights model.*; Gemma's image-reading ones language_model.model.* or model.language_model.*
        let pre = ["model.", "language_model.model.", "model.language_model."].into_iter().find(|p| find(&format!("{p}embed_tokens.weight")).is_some()).ok_or("no embed_tokens.weight in the weight files")?;
        let get = |n: &str, want: usize| -> Res<Vec<f32>> {
            let (v, _) = find(n).ok_or(format!("missing tensor {n}"))?.get(n)?;
            if v.len() != want { return Err(format!("{n}: {} values, expected {want}", v.len())) } Ok(v)
        };
        let opt = |n: &str, want: usize| -> Res<Option<Vec<f32>>> { if find(n).is_some() { get(n, want).map(Some) } else { Ok(None) } };
        // Gemma stores norm weights as w and applies (1 + w)
        let norm = |n: &str, want: usize| -> Res<Vec<f32>> { let mut w = get(n, want)?; if cfg.gemma { for x in &mut w { *x += 1.0 } } Ok(w) };
        let (d, hd, f) = (cfg.dim, cfg.head_dim, cfg.ffn); let (qd, kd) = (cfg.heads * hd, cfg.kv_heads * hd);
        let en = format!("{pre}embed_tokens.weight"); let vocab = find(&en).unwrap().get(&en)?.1[0];
        let mut layers = vec![];
        for i in 0..cfg.layers {
            let p = format!("{pre}layers.{i}.");
            let (a, m) = (format!("{p}self_attn."), format!("{p}mlp."));
            let qk = |n: &str| -> Res<Option<Vec<f32>>> { if cfg.qk_norm { norm(&format!("{a}{n}.weight"), hd).map(Some) } else { Ok(None) } };
            layers.push(Layer {
                n1: norm(&format!("{p}input_layernorm.weight"), d)?,
                q: get(&format!("{a}q_proj.weight"), qd * d)?, k: get(&format!("{a}k_proj.weight"), kd * d)?,
                v: get(&format!("{a}v_proj.weight"), kd * d)?, o: get(&format!("{a}o_proj.weight"), d * qd)?,
                qb: opt(&format!("{a}q_proj.bias"), qd)?, kb: opt(&format!("{a}k_proj.bias"), kd)?, vb: opt(&format!("{a}v_proj.bias"), kd)?,
                qn: qk("q_norm")?, kn: qk("k_norm")?,
                post_attn: if cfg.gemma { Some(norm(&format!("{p}post_attention_layernorm.weight"), d)?) } else { None },
                n2: norm(&format!("{p}{}.weight", if cfg.gemma { "pre_feedforward_layernorm" } else { "post_attention_layernorm" }), d)?,
                post_ff: if cfg.gemma { Some(norm(&format!("{p}post_feedforward_layernorm.weight"), d)?) } else { None },
                gate: get(&format!("{m}gate_proj.weight"), f * d)?, up: get(&format!("{m}up_proj.weight"), f * d)?, down: get(&format!("{m}down_proj.weight"), d * f)?,
            });
        }
        let head = ["lm_head.weight", "language_model.lm_head.weight"].into_iter().find(|n| find(n).is_some()).map(|n| get(n, vocab * d)).transpose()?;
        Ok(Model { embed: get(&en, vocab * d)?, head, norm: norm(&format!("{pre}norm.weight"), d)?, layers, vocab, cfg, pre: pre.to_string() })
    }

    /// Read one token at position `kv.len` and return the logits for the next one.
    pub fn step(&self, tok: u32, kv: &mut Kv) -> Vec<f32> {
        let c = &self.cfg; let (d, hd, eps) = (c.dim, c.head_dim, c.eps); let pos = kv.len; let group = c.heads / c.kv_heads;
        let t = tok as usize; assert!(t < self.vocab, "token {t} outside the vocabulary");
        let mut x = self.embed[t * d..(t + 1) * d].to_vec();
        if c.gemma { let s = (d as f32).sqrt(); for v in &mut x { *v *= s } }
        for (li, l) in self.layers.iter().enumerate() {
            let h = rms(&x, &l.n1, eps);
            let (mut q, mut k, mut v) = (matvec(&l.q, &h, c.heads * hd), matvec(&l.k, &h, c.kv_heads * hd), matvec(&l.v, &h, c.kv_heads * hd));
            add_bias(&mut q, &l.qb); add_bias(&mut k, &l.kb); add_bias(&mut v, &l.vb);
            if let (Some(qn), Some(kn)) = (&l.qn, &l.kn) {
                q = q.chunks(hd).flat_map(|h| rms(h, qn, eps)).collect(); k = k.chunks(hd).flat_map(|h| rms(h, kn, eps)).collect();
            }
            let inv = if c.gemma && c.windowed[li] { &c.inv_freq_local } else { &c.inv_freq };
            rope(&mut q, hd, pos, inv); rope(&mut k, hd, pos, inv);
            kv.k[li].extend_from_slice(&k); kv.v[li].extend_from_slice(&v);
            let start = if c.windowed[li] && c.window > 0 { (pos + 1).saturating_sub(c.window) } else { 0 };
            let (ks, vs, kw) = (&kv.k[li], &kv.v[li], c.kv_heads * hd);
            let att: Vec<f32> = (0..c.heads).into_par_iter().flat_map_iter(|h| {
                let qh = &q[h * hd..(h + 1) * hd]; let g = h / group;
                let mut s: Vec<f32> = (start..=pos).map(|j| dot(qh, &ks[j * kw + g * hd..j * kw + (g + 1) * hd]) * c.scale).collect();
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let mut z = 0.0; for v in &mut s { *v = (*v - mx).exp(); z += *v }
                let mut out = vec![0f32; hd];
                for (j, p) in (start..=pos).zip(&s) { let vr = &vs[j * kw + g * hd..j * kw + (g + 1) * hd]; for (o, v) in out.iter_mut().zip(vr) { *o += p / z * v } }
                out
            }).collect();
            let mut o = matvec(&l.o, &att, d); if let Some(w) = &l.post_attn { o = rms(&o, w, eps) }
            for (a, b) in x.iter_mut().zip(&o) { *a += b }
            let h = rms(&x, &l.n2, eps);
            let (g, u) = (matvec(&l.gate, &h, c.ffn), matvec(&l.up, &h, c.ffn));
            let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| if c.gemma { gelu_tanh(g) } else { silu(g) } * u).collect();
            let mut y = matvec(&l.down, &act, d); if let Some(w) = &l.post_ff { y = rms(&y, w, eps) }
            for (a, b) in x.iter_mut().zip(&y) { *a += b }
        }
        kv.len += 1;
        matvec(self.head.as_ref().unwrap_or(&self.embed), &rms(&x, &self.norm, eps), self.vocab)
    }
}

/// Small random weights of the given shape, for tests.
impl Model {
    /// Fresh weights to train from scratch, as Transformers initializes them: matrices with standard deviation 0.02
    /// (uniform, same spread), norms at one, biases at zero.
    pub fn scratch(cfg: Cfg, seed: u64) -> Model {
        let mut m = random(cfg, seed); let s = 0.02 * 3f32.sqrt(); let mut rng = crate::generate::Rng::new(seed ^ 0x5eed);
        let names: Vec<String> = m.tensors().into_iter().map(|t| t.0).collect();
        for (n, t) in names.iter().zip(m.tensors_mut()) {
            let fill = if n.contains("norm") { Some(1.0) } else if n.ends_with(".bias") { Some(0.0) } else { None };
            for x in t.iter_mut() { *x = fill.unwrap_or_else(|| (rng.uniform() * 2.0 - 1.0) as f32 * s) }
        }
        m
    }
}

pub fn random(cfg: Cfg, seed: u64) -> Model {
    let mut rng = crate::generate::Rng::new(seed);
    let mut r = |n: usize, s: f32, base: f32| -> Vec<f32> { (0..n).map(|_| base + (rng.uniform() * 2.0 - 1.0) as f32 * s).collect() };
    let (d, hd, f) = (cfg.dim, cfg.head_dim, cfg.ffn); let (qd, kd) = (cfg.heads * hd, cfg.kv_heads * hd);
    let layers = (0..cfg.layers).map(|_| Layer {
        n1: r(d, 0.2, 1.0), q: r(qd * d, 0.4, 0.0), k: r(kd * d, 0.4, 0.0), v: r(kd * d, 0.4, 0.0), o: r(d * qd, 0.4, 0.0),
        qb: cfg.qkv_bias.then(|| r(qd, 0.1, 0.0)), kb: cfg.qkv_bias.then(|| r(kd, 0.1, 0.0)), vb: cfg.qkv_bias.then(|| r(kd, 0.1, 0.0)),
        qn: cfg.qk_norm.then(|| r(hd, 0.2, 1.0)), kn: cfg.qk_norm.then(|| r(hd, 0.2, 1.0)),
        post_attn: cfg.gemma.then(|| r(d, 0.2, 1.0)), post_ff: cfg.gemma.then(|| r(d, 0.2, 1.0)),
        n2: r(d, 0.2, 1.0), gate: r(f * d, 0.4, 0.0), up: r(f * d, 0.4, 0.0), down: r(d * f, 0.3, 0.0),
    }).collect();
    let (embed, norm) = (r(cfg.vocab * d, 0.5, 0.0), r(d, 0.2, 1.0));
    Model { vocab: cfg.vocab, embed, head: None, norm, layers, cfg, pre: "model.".into() }
}
