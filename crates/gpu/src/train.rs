//! LoRA training on the GPU with the frozen base in f32, f16, Q8 or Q4 (QLoRA): owlore_core::train's forward,
//! hand-written backward, cross-entropy and AdamW, step for step, so losses and gradients match the CPU engine.
use crate::gpu::{groups, AdamW, Gpu};
use crate::model::{rope_table, Mat};
use crate::quant::WFmt;
use crate::Res;
use owlore_core::{generate::Rng, model::Model, train::{lr_at, Ex, Lora, Opts, Progress}, Cfg};
use std::collections::HashMap;
use wgpu::Buffer;

/// Where each target's x A^T is kept between forward and backward (TARGETS order).
const XA: [&str; 7] = ["xa0", "xa1", "xa2", "xa3", "xa4", "xa5", "xa6"];

/// A LoRA pair with its gradients and AdamW moments.
struct Ad { a: Buffer, b: Buffer, ga: Buffer, gb: Buffer, m: [Buffer; 4] }
struct L { n1: Buffer, n2: Buffer, qkn: Option<(Buffer, Buffer)>, pa: Option<Buffer>, pf: Option<Buffer>, w: Vec<Mat>, b: Vec<Option<Buffer>>, ab: Vec<Option<Ad>> }

/// C = [C +] alpha A B (see the mm kernel), sizes and strides in elements.
#[derive(Clone, Copy)]
struct Mm { m: usize, n: usize, k: usize, ars: usize, acs: usize, brs: usize, bcs: usize, ldc: usize, aoff: usize, boff: usize, coff: usize, asb: usize, bsb: usize, csb: usize, rep: usize, z: usize, acc: bool, alpha: f32 }
impl Mm { fn new(m: usize, n: usize, k: usize) -> Mm { Mm { m, n, k, ars: 0, acs: 0, brs: 0, bcs: 0, ldc: 0, aoff: 0, boff: 0, coff: 0, asb: 0, bsb: 0, csb: 0, rep: 1, z: 1, acc: false, alpha: 1.0 } } }

/// Row-per-workgroup grid for `n` rows.
fn rows(n: usize) -> (u32, u32) { if n <= 65535 { (n as u32, 1) } else { (65535, n.div_ceil(65535) as u32) } }
fn f(x: f32) -> u32 { x.to_bits() }

/// Parameter slots in the trainer's uniform buffer, each 256 bytes (the usual offset alignment) apart.
const SLOTS: usize = 4096;
const SLOT: u64 = 256;
/// Rows per slice in `dyw_split`.
const SPLIT: usize = 2048;

/// Records launches and copies, one compute pass each; each launch's parameters go into the next slot of `ub`.
struct Rec<'a> { g: &'a Gpu, e: wgpu::CommandEncoder, ub: &'a Buffer, slot: usize }
impl<'a> Rec<'a> {
    fn new(g: &'a Gpu, ub: &'a Buffer) -> Rec<'a> { Rec { g, e: g.device.create_command_encoder(&Default::default()), ub, slot: 0 } }
    fn op<const N: usize>(&mut self, k: &str, p: [u32; N], b: &[(u32, &Buffer)], grid: (u32, u32)) {
        if self.slot == SLOTS { self.submit() }
        let mut pv = p.to_vec(); pv.resize(N.div_ceil(4) * 4, 0); let off = self.slot as u64 * SLOT; self.slot += 1;
        // queue writes land before the next submit, after the ones already queued: a slot is never rewritten under a running launch
        self.g.queue.write_buffer(self.ub, off, bytemuck::cast_slice(&pv));
        let o = self.g.op_with(k, wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: self.ub, offset: off, size: std::num::NonZeroU64::new(pv.len() as u64 * 4) }), b, grid);
        Gpu::record(&mut self.e, &[&o])
    }
    fn copy(&mut self, a: &Buffer, b: &Buffer, n: usize) { self.e.copy_buffer_to_buffer(a, 0, b, 0, (n * 4) as u64) }
    fn clear(&mut self, b: &Buffer) { self.e.clear_buffer(b, 0, None) }
    /// Submit what is recorded and wait for it: with a non-blocking poll wgpu never reclaimed the bind groups (+500 MB per training step).
    // shortcut: the CPU waits on the GPU after every layer; overlap them (wait only every few submits) if the CPU side shows up in profiles
    fn submit(&mut self) {
        let e = std::mem::replace(&mut self.e, self.g.device.create_command_encoder(&Default::default())); self.g.queue.submit([e.finish()]);
        self.g.device.poll(wgpu::PollType::wait_indefinitely()).ok(); self.slot = 0;
    }
    fn mm(&mut self, s: Mm, a: &Buffer, b: &Buffer, fmt: WFmt, c: &Buffer) {
        let (u, tiles) = (|x: usize| x as u32, s.m.div_ceil(64));
        self.op(&format!("mm_{}", fmt.name()), [u(s.m), u(s.n), u(s.k), s.acc as u32, u(s.ars), u(s.acs), u(s.brs), u(s.bcs), u(s.ldc), u(s.aoff), u(s.boff), u(s.coff),
            u(s.asb), u(s.bsb), u(s.csb), u(s.rep), f(s.alpha), u(tiles), 0, 0], &[(2, b), (3, a), (4, c)], (s.n.div_ceil(64) as u32, (tiles * s.z) as u32));
    }
    /// y[n x out] (+)= x W^T, x read from element `xoff`; one launch per part of W.
    fn xwt(&mut self, x: &Buffer, xoff: usize, n: usize, w: &Mat, y: &Buffer, acc: bool) {
        let out = w.parts.last().map_or(0, |p| p.1 + p.2);
        for (b, r0, rn) in &w.parts { let mut s = Mm::new(n, *rn, w.cols); s.ars = w.cols; s.acs = 1; s.aoff = xoff; s.brs = 1; s.bcs = w.cols; s.ldc = out; s.coff = *r0; s.acc = acc; self.mm(s, x, b, w.fmt, y) }
    }
    /// dx[n x cols] (+)= dy W.
    fn dyw(&mut self, dy: &Buffer, n: usize, w: &Mat, dx: &Buffer, acc: bool) {
        let out = w.parts.last().map_or(0, |p| p.1 + p.2);
        for (i, (b, r0, rn)) in w.parts.iter().enumerate() { let mut s = Mm::new(n, w.cols, *rn); s.ars = out; s.acs = 1; s.aoff = *r0; s.brs = w.cols; s.bcs = 1; s.ldc = w.cols; s.acc = acc || i > 0; self.mm(s, dy, b, w.fmt, dx) }
    }
    /// dx[n x cols] += dy W for a W with many rows (the output head): the rows are split into slices of
    /// SPLIT, multiplied as a batch into `part` and summed, so the product is not left to a handful of workgroups.
    fn dyw_split(&mut self, dy: &Buffer, n: usize, w: &Mat, dx: &Buffer, dxoff: usize, part: &Buffer) {
        let out = w.parts.last().map_or(0, |p| p.1 + p.2); let c = w.cols;
        for (b, r0, rn) in &w.parts {
            let z = (rn / SPLIT).max(1); let k = rn / z;
            let mut s = Mm::new(n, c, k); s.ars = out; s.acs = 1; s.aoff = *r0; s.asb = k; s.brs = c; s.bcs = 1; s.bsb = k * c; s.ldc = c; s.csb = n * c; s.z = z;
            self.mm(s, dy, b, w.fmt, part);
            // the rows left over go into the first partial product
            if z * k < *rn { let mut s = Mm::new(n, c, rn - z * k); s.ars = out; s.acs = 1; s.aoff = r0 + z * k; s.boff = z * k * c; s.brs = c; s.bcs = 1; s.ldc = c; s.acc = true; self.mm(s, dy, b, w.fmt, part) }
            self.op("sumz", [(n * c) as u32, z as u32, dxoff as u32, 0], &[(2, part), (4, dx)], groups(n * c));
        }
    }
    fn rms(&mut self, x: &Buffer, w: &Buffer, y: &Buffer, r: &Buffer, n: usize, width: usize, eps: f32) { self.op("rmsr", [n as u32, width as u32, f(eps), 0], &[(2, x), (3, w), (4, y), (5, r)], rows(n)) }
    /// dx += the rms backward of dy.
    fn rmsb(&mut self, x: &Buffer, w: &Buffer, r: &Buffer, dy: &Buffer, dx: &Buffer, n: usize, width: usize) { self.op("rmsb", [n as u32, width as u32, 0, 0], &[(2, x), (3, w), (5, r), (6, dy), (4, dx)], rows(n)) }
    fn rope(&mut self, x: &Buffer, cs: &Buffer, t: usize, heads: usize, hd: usize, back: bool) { self.op("ropet", [t as u32, heads as u32, hd as u32, back as u32], &[(2, cs), (4, x)], groups(t * heads * hd / 2)) }
    fn add(&mut self, a: &Buffer, b: &Buffer, n: usize) { self.op("add", [n as u32, 0, 0, 0], &[(2, b), (4, a)], groups(n)) }
}

/// A model on the GPU for LoRA training: frozen base in `fmt` (norms and biases f32), LoRA, gradients and moments f32.
pub struct GpuTrainer {
    pub gpu: Gpu, pub cfg: Cfg, pub fmt: WFmt, vocab: usize, r: usize, s: f32,
    embed: Mat, head: Option<Mat>, norm: Buffer, layers: Vec<L>,
    /// workspace for sequences of up to `cap` tokens, and the layer inputs kept for backward
    ws: HashMap<&'static str, Buffer>, xs: Vec<Buffer>, cs: Vec<Buffer>, cap: usize, adam_t: i32, ub: Buffer,
}

impl GpuTrainer {
    /// Upload `m` with its matrices in `fmt`, and `lora` (the starting adapter).
    // shortcut: needs the f32 CPU model in RAM while uploading; stream from the weight files like GpuModel::load when RAM is tight
    pub fn new(m: &Model, lora: &Lora, fmt: WFmt) -> Res<GpuTrainer> {
        let gpu = Gpu::new()?; let c = m.cfg.clone();
        if c.heads % c.kv_heads != 0 { return Err("query heads are not a multiple of key/value heads".into()) }
        if lora.ab.len() != c.layers { return Err("the adapter does not fit this model".into()) }
        let ts: HashMap<String, (Vec<usize>, &Vec<f32>)> = m.tensors().into_iter().map(|(n, s, v)| (n, (s, v))).collect();
        let get = |n: &str| ts.get(n).map(|x| x.1).ok_or(format!("missing tensor {n}"));
        let mat = |n: &str| -> Res<Mat> { let (s, v) = ts.get(n).ok_or(format!("missing tensor {n}"))?; Mat::new(&gpu, v, s[0], s[1], fmt) };
        let up = |n: &str| get(n).map(|v| gpu.upload(v));
        let (p, z) = (&m.pre, |n: usize| gpu.zeros(n));
        let mut layers = vec![];
        for i in 0..c.layers {
            let n = |s: &str| format!("{p}layers.{i}.{s}.weight");
            let ab = (0..7).map(|t| lora.ab[i][t].as_ref().map(|(a, b)| Ad { a: gpu.upload(a), b: gpu.upload(b), ga: z(a.len()), gb: z(b.len()), m: [z(a.len()), z(a.len()), z(b.len()), z(b.len())] })).collect();
            layers.push(L {
                n1: up(&n("input_layernorm"))?, n2: up(&n(if c.gemma { "pre_feedforward_layernorm" } else { "post_attention_layernorm" }))?,
                qkn: if c.qk_norm { Some((up(&n("self_attn.q_norm"))?, up(&n("self_attn.k_norm"))?)) } else { None },
                pa: if c.gemma { Some(up(&n("post_attention_layernorm"))?) } else { None }, pf: if c.gemma { Some(up(&n("post_feedforward_layernorm"))?) } else { None },
                w: (0..7).map(|t| mat(&format!("{}.weight", m.lin_name(i, t)))).collect::<Res<_>>()?,
                b: (0..3).map(|t| up(&format!("{}.bias", m.lin_name(i, t))).ok()).collect(), ab,
            });
        }
        let head = if ts.contains_key("lm_head.weight") { Some(mat("lm_head.weight")?) } else { None };
        let (embed, norm) = (mat(&format!("{p}embed_tokens.weight"))?, up(&format!("{p}norm.weight"))?);
        if gpu.device.limits().min_uniform_buffer_offset_alignment as u64 > SLOT { return Err("GPU needs uniform offsets aligned to more than 256 bytes".into()) }
        let ub = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("params"), size: SLOTS as u64 * SLOT, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        gpu.flush();
        Ok(GpuTrainer { ub, cfg: c, fmt, vocab: m.vocab, r: lora.r, s: lora.scale(), embed, head, norm, layers, ws: HashMap::new(), xs: vec![], cs: vec![], cap: 0, adam_t: 0, gpu })
    }

    fn b(&self, k: &str) -> &Buffer { &self.ws[k] }
    fn shape(&self, t: usize) -> (usize, usize) { let c = &self.cfg; let (d, q, kv) = (c.dim, c.heads * c.head_dim, c.kv_heads * c.head_dim); [(q, d), (kv, d), (kv, d), (d, q), (c.ffn, d), (c.ffn, d), (d, c.ffn)][t] }
    fn ads(&self) -> impl Iterator<Item = &Ad> { self.layers.iter().flat_map(|l| l.ab.iter().flatten()) }

    /// Room for sequences of `t` tokens (grows, never shrinks).
    fn ensure(&mut self, t: usize) {
        if t <= self.cap { return }
        let c = self.cfg.clone(); let (d, f, h, kvh) = (c.dim, c.ffn, c.heads, c.kv_heads); let (qd, kd) = (h * c.head_dim, kvh * c.head_dim);
        let mut v: Vec<(&'static str, usize)> = ["h1", "o0", "o1", "x2", "h2", "y0", "y1", "dx", "dy0", "dh", "do0", "hn", "dhn", "xo"].map(|k| (k, t * d)).to_vec();
        v.extend(["r1", "r2", "ro", "ry", "rn", "ids", "tg", "loss"].map(|k| (k, t)));
        v.extend(["q", "qraw", "att", "datt", "dq", "dqr"].map(|k| (k, t * qd)));
        v.extend(["k", "kraw", "v", "dk", "dv", "dkr"].map(|k| (k, t * kd)));
        v.extend([("rq", t * h), ("rk", t * kvh), ("S", h * t * t), ("dP", h * t * t), ("logits", 64.min(t) * self.vocab), ("part", 64.min(t) * d * (self.vocab / SPLIT).max(1)), ("sq", 2 * self.ads().count())]);
        v.extend(["g", "u", "act", "dact", "dg", "du"].map(|k| (k, t * f)));
        v.extend(XA.iter().chain(&["dxa"]).map(|&k| (k, t * self.r)));
        drop(std::mem::take(&mut self.ws)); drop(std::mem::take(&mut self.xs)); // free the old workspace first
        let g = &self.gpu;
        self.ws = v.into_iter().map(|(k, n)| (k, g.zeros(n))).collect();
        self.xs = (0..=c.layers).map(|_| g.zeros(t * d)).collect();
        self.cs = vec![g.upload(&rope_table(&c.inv_freq, t)), g.upload(&rope_table(&c.inv_freq_local, t))];
        self.cap = t;
    }

    /// y = x W^T + b + s (x A^T) B^T, with x A^T kept in XA[ti].
    fn lin_fwd(&self, e: &mut Rec, li: usize, ti: usize, x: &Buffer, n: usize, y: &Buffer) {
        let l = &self.layers[li]; let (out, inp) = self.shape(ti); let r = self.r;
        e.xwt(x, 0, n, &l.w[ti], y, false);
        if let Some(Some(b)) = l.b.get(ti) { e.op("bias", [(n * out) as u32, out as u32, 0, 0], &[(2, b), (4, y)], groups(n * out)) }
        if let Some(ad) = &l.ab[ti] {
            let xa = self.b(XA[ti]);
            let mut s = Mm::new(n, r, inp); s.ars = inp; s.acs = 1; s.brs = 1; s.bcs = inp; s.ldc = r; e.mm(s, x, &ad.a, WFmt::F32, xa);
            let mut s = Mm::new(n, out, r); s.ars = r; s.acs = 1; s.brs = 1; s.bcs = r; s.ldc = out; s.acc = true; s.alpha = self.s; e.mm(s, xa, &ad.b, WFmt::F32, y);
        }
    }
    /// dx (+)= dy W (+ the LoRA path), and the LoRA gradients += their share.
    fn lin_bwd(&self, e: &mut Rec, li: usize, ti: usize, dy: &Buffer, x: &Buffer, n: usize, dx: &Buffer, acc: bool) {
        let l = &self.layers[li]; let (out, inp) = self.shape(ti); let r = self.r;
        e.dyw(dy, n, &l.w[ti], dx, acc);
        if let Some(ad) = &l.ab[ti] {
            let (xa, dxa) = (self.b(XA[ti]), self.b("dxa"));
            let mut s = Mm::new(out, r, n); s.ars = 1; s.acs = out; s.brs = r; s.bcs = 1; s.ldc = r; s.acc = true; s.alpha = self.s; e.mm(s, dy, xa, WFmt::F32, &ad.gb);
            let mut s = Mm::new(n, r, out); s.ars = out; s.acs = 1; s.brs = r; s.bcs = 1; s.ldc = r; s.alpha = self.s; e.mm(s, dy, &ad.b, WFmt::F32, dxa);
            let mut s = Mm::new(r, inp, n); s.ars = 1; s.acs = r; s.brs = inp; s.bcs = 1; s.ldc = inp; s.acc = true; e.mm(s, dxa, x, WFmt::F32, &ad.ga);
            let mut s = Mm::new(n, inp, r); s.ars = r; s.acs = 1; s.brs = inp; s.bcs = 1; s.ldc = inp; s.acc = true; e.mm(s, dxa, &ad.a, WFmt::F32, dx);
        }
    }
    fn win(&self, li: usize) -> usize { let c = &self.cfg; if c.windowed[li] && c.window > 0 { c.window } else { 0 } }
    fn cs(&self, li: usize) -> &Buffer { &self.cs[(self.cfg.gemma && self.cfg.windowed[li]) as usize] }

    /// One layer, `xin` -> `xout`, keeping in the workspace what backward needs.
    fn layer_fwd(&self, e: &mut Rec, li: usize, xin: &Buffer, xout: &Buffer, t: usize) {
        let (c, l) = (&self.cfg, &self.layers[li]); let b = |k| self.b(k);
        let (d, hd, h, kvh) = (c.dim, c.head_dim, c.heads, c.kv_heads); let (qd, kd, rep) = (h * hd, kvh * hd, h / kvh);
        e.rms(xin, &l.n1, b("h1"), b("r1"), t, d, c.eps);
        let (qo, ko) = if l.qkn.is_some() { ("qraw", "kraw") } else { ("q", "k") };
        self.lin_fwd(e, li, 0, b("h1"), t, b(qo)); self.lin_fwd(e, li, 1, b("h1"), t, b(ko)); self.lin_fwd(e, li, 2, b("h1"), t, b("v"));
        if let Some((qn, kn)) = &l.qkn { e.rms(b("qraw"), qn, b("q"), b("rq"), t * h, hd, c.eps); e.rms(b("kraw"), kn, b("k"), b("rk"), t * kvh, hd, c.eps) }
        e.rope(b("q"), self.cs(li), t, h, hd, false); e.rope(b("k"), self.cs(li), t, kvh, hd, false);
        // S = scale Q K^T per head, causal softmax, att = S V
        let mut s = Mm::new(t, t, hd); s.ars = qd; s.acs = 1; s.asb = hd; s.brs = 1; s.bcs = kd; s.bsb = hd; s.rep = rep; s.ldc = t; s.csb = t * t; s.z = h; s.alpha = c.scale;
        e.mm(s, b("q"), b("k"), WFmt::F32, b("S"));
        e.op("softmax", [(h * t) as u32, t as u32, self.win(li) as u32, 0], &[(4, b("S"))], rows(h * t));
        let mut o = Mm::new(t, hd, t); o.ars = t; o.acs = 1; o.asb = t * t; o.brs = kd; o.bcs = 1; o.bsb = hd; o.rep = rep; o.ldc = qd; o.csb = hd; o.z = h;
        e.mm(o, b("S"), b("v"), WFmt::F32, b("att"));
        self.lin_fwd(e, li, 3, b("att"), t, b("o0"));
        // Gemma normalizes the attention and MLP outputs before adding them back
        let o1 = match &l.pa { Some(w) => { e.rms(b("o0"), w, b("o1"), b("ro"), t, d, c.eps); "o1" } None => "o0" };
        e.copy(xin, b("x2"), t * d); e.add(b("x2"), b(o1), t * d);
        e.rms(b("x2"), &l.n2, b("h2"), b("r2"), t, d, c.eps);
        self.lin_fwd(e, li, 4, b("h2"), t, b("g")); self.lin_fwd(e, li, 5, b("h2"), t, b("u"));
        e.op("glu", [(t * c.ffn) as u32, c.gemma as u32, 0, 0], &[(2, b("g")), (3, b("u")), (4, b("act"))], groups(t * c.ffn));
        self.lin_fwd(e, li, 6, b("act"), t, b("y0"));
        let y1 = match &l.pf { Some(w) => { e.rms(b("y0"), w, b("y1"), b("ry"), t, d, c.eps); "y1" } None => "y0" };
        e.copy(b("x2"), xout, t * d); e.add(xout, b(y1), t * d);
    }

    /// Backward through layer `li` right after its forward: "dx" goes from d(output) to d(input).
    fn layer_bwd(&self, e: &mut Rec, li: usize, xin: &Buffer, t: usize) {
        let (c, l) = (&self.cfg, &self.layers[li]); let b = |k| self.b(k);
        let (d, hd, h, kvh) = (c.dim, c.head_dim, c.heads, c.kv_heads); let (qd, kd, rep) = (h * hd, kvh * hd, h / kvh);
        // MLP
        let dy0 = match &l.pf { Some(w) => { e.clear(b("dy0")); e.rmsb(b("y0"), w, b("ry"), b("dx"), b("dy0"), t, d); "dy0" } None => "dx" };
        self.lin_bwd(e, li, 6, b(dy0), b("act"), t, b("dact"), false);
        e.op("glub", [(t * c.ffn) as u32, c.gemma as u32, 0, 0], &[(2, b("g")), (3, b("u")), (5, b("dact")), (4, b("dg")), (6, b("du"))], groups(t * c.ffn));
        self.lin_bwd(e, li, 4, b("dg"), b("h2"), t, b("dh"), false); self.lin_bwd(e, li, 5, b("du"), b("h2"), t, b("dh"), true);
        e.rmsb(b("x2"), &l.n2, b("r2"), b("dh"), b("dx"), t, d);
        // attention
        let do0 = match &l.pa { Some(w) => { e.clear(b("do0")); e.rmsb(b("o0"), w, b("ro"), b("dx"), b("do0"), t, d); "do0" } None => "dx" };
        self.lin_bwd(e, li, 3, b(do0), b("att"), t, b("datt"), false);
        let mut dp = Mm::new(t, t, hd); dp.ars = qd; dp.acs = 1; dp.asb = hd; dp.brs = 1; dp.bcs = kd; dp.bsb = hd; dp.rep = rep; dp.ldc = t; dp.csb = t * t; dp.z = h;
        e.mm(dp, b("datt"), b("v"), WFmt::F32, b("dP"));
        e.op("smb", [(h * t) as u32, t as u32, f(c.scale), 0], &[(2, b("S")), (4, b("dP"))], rows(h * t));
        let mut dq = Mm::new(t, hd, t); dq.ars = t; dq.acs = 1; dq.asb = t * t; dq.brs = kd; dq.bcs = 1; dq.bsb = hd; dq.rep = rep; dq.ldc = qd; dq.csb = hd; dq.z = h;
        e.mm(dq, b("dP"), b("k"), WFmt::F32, b("dq"));
        // dK and dV of group g sum over its heads g rep + r: one launch per r, so writes never race
        for r in 0..rep {
            let mut s = Mm::new(t, hd, t); s.ars = 1; s.acs = t; s.aoff = r * t * t; s.asb = rep * t * t; s.brs = qd; s.bcs = 1; s.boff = r * hd; s.bsb = rep * hd;
            s.ldc = kd; s.csb = hd; s.z = kvh; s.acc = r > 0;
            e.mm(s, b("dP"), b("q"), WFmt::F32, b("dk")); e.mm(s, b("S"), b("datt"), WFmt::F32, b("dv"));
        }
        e.rope(b("dq"), self.cs(li), t, h, hd, true); e.rope(b("dk"), self.cs(li), t, kvh, hd, true);
        let (dq, dk) = match &l.qkn {
            Some((qn, kn)) => { e.clear(b("dqr")); e.clear(b("dkr")); e.rmsb(b("qraw"), qn, b("rq"), b("dq"), b("dqr"), t * h, hd); e.rmsb(b("kraw"), kn, b("rk"), b("dk"), b("dkr"), t * kvh, hd); ("dqr", "dkr") }
            None => ("dq", "dk"),
        };
        self.lin_bwd(e, li, 0, b(dq), b("h1"), t, b("dh"), false); self.lin_bwd(e, li, 1, b(dk), b("h1"), t, b("dh"), true); self.lin_bwd(e, li, 2, b("dv"), b("h1"), t, b("dh"), true);
        e.rmsb(xin, &l.n1, b("r1"), b("dh"), b("dx"), t, d);
    }

    /// owlore_core::train::loss on the GPU: mean cross-entropy over the positions where `mask` is set; with `grad`,
    /// adds `weight` times the LoRA gradients into the GPU's gradient buffers.
    // shortcut: always recomputes each layer in backward (Opts::budget is ignored); keep activations when memory allows if speed matters
    pub fn loss(&mut self, ids: &[u32], mask: &[bool], weight: f32, grad: bool) -> Res<f32> {
        let t = ids.len();
        if mask.len() != t { return Err("mask and ids differ in length".into()) }
        if let Some(&bad) = ids.iter().find(|&&i| i as usize >= self.vocab) { return Err(format!("token {bad} outside the vocabulary")) }
        let tg: Vec<i32> = (0..t).map(|i| if i + 1 < t && mask[i + 1] { ids[i + 1] as i32 } else { -1 }).collect();
        let n = tg.iter().filter(|&&x| x >= 0).count(); if n == 0 { return Ok(0.0) }
        self.ensure(t);
        let s = &*self; let (c, b) = (&s.cfg, |k| s.b(k)); let (d, v, nl) = (c.dim, s.vocab, c.layers);
        s.gpu.queue.write_buffer(b("ids"), 0, bytemuck::cast_slice(ids)); s.gpu.queue.write_buffer(b("tg"), 0, bytemuck::cast_slice(&tg));
        let mut e = Rec::new(&s.gpu, &s.ub);
        e.clear(b("loss"));
        let es = if c.gemma { (d as f32).sqrt() } else { 1.0 };
        for (w, r0, rn) in &s.embed.parts { e.op(&format!("gather_{}", s.fmt.name()), [t as u32, d as u32, *r0 as u32, *rn as u32, f(es), 0, 0, 0], &[(2, w), (5, b("ids")), (4, &s.xs[0])], groups(t * d)) }
        for li in 0..nl { s.layer_fwd(&mut e, li, &s.xs[li], &s.xs[li + 1], t); e.submit() }
        e.rms(&s.xs[nl], &s.norm, b("hn"), b("rn"), t, d, c.eps);
        if grad { e.clear(b("dhn")) }
        let head = s.head.as_ref().unwrap_or(&s.embed);
        for r0 in (0..t).step_by(64) {
            let cn = 64.min(t - r0); if tg[r0..r0 + cn].iter().all(|&x| x < 0) { continue }
            e.xwt(b("hn"), r0 * d, cn, head, b("logits"), false);
            e.op("ce", [cn as u32, v as u32, r0 as u32, grad as u32, f(weight / n as f32), 0, 0, 0], &[(2, b("tg")), (4, b("logits")), (5, b("loss"))], rows(cn));
            if grad { e.dyw_split(b("logits"), cn, head, b("dhn"), r0 * d, b("part")) }
        }
        if grad {
            e.clear(b("dx")); e.rmsb(&s.xs[nl], &s.norm, b("rn"), b("dhn"), b("dx"), t, d); e.submit();
            for li in (0..nl).rev() { s.layer_fwd(&mut e, li, &s.xs[li], b("xo"), t); s.layer_bwd(&mut e, li, &s.xs[li], t); e.submit() }
        }
        e.submit();
        Ok((s.gpu.read(b("loss"), t).iter().map(|&x| x as f64).sum::<f64>() / n as f64) as f32)
    }

    /// owlore_core::train::eval_loss: the mean loss over `data`.
    pub fn eval_loss(&mut self, data: &[Ex]) -> Res<f32> { let mut s = 0.0; for (ids, mask) in data { s += self.loss(ids, mask, 1.0, false)? } Ok(s / data.len().max(1) as f32) }

    /// One AdamW update as owlore_core::train::AdamW, the gradients clipped to norm `clip` first (0: no clipping); zeroes them after.
    /// Returns the gradient norm.
    pub fn update(&mut self, lr: f32, clip: f32, wd: f32) -> f32 {
        self.adam_t += 1; let t = self.adam_t;
        let ads: Vec<&Ad> = self.ads().collect(); let sq = self.b("sq"); let g = &self.gpu;
        let mut e = Rec::new(g, &self.ub);
        for (i, ad) in ads.iter().enumerate() { for (j, gr) in [&ad.ga, &ad.gb].into_iter().enumerate() { e.op("sumsq", [(gr.size() / 4) as u32, (2 * i + j) as u32, 0, 0], &[(2, gr), (4, sq)], (1, 1)) } }
        e.submit();
        let gn = g.read(sq, 2 * ads.len()).iter().map(|&x| x as f64).sum::<f64>().sqrt() as f32;
        let gs = if clip > 0.0 && gn > clip { clip / gn } else { 1.0 };
        let h = AdamW { lr, b1: 0.9, b2: 0.999, eps: 1e-8, wd };
        let (bc1, bc2) = (1.0 - h.b1.powi(t), 1.0 - h.b2.powi(t));
        for ad in &ads { for (w, gr, m, v) in [(&ad.a, &ad.ga, &ad.m[0], &ad.m[1]), (&ad.b, &ad.gb, &ad.m[2], &ad.m[3])] {
            let n = (w.size() / 4) as usize;
            e.op("adamw", [n as u32, f(h.lr), f(h.b1), f(h.b2), f(h.eps), f(h.wd), f(bc1), f(bc2), f(gs)], &[(2, gr), (4, w), (5, m), (6, v)], groups(n));
            e.clear(gr);
        } }
        e.submit();
        gn
    }

    /// Copy the GPU's LoRA weights (or, with `grads`, their gradients) into `into`, which has this trainer's shapes.
    pub fn read_lora(&self, into: &mut Lora, grads: bool) {
        for (l, row) in self.layers.iter().zip(&mut into.ab) { for (ad, x) in l.ab.iter().zip(row) { if let (Some(ad), Some((a, b))) = (ad, x) {
            let (ba, bb) = if grads { (&ad.ga, &ad.gb) } else { (&ad.a, &ad.b) };
            *a = self.gpu.read(ba, a.len()); *b = self.gpu.read(bb, b.len());
        } } }
    }
}

/// owlore_core::train::train for LoRA on the GPU, base weights in `fmt`. `on` sees every step; `lora` holds the trained
/// weights when `p.best` (read back from the GPU then) and when this returns.
pub fn train(m: &Model, lora: &mut Lora, fmt: WFmt, data: &[Ex], held: &[Ex], o: &Opts, mut on: impl FnMut(&Progress, &Model, Option<&Lora>) -> bool) -> Res<()> {
    if data.is_empty() { return Err("no training examples".into()) }
    let mut g = GpuTrainer::new(m, lora, fmt)?; let mut rng = Rng::new(o.seed);
    // the longest sequence first, so the workspace is made once
    g.ensure(data.iter().chain(held).map(|e| e.0.len()).max().unwrap_or(1));
    let mut order: Vec<usize> = vec![]; let mut best = f32::INFINITY; let t0 = std::time::Instant::now();
    for step in 0..o.steps {
        let mut sum = 0.0;
        for _ in 0..o.batch {
            if order.is_empty() { order = (0..data.len()).collect(); for i in (1..order.len()).rev() { order.swap(i, (rng.uniform() * (i + 1) as f64) as usize % (i + 1)) } }
            let (ids, mask) = &data[order.pop().unwrap()];
            sum += g.loss(ids, mask, 1.0 / o.batch as f32, true)?;
        }
        let lr = lr_at(o, step); g.update(lr, o.clip, o.wd);
        let last = step + 1 == o.steps;
        let eval = if !held.is_empty() && o.looks(step + 1) { Some(g.eval_loss(held)?) } else { None };
        let better = match eval { Some(e) => e < best, None => held.is_empty() && last };
        if let Some(e) = eval { if e < best { best = e } }
        if better { g.read_lora(lora, false) }
        let p = Progress { step: step + 1, loss: sum / o.batch as f32, lr, eval, best: better, secs: t0.elapsed().as_secs_f64() };
        if !on(&p, m, Some(lora)) { break }
    }
    g.read_lora(lora, false);
    Ok(())
}
