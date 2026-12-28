//! The transformer of owlore_core::Model::step, run on the GPU with the KV cache kept there.
use crate::gpu::{groups, Gpu, Op};
use crate::quant::{pack, WFmt};
use crate::Res;
use owlore_core::{generate::{Rng, Sampler}, st::{open_dir, StFile}, Cfg};
use std::path::Path;

/// Positions the KV cache holds.
// shortcut: fixed context; make it a load option when longer chats are needed
pub const CTX: usize = 2048;

/// A weight matrix on the GPU, split by rows into parts that fit one buffer.
pub(crate) struct Mat { pub(crate) parts: Vec<(wgpu::Buffer, usize, usize)>, pub(crate) cols: usize, pub(crate) fmt: WFmt }

impl Mat {
    pub(crate) fn new(gpu: &Gpu, v: &[f32], rows: usize, cols: usize, fmt: WFmt) -> Res<Mat> {
        if cols % 32 != 0 { return Err(format!("matrix width {cols} is not a multiple of 32")) }
        let per = ((gpu.max_buffer() / 4) as usize / fmt.words(cols)).min(65535 * 8).min(rows);
        let parts = (0..rows).step_by(per).map(|r0| {
            let n = per.min(rows - r0); let rows_v = &v[r0 * cols..(r0 + n) * cols];
            let b = if fmt == WFmt::F32 { gpu.upload(rows_v) } else { gpu.upload(&pack(fmt, rows_v)) };
            gpu.flush(); (b, r0, n)
        }).collect();
        Ok(Mat { parts, cols, fmt })
    }
    /// y = M x, one launch per part.
    fn mv(&self, gpu: &Gpu, x: &wgpu::Buffer, y: &wgpu::Buffer) -> Vec<Op> {
        self.parts.iter().map(|(w, r0, n)| gpu.op(&format!("mv_{}", self.fmt.name()), [*n as u32, self.cols as u32, *r0 as u32, 0, 0, 0, 0, 0], &[(2, w), (3, x), (4, y)], (n.div_ceil(8) as u32, 1))).collect()
    }
}

struct Layer { pre: Vec<Op>, post: Vec<Op>, kc: wgpu::Buffer, vc: wgpu::Buffer }

pub struct GpuModel {
    pub cfg: Cfg, pub vocab: usize, pub fmt: WFmt, pub gpu: Gpu,
    /// tokens in the KV cache; `step` reads the next one at this position
    pub pos: usize,
    state: wgpu::Buffer, embed: Vec<Op>, embed_rows: usize, layers: Vec<Layer>, tail: Vec<Op>,
    k: wgpu::Buffer, v: wgpu::Buffer, logits: wgpu::Buffer, readback: wgpu::Buffer,
}

/// Reads tensors by name across the weight files, the way owlore_core::Model::load does.
struct W<'a> { files: &'a [StFile], pre: &'static str, gemma: bool }
impl W<'_> {
    fn has(&self, n: &str) -> bool { self.files.iter().any(|f| f.has(n)) }
    fn get(&self, n: &str, want: usize) -> Res<Vec<f32>> {
        let (v, _) = self.files.iter().find(|f| f.has(n)).ok_or(format!("missing tensor {n}"))?.get(n)?;
        if v.len() != want { return Err(format!("{n}: {} values, expected {want}", v.len())) } Ok(v)
    }
    /// Gemma stores norm weights as w and applies (1 + w)
    fn norm(&self, gpu: &Gpu, n: &str, want: usize) -> Res<wgpu::Buffer> {
        let mut w = self.get(&format!("{}{n}", self.pre), want)?; if self.gemma { for x in &mut w { *x += 1.0 } } Ok(gpu.upload(&w))
    }
    fn mat(&self, gpu: &Gpu, n: &str, rows: usize, cols: usize, fmt: WFmt) -> Res<Mat> { Mat::new(gpu, &self.get(n, rows * cols)?, rows, cols, fmt) }
}

fn f(x: f32) -> u32 { x.to_bits() }

/// (cos, sin) of pos * freq for every position, computed like the CPU rope so F32 matches exactly.
pub(crate) fn rope_table(inv: &[f32], n: usize) -> Vec<f32> { (0..n).flat_map(|p| inv.iter().flat_map(move |fr| { let (s, c) = (p as f32 * fr).sin_cos(); [c, s] })).collect() }

impl GpuModel {
    /// Load a model folder, one matrix at a time: read, convert, upload, drop.
    pub fn load(dir: &Path, fmt: WFmt) -> Res<GpuModel> {
        let cfg = Cfg::from_json(&std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?)?;
        let files = open_dir(dir)?;
        let pre = ["model.", "language_model.model.", "model.language_model."].into_iter().find(|p| files.iter().any(|f| f.has(&format!("{p}embed_tokens.weight")))).ok_or("no embed_tokens.weight in the weight files")?;
        let w = W { files: &files, pre, gemma: cfg.gemma };
        let gpu = Gpu::new()?;
        let c = &cfg; let (d, hd, ffn) = (c.dim, c.head_dim, c.ffn); let (qd, kd) = (c.heads * hd, c.kv_heads * hd);
        if c.heads % c.kv_heads != 0 { return Err("query heads are not a multiple of key/value heads".into()) }
        let en = format!("{pre}embed_tokens.weight");
        let (ev, shape) = files.iter().find(|f| f.has(&en)).unwrap().get(&en)?;
        let vocab = shape[0]; if ev.len() != vocab * d { return Err(format!("{en}: shape {shape:?}, expected width {d}")) }
        let emb = Mat::new(&gpu, &ev, vocab, d, fmt)?; drop(ev);
        let state = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("state"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let z = |n| gpu.zeros(n);
        let (x, h, q, k, v, att, o, g, u, sc, logits) = (z(d), z(d), z(qd), z(kd), z(kd), z(qd), z(d), z(ffn), z(ffn), z(c.heads * CTX), z(vocab));
        let (qr, kr) = if c.qk_norm { (z(qd), z(kd)) } else { (z(1), z(1)) };
        let cs = [gpu.upload(&rope_table(&c.inv_freq, CTX)), gpu.upload(&rope_table(&c.inv_freq_local, CTX))];
        let eps = f(c.eps);
        let rms = |src: &wgpu::Buffer, wt: &wgpu::Buffer, dst: &wgpu::Buffer, n: usize, heads: usize| gpu.op("rms", [n as u32, eps, 0, 0, 0, 0, 0, 0], &[(2, src), (3, wt), (4, dst)], (heads as u32, 1));
        let add = |a: &wgpu::Buffer, b: &wgpu::Buffer, n: usize| gpu.op("add", [n as u32, 0, 0, 0, 0, 0, 0, 0], &[(2, b), (4, a)], groups(n));

        let scale = if c.gemma { (d as f32).sqrt() } else { 1.0 };
        let embed = emb.parts.iter().map(|(wb, r0, n)| gpu.op(&format!("embed_{}", fmt.name()), [*n as u32, d as u32, *r0 as u32, f(scale), 0, 0, 0, 0], &[(1, &state), (2, wb), (4, &x)], groups(d))).collect();
        let embed_rows = emb.parts[0].2;

        let mut layers = vec![];
        for li in 0..c.layers {
            let (p, a, m) = (format!("layers.{li}."), format!("{pre}layers.{li}.self_attn."), format!("{pre}layers.{li}.mlp."));
            let mut pre_ops = vec![rms(&x, &w.norm(&gpu, &format!("{p}input_layernorm.weight"), d)?, &h, d, 1)];
            let (qo, ko) = if c.qk_norm { (&qr, &kr) } else { (&q, &k) };
            for (name, out, n) in [("q", qo, qd), ("k", ko, kd), ("v", &v, kd)] {
                pre_ops.extend(w.mat(&gpu, &format!("{a}{name}_proj.weight"), n, d, fmt)?.mv(&gpu, &h, out));
                let bn = format!("{a}{name}_proj.bias");
                if w.has(&bn) { pre_ops.push(add(out, &gpu.upload(&w.get(&bn, n)?), n)) }
            }
            if c.qk_norm {
                pre_ops.push(rms(&qr, &w.norm(&gpu, &format!("{p}self_attn.q_norm.weight"), hd)?, &q, hd, c.heads));
                pre_ops.push(rms(&kr, &w.norm(&gpu, &format!("{p}self_attn.k_norm.weight"), hd)?, &k, hd, c.kv_heads));
            }
            let t = &cs[(c.gemma && c.windowed[li]) as usize];
            for (buf, nh) in [(&q, c.heads), (&k, c.kv_heads)] { pre_ops.push(gpu.op("rope", [nh as u32, hd as u32, 0, 0, 0, 0, 0, 0], &[(1, &state), (2, t), (4, buf)], groups(nh * hd / 2))) }

            let (kc, vc) = (z(CTX * kd), z(CTX * kd));
            let window = if c.windowed[li] { c.window } else { 0 };
            let mut post = vec![gpu.op("attn", [c.heads as u32, c.kv_heads as u32, hd as u32, f(c.scale), window as u32, CTX as u32, 0, 0], &[(1, &state), (2, &q), (3, &kc), (5, &vc), (4, &att), (6, &sc)], (c.heads as u32, 1))];
            post.extend(w.mat(&gpu, &format!("{a}o_proj.weight"), d, qd, fmt)?.mv(&gpu, &att, &o));
            // Gemma normalizes the attention and MLP outputs before adding them back
            let residual = |post: &mut Vec<Op>, norm: &str| -> Res<()> {
                if c.gemma { post.push(rms(&o, &w.norm(&gpu, &format!("{p}{norm}.weight"), d)?, &h, d, 1)); post.push(add(&x, &h, d)) } else { post.push(add(&x, &o, d)) }
                Ok(())
            };
            residual(&mut post, "post_attention_layernorm")?;
            post.push(rms(&x, &w.norm(&gpu, &format!("{p}{}.weight", if c.gemma { "pre_feedforward_layernorm" } else { "post_attention_layernorm" }), d)?, &h, d, 1));
            post.extend(w.mat(&gpu, &format!("{m}gate_proj.weight"), ffn, d, fmt)?.mv(&gpu, &h, &g));
            post.extend(w.mat(&gpu, &format!("{m}up_proj.weight"), ffn, d, fmt)?.mv(&gpu, &h, &u));
            post.push(gpu.op("gate", [ffn as u32, c.gemma as u32, 0, 0, 0, 0, 0, 0], &[(2, &u), (4, &g)], groups(ffn)));
            post.extend(w.mat(&gpu, &format!("{m}down_proj.weight"), d, ffn, fmt)?.mv(&gpu, &g, &o));
            residual(&mut post, "post_feedforward_layernorm")?;
            layers.push(Layer { pre: pre_ops, post, kc, vc });
        }
        let mut tail = vec![rms(&x, &w.norm(&gpu, "norm.weight", d)?, &h, d, 1)];
        let head = ["lm_head.weight", "language_model.lm_head.weight"].into_iter().find(|n| w.has(n));
        tail.extend(match head { Some(n) => w.mat(&gpu, n, vocab, d, fmt)?, None => emb }.mv(&gpu, &h, &logits));
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("logits"), size: (vocab * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        gpu.flush();
        Ok(GpuModel { cfg, vocab, fmt, gpu, pos: 0, state, embed, embed_rows, layers, tail, k, v, logits, readback })
    }

    /// Forget everything after the first `n` positions (0 starts a new sequence).
    pub fn truncate(&mut self, n: usize) { self.pos = self.pos.min(n) }

    /// Read one token at position `pos` and return the logits for the next one (as owlore_core::Model::step).
    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        assert!((tok as usize) < self.vocab, "token {tok} outside the vocabulary");
        assert!(self.pos < CTX, "context full ({CTX} positions)");
        let gpu = &self.gpu; let pos = self.pos as u64;
        gpu.queue.write_buffer(&self.state, 0, bytemuck::cast_slice(&[self.pos as u32, tok, 0, 0]));
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        Gpu::record(&mut enc, &[&self.embed[tok as usize / self.embed_rows]]);
        let kw = (self.cfg.kv_heads * self.cfg.head_dim * 4) as u64;
        for l in &self.layers {
            Gpu::record(&mut enc, &l.pre.iter().collect::<Vec<_>>());
            enc.copy_buffer_to_buffer(&self.k, 0, &l.kc, pos * kw, kw); enc.copy_buffer_to_buffer(&self.v, 0, &l.vc, pos * kw, kw);
            Gpu::record(&mut enc, &l.post.iter().collect::<Vec<_>>());
        }
        Gpu::record(&mut enc, &self.tail.iter().collect::<Vec<_>>());
        enc.copy_buffer_to_buffer(&self.logits, 0, &self.readback, 0, (self.vocab * 4) as u64);
        gpu.queue.submit([enc.finish()]);
        self.pos += 1;
        gpu.map_read(&self.readback)
    }

    /// owlore_core::generate::generate on the GPU: up to `max` tokens after `prompt`, from position 0.
    pub fn generate(&mut self, prompt: &[u32], max: usize, s: &Sampler, seed: u64, stop: &[u32], mut on_token: impl FnMut(u32) -> bool) -> Vec<u32> {
        self.truncate(0); let mut rng = Rng::new(seed);
        let mut lg = vec![]; for &t in prompt { lg = self.step(t) }
        let mut seen = prompt.to_vec(); let mut out = vec![];
        if lg.is_empty() { return out }
        for _ in 0..max {
            let t = s.pick(&mut lg, &seen, &mut rng);
            if stop.contains(&t) { break }
            out.push(t); seen.push(t);
            if !on_token(t) || self.pos >= CTX { break }
            lg = self.step(t);
        }
        out
    }
}
