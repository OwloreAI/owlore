//! GGUF files for llama.cpp, Ollama and LM Studio: weights in F32, F16, Q8_0 or Q4_0, with the tokenizer and chat template.
use crate::{model::Model, st::to_f16, Res, Tokenizer};
use serde_json::Value;
use std::{fs::File, io::{BufWriter, Write}, path::Path};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum GFmt { F32, F16, Q8, Q4 }

/// Q8_0: blocks of 32, an f16 scale amax/127, then 32 signed bytes (as gguf-py quantizes).
pub fn q8_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 34);
    for b in x.chunks(32) {
        let d = b.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0; let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend(to_f16(d).to_le_bytes()); out.extend(b.iter().map(|v| (v * id).round() as i8 as u8));
    }
    out
}
/// Q4_0: blocks of 32, an f16 scale max/-8 (max = the value of largest magnitude), then 16 bytes of 4-bit values.
pub fn q4_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 18);
    for b in x.chunks(32) {
        let mx = b.iter().fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
        let d = mx / -8.0; let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        let q: Vec<u8> = b.iter().map(|v| ((v * id + 8.5).trunc() as i32).clamp(0, 15) as u8).collect();
        out.extend(to_f16(d).to_le_bytes()); out.extend((0..16).map(|j| q[j] | (q[j + 16] << 4)));
    }
    out
}

enum Kv { U32(u32), F32(f32), Bool(bool), Str(String), Strs(Vec<String>), I32s(Vec<i32>), F32s(Vec<f32>) }
fn s(w: &mut Vec<u8>, x: &str) { w.extend((x.len() as u64).to_le_bytes()); w.extend(x.as_bytes()) }
fn kv(w: &mut Vec<u8>, k: &str, v: &Kv) {
    s(w, k);
    match v {
        Kv::U32(x) => { w.extend(4u32.to_le_bytes()); w.extend(x.to_le_bytes()) }
        Kv::F32(x) => { w.extend(6u32.to_le_bytes()); w.extend(x.to_le_bytes()) }
        Kv::Bool(x) => { w.extend(7u32.to_le_bytes()); w.push(*x as u8) }
        Kv::Str(x) => { w.extend(8u32.to_le_bytes()); s(w, x) }
        Kv::Strs(a) => { w.extend(9u32.to_le_bytes()); w.extend(8u32.to_le_bytes()); w.extend((a.len() as u64).to_le_bytes()); for x in a { s(w, x) } }
        Kv::I32s(a) => { w.extend(9u32.to_le_bytes()); w.extend(5u32.to_le_bytes()); w.extend((a.len() as u64).to_le_bytes()); for x in a { w.extend(x.to_le_bytes()) } }
        Kv::F32s(a) => { w.extend(9u32.to_le_bytes()); w.extend(6u32.to_le_bytes()); w.extend((a.len() as u64).to_le_bytes()); for x in a { w.extend(x.to_le_bytes()) } }
    }
}

/// llama.cpp's tensor name for a Hugging Face one.
fn gguf_name(m: &Model, hf: &str) -> Option<String> {
    if hf == "lm_head.weight" { return Some("output.weight".into()) }
    let n = hf.strip_prefix(m.pre.as_str())?;
    if n == "embed_tokens.weight" { return Some("token_embd.weight".into()) }
    if n == "norm.weight" { return Some("output_norm.weight".into()) }
    let rest = n.strip_prefix("layers.")?; let (i, part) = rest.split_once('.')?; let (base, kind) = part.rsplit_once('.')?;
    let g = match base {
        "input_layernorm" => "attn_norm", "self_attn.q_proj" => "attn_q", "self_attn.k_proj" => "attn_k", "self_attn.v_proj" => "attn_v", "self_attn.o_proj" => "attn_output",
        "self_attn.q_norm" => "attn_q_norm", "self_attn.k_norm" => "attn_k_norm", "mlp.gate_proj" => "ffn_gate", "mlp.up_proj" => "ffn_up", "mlp.down_proj" => "ffn_down",
        "post_attention_layernorm" => if m.cfg.gemma { "post_attention_norm" } else { "ffn_norm" },
        "pre_feedforward_layernorm" => "ffn_norm", "post_feedforward_layernorm" => "post_ffw_norm", _ => return None,
    };
    Some(format!("blk.{i}.{g}.{kind}"))
}

/// Rows of each head reordered the way llama.cpp's Llama (non-NeoX) rope expects them.
fn permute(w: &[f32], heads: usize, cols: usize) -> Vec<f32> {
    let rows = w.len() / cols; let hd = rows / heads; let mut out = vec![0.0; w.len()];
    for h in 0..heads { for half in 0..2 { for i in 0..hd / 2 {
        let (from, to) = (h * hd + half * hd / 2 + i, h * hd + 2 * i + half);
        out[to * cols..(to + 1) * cols].copy_from_slice(&w[from * cols..(from + 1) * cols]);
    } } }
    out
}

/// Write `m` (a LoRA already merged in) as GGUF. `src` is the model folder, for its tokenizer_config.json.
pub fn write(m: &Model, tok: &Tokenizer, src: &Path, out: &Path, fmt: GFmt, name: &str) -> Res<()> {
    let tc: Value = std::fs::read_to_string(src.join("tokenizer_config.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(Value::Null);
    let tmpl = match std::fs::read_to_string(src.join("chat_template.jinja")) { Ok(t) => Some(t), Err(_) => tc["chat_template"].as_str().map(String::from) };
    let mut f = BufWriter::new(File::create(out).map_err(|e| format!("{}: {e}", out.display()))?);
    write_to(&mut f, m, tok, &tc, tmpl, fmt, name).and_then(|_| f.flush().map_err(|e| e.to_string())).map_err(|e| format!("{}: {e}", out.display()))
}

/// `write` into any writer, given tokenizer_config.json's contents and the chat template (a browser has no folder to read).
pub fn write_to(f: &mut impl Write, m: &Model, tok: &Tokenizer, tc: &Value, tmpl: Option<String>, fmt: GFmt, name: &str) -> Res<()> {
    let c = &m.cfg;
    let arch = match c.arch.as_str() { "llama" | "mistral" => "llama", "qwen2" => "qwen2", "qwen3" => "qwen3", a if a.starts_with("gemma3") => "gemma3", a => return Err(format!("GGUF export of {a} not supported")) };
    let tok_id = |k: &str| { let v = &tc[k]; v.as_str().or(v["content"].as_str()).and_then(|t| tok.token_id(t)) };
    let mut meta: Vec<(String, Kv)> = vec![];
    let mut put = |k: &str, v: Kv| meta.push((k.replace("{a}", arch), v));
    put("general.architecture", Kv::Str(arch.into())); put("general.name", Kv::Str(name.into()));
    put("general.file_type", Kv::U32(match fmt { GFmt::F32 => 0, GFmt::F16 => 1, GFmt::Q4 => 2, GFmt::Q8 => 7 }));
    put("general.quantization_version", Kv::U32(2));
    put("{a}.context_length", Kv::U32(c.max_pos as u32)); put("{a}.embedding_length", Kv::U32(c.dim as u32));
    put("{a}.block_count", Kv::U32(c.layers as u32)); put("{a}.feed_forward_length", Kv::U32(c.ffn as u32));
    put("{a}.attention.head_count", Kv::U32(c.heads as u32)); put("{a}.attention.head_count_kv", Kv::U32(c.kv_heads as u32));
    put("{a}.attention.key_length", Kv::U32(c.head_dim as u32)); put("{a}.attention.value_length", Kv::U32(c.head_dim as u32));
    put("{a}.rope.dimension_count", Kv::U32(c.head_dim as u32)); put("{a}.rope.freq_base", Kv::F32(c.theta));
    put("{a}.attention.layer_norm_rms_epsilon", Kv::F32(c.eps)); put("{a}.vocab_size", Kv::U32(m.vocab as u32));
    if c.window > 0 && c.windowed.iter().any(|w| *w) { put("{a}.attention.sliding_window", Kv::U32(c.window as u32)) }
    let rs = &c.rope_scaling; let rtype = rs.get("rope_type").or(rs.get("type")).and_then(|x| x.as_str()).unwrap_or("default");
    if rtype == "linear" { put("{a}.rope.scaling.type", Kv::Str("linear".into())); put("{a}.rope.scaling.factor", Kv::F32(rs["factor"].as_f64().unwrap_or(1.0) as f32)) }
    // tokenizer
    let n = m.vocab; let mut tokens = tok.inv.clone(); for i in tokens.len()..n { tokens.push(format!("[PAD{i}]")) } tokens.truncate(n);
    let byte_tok = |t: &str| t.len() == 6 && t.starts_with("<0x") && t.ends_with('>');
    let types: Vec<i32> = (0..n).map(|i| {
        let id = i as u32;
        if i >= tok.inv.len() || tok.inv[i].is_empty() { 5 } else if tok.special.contains(&id) { 3 } else if tok.is_added(id) { 4 }
        else if Some(id) == tok.unk { 2 } else if !tok.byte_level && byte_tok(&tok.inv[i]) { 6 } else { 1 }
    }).collect();
    if tok.byte_level {
        put("tokenizer.ggml.model", Kv::Str("gpt2".into())); put("tokenizer.ggml.pre", Kv::Str(tok.pre_kind.into()));
        put("tokenizer.ggml.merges", Kv::Strs(tok.merge_list.clone()));
    } else {
        // SentencePiece scores from the merge order: a piece made by an earlier merge is worth more
        let mut scores = vec![0f32; n];
        for (r, mg) in tok.merge_list.iter().enumerate() { if let Some(id) = tok.token_id(&mg.replacen(' ', "", 1)) { let sc = &mut scores[id as usize]; if *sc == 0.0 { *sc = -(r as f32) - 1.0 } } }
        put("tokenizer.ggml.model", Kv::Str("llama".into())); put("tokenizer.ggml.scores", Kv::F32s(scores));
        put("tokenizer.ggml.add_space_prefix", Kv::Bool(tok.prepend));
    }
    put("tokenizer.ggml.tokens", Kv::Strs(tokens)); put("tokenizer.ggml.token_type", Kv::I32s(types));
    if let Some(b) = tok_id("bos_token").or(tok.bos.first().cloned()) { put("tokenizer.ggml.bos_token_id", Kv::U32(b)) }
    if let Some(e) = tok_id("eos_token").or(c.eos.first().cloned()) { put("tokenizer.ggml.eos_token_id", Kv::U32(e)) }
    if let Some(u) = tok.unk { put("tokenizer.ggml.unknown_token_id", Kv::U32(u)) }
    if let Some(p) = tok_id("pad_token") { put("tokenizer.ggml.padding_token_id", Kv::U32(p)) }
    put("tokenizer.ggml.add_bos_token", Kv::Bool(!tok.bos.is_empty())); put("tokenizer.ggml.add_eos_token", Kv::Bool(false));
    if let Some(t) = tmpl { put("tokenizer.chat_template", Kv::Str(t)) }
    // tensors: type and size first (the header needs every offset), then the bytes one tensor at a time
    let tensors = m.tensors();
    let ty_of = |shape: &[usize]| -> u32 { match (shape.len(), fmt) { (1, _) | (_, GFmt::F32) => 0, (_, GFmt::Q8) if shape[shape.len() - 1] % 32 == 0 => 8, (_, GFmt::Q4) if shape[shape.len() - 1] % 32 == 0 => 2, _ => 1 } };
    let size = |ty: u32, n: usize| -> u64 { (match ty { 0 => n * 4, 1 => n * 2, 8 => n / 32 * 34, _ => n / 32 * 18 }) as u64 };
    let encode = |hf: &str, data: &[f32], ty: u32| -> Vec<u8> {
        let w = if arch == "llama" && hf.ends_with("q_proj.weight") { permute(data, c.heads, c.dim) } else if arch == "llama" && hf.ends_with("k_proj.weight") { permute(data, c.kv_heads, c.dim) } else { data.to_vec() };
        match ty { 0 => w.iter().flat_map(|x| x.to_le_bytes()).collect(), 1 => w.iter().flat_map(|x| to_f16(*x).to_le_bytes()).collect(), 8 => q8_0(&w), _ => q4_0(&w) }
    };
    let mut infos: Vec<(String, Vec<u64>, u32, u64)> = vec![];
    for (hf, shape, data) in &tensors {
        let ty = ty_of(shape);
        infos.push((gguf_name(m, hf).ok_or(format!("no GGUF name for {hf}"))?, shape.iter().rev().map(|&d| d as u64).collect(), ty, size(ty, data.len())));
    }
    let freqs: Option<Vec<f32>> = (arch == "llama" && rtype == "llama3").then(|| {
        // llama.cpp applies Llama 3's frequency scaling from this tensor: base frequency / scaled frequency
        let hd = c.head_dim; (0..hd / 2).map(|i| c.theta.powf(-2.0 * i as f32 / hd as f32) / c.inv_freq[i]).collect()
    });
    if let Some(f) = &freqs { infos.push(("rope_freqs.weight".into(), vec![f.len() as u64], 0, f.len() as u64 * 4)) }
    let mut h = Vec::new();
    h.extend(b"GGUF"); h.extend(3u32.to_le_bytes()); h.extend((infos.len() as u64).to_le_bytes()); h.extend((meta.len() as u64).to_le_bytes());
    for (k, v) in &meta { kv(&mut h, k, v) }
    let pad = |x: u64| (x + 31) / 32 * 32; let mut off = 0u64;
    for (name, dims, ty, n) in &infos {
        s(&mut h, name); h.extend((dims.len() as u32).to_le_bytes()); for d in dims { h.extend(d.to_le_bytes()) }
        h.extend(ty.to_le_bytes()); h.extend(off.to_le_bytes()); off = pad(off + n);
    }
    while h.len() % 32 != 0 { h.push(0) }
    let io = |e: std::io::Error| e.to_string();
    f.write_all(&h).map_err(io)?;
    let mut put_bytes = |b: Vec<u8>| -> Res<()> { let p = pad(b.len() as u64) as usize - b.len(); f.write_all(&b).map_err(io)?; f.write_all(&vec![0; p]).map_err(io) };
    for ((hf, _, data), (_, _, ty, n)) in tensors.iter().zip(&infos) { let b = encode(hf, data, *ty); debug_assert_eq!(b.len() as u64, *n); put_bytes(b)? }
    if let Some(fr) = freqs { put_bytes(fr.iter().flat_map(|x| x.to_le_bytes()).collect())? }
    Ok(())
}

#[test]
fn quant_blocks() {
    let x: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) * 0.1).collect();
    let q = q8_0(&x); assert_eq!(q.len(), 68);
    let d = crate::st::f16(u16::from_le_bytes([q[0], q[1]]));
    for j in 0..32 { assert!((q[2 + j] as i8 as f32 * d - x[j]).abs() <= d / 2.0 + 1e-6) }
    let q = q4_0(&x); assert_eq!(q.len(), 36);
    let d = crate::st::f16(u16::from_le_bytes([q[0], q[1]]));
    for j in 0..16 { for (k, v) in [(j, q[2 + j] & 15), (j + 16, q[2 + j] >> 4)] { assert!(((v as f32 - 8.0) * d - x[k]).abs() <= d.abs() / 2.0 + 1e-3) } }
    let p = permute(&(0..8).map(|i| i as f32).collect::<Vec<_>>(), 1, 2); assert_eq!(p, [0., 1., 4., 5., 2., 3., 6., 7.]);
}

/// What the exporter writes, the loader reads back: F32 exactly (the Llama Q/K reordering undone), Q8 within its rounding.
#[test]
fn a_written_file_reads_back() {
    let cfg = crate::Cfg::from_json(r#"{"model_type":"llama","hidden_size":64,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":4}"#).unwrap();
    let tok = Tokenizer::from_json(r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]},"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}}"#).unwrap();
    let m = Model::scratch(cfg.clone(), 3);
    for (fmt, near) in [(GFmt::F32, 0.0), (GFmt::Q8, 2e-3)] {
        let mut b = vec![]; write_to(&mut b, &m, &tok, &Value::Null, None, fmt, "t").unwrap();
        let n = Model::load(cfg.clone(), &[crate::st::StFile::from_bytes(b).unwrap()]).unwrap();
        for ((a, _, x), (_, _, y)) in m.tensors().iter().zip(n.tensors().iter()) { let gap = x.iter().zip(y.iter()).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max); assert!(gap <= near, "{fmt:?} {a}: {gap}") }
    }
    assert!(crate::st::StFile::from_bytes(b"GGUF\x03\0\0\0\x09\0\0\0\0\0\0\0\x09".to_vec()).is_err());
}
