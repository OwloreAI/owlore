//! safetensors files, memory-mapped; tensors are converted to f32 when asked for.
use crate::Res;
use serde_json::Value;
use std::{collections::HashMap, path::Path};

/// The file's bytes: mapped from disk natively, held in memory in a browser (which has no files to map).
enum Bytes { #[cfg(not(target_arch = "wasm32"))] Map(memmap2::Mmap), Own(Vec<u8>) }
impl std::ops::Deref for Bytes { type Target = [u8]; fn deref(&self) -> &[u8] { match self { #[cfg(not(target_arch = "wasm32"))] Bytes::Map(m) => m, Bytes::Own(v) => v } } }

/// A weights file: safetensors, or a GGUF file read under Hugging Face's names. `heads` lists the query and key
/// matrices whose rows llama.cpp reordered, with their head count, so `get` can put them back.
pub struct StFile { map: Bytes, start: usize, tensors: HashMap<String, (String, Vec<usize>, usize, usize)>, heads: HashMap<String, usize> }

impl StFile {
    pub fn open(p: &Path) -> Res<StFile> {
        #[cfg(not(target_arch = "wasm32"))] {
            let f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
            // SAFETY: the file is only read, and nothing here writes to it while it is mapped.
            let map = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| format!("{}: {e}", p.display()))?;
            Self::parse(Bytes::Map(map), &p.display().to_string())
        }
        #[cfg(target_arch = "wasm32")] { Self::parse(Bytes::Own(std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?), &p.display().to_string()) }
    }
    /// A safetensors file already in memory (a browser hands the bytes over).
    pub fn from_bytes(b: Vec<u8>) -> Res<StFile> { Self::parse(Bytes::Own(b), "safetensors") }
    fn parse(map: Bytes, name: &str) -> Res<StFile> {
        if map.starts_with(b"GGUF") { return gguf_open(map).map_err(|e| format!("{name}: {e}")) }
        struct P<'a>(&'a str); impl P<'_> { fn display(&self) -> &str { self.0 } } let p = P(name);
        if map.len() < 8 { return Err(format!("{}: too small for safetensors", p.display())) }
        let n = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
        if 8 + n > map.len() { return Err(format!("{}: bad header length", p.display())) }
        let h: Value = serde_json::from_slice(&map[8..8 + n]).map_err(|e| format!("{}: header: {e}", p.display()))?;
        let mut tensors = HashMap::new();
        for (k, v) in h.as_object().ok_or("safetensors header is not an object")? {
            if k == "__metadata__" { continue }
            let shape = v["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default();
            let off = v["data_offsets"].as_array().ok_or(format!("{k}: no data_offsets"))?;
            let (s, e) = (off[0].as_u64().unwrap_or(0) as usize, off[1].as_u64().unwrap_or(0) as usize);
            if s > e || 8 + n + e > map.len() { return Err(format!("{k}: offsets out of bounds")) }
            tensors.insert(k.clone(), (v["dtype"].as_str().unwrap_or("").to_string(), shape, s, e));
        }
        Ok(StFile { map, start: 8 + n, tensors, heads: HashMap::new() })
    }
    pub fn has(&self, name: &str) -> bool { self.tensors.contains_key(name) }
    /// How many numbers the file holds, over all its tensors.
    pub fn numel(&self) -> usize { self.tensors.values().map(|t| t.1.iter().product::<usize>()).sum() }
    /// Every tensor as (name, shape, how it is stored), in the order of the file.
    pub fn list(&self) -> Vec<(String, Vec<usize>, String)> { let mut v: Vec<_> = self.tensors.iter().collect(); v.sort_by_key(|t| (t.1 .2, t.0.clone())); v.into_iter().map(|(n, t)| (n.clone(), t.1.clone(), t.0.clone())).collect() }
    pub fn get(&self, name: &str) -> Res<(Vec<f32>, Vec<usize>)> {
        let (dt, shape, s, e) = self.tensors.get(name).ok_or(format!("{name}: not in file"))?;
        let b = &self.map[self.start + s..self.start + e];
        let h = |c: &[u8]| u16::from_le_bytes([c[0], c[1]]);
        let v = match dt.as_str() {
            "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((h(c) as u32) << 16)).collect(),
            "F16" => b.chunks_exact(2).map(|c| f16(h(c))).collect(),
            d => unpack(d, b).ok_or(format!("{name}: dtype {d} not supported"))?,
        };
        if let Some(&heads) = self.heads.get(name) { return Ok((unpermute(&v, heads, shape[1]), shape.clone())) }
        Ok((v, shape.clone()))
    }
}

pub fn f16(h: u16) -> f32 {
    let (s, e, m) = (((h >> 15) as u32) << 31, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    let bits = match (e, m) {
        (0, 0) => s,
        (0, _) => { let x = m as f32 * 2f32.powi(-24); return if s != 0 { -x } else { x } }
        (31, _) => s | 0x7f80_0000 | (m << 13),
        _ => s | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// Small models whose weights are also published in 4 bits, a third of the download: the model, then where its file
/// is, pinned to one version. They answer and learn like the full ones, a little less exact.
const LIGHT: [(&str, &str); 4] = [
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "bartowski/SmolLM2-360M-Instruct-GGUF/resolve/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec/SmolLM2-360M-Instruct-Q4_0.gguf"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/41ba88dbac95fed2528c92514c131d73eb5a174b/Qwen2.5-0.5B-Instruct-Q4_0.gguf"),
    ("Qwen/Qwen3-0.6B", "unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_0.gguf"),
];
/// Where the light weights of a model are, unless OWLORE_FULL asks for the full ones.
pub fn light(repo: &str) -> Option<&'static str> { if std::env::var_os("OWLORE_FULL").is_some() { return None } LIGHT.iter().find(|l| l.0 == repo).map(|l| l.1) }

/// The weight files of a folder, following `model.safetensors.index.json` when the model is sharded.
pub fn open_dir(dir: &Path) -> Res<Vec<StFile>> {
    let idx = dir.join("model.safetensors.index.json");
    let names: Vec<String> = if idx.exists() {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&idx).map_err(|e| e.to_string())?).map_err(|e| format!("index: {e}"))?;
        let mut f: Vec<String> = v["weight_map"].as_object().ok_or("index: no weight_map")?.values().filter_map(|x| x.as_str().map(String::from)).collect();
        f.sort(); f.dedup(); f
    } else if dir.join("model.safetensors").exists() { vec!["model.safetensors".into()] } else {
        // a folder with config.json and tokenizer.json beside a llama.cpp GGUF file
        let g = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).find(|f| f.ends_with(".gguf"));
        vec![g.unwrap_or("model.safetensors".into())]
    };
    names.iter().map(|f| StFile::open(&dir.join(f))).collect()
}

/// The weights of a GGUF file under the names Hugging Face gives them, so the engine reads them like safetensors
/// (a model in 4 bits is a third of the download). Llama, Qwen2 and Qwen3 files; config and tokenizer still come from JSON.
fn gguf_open(map: Bytes) -> Res<StFile> {
    struct R<'a> { b: &'a [u8], p: usize }
    impl R<'_> {
        fn take(&mut self, n: usize) -> Res<&[u8]> { let e = self.p.checked_add(n).filter(|e| *e <= self.b.len()).ok_or("GGUF: the file is cut short")?; let v = &self.b[self.p..e]; self.p = e; Ok(v) }
        fn u32(&mut self) -> Res<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
        fn u64(&mut self) -> Res<usize> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()) as usize) }
        fn str(&mut self) -> Res<String> { let n = self.u64()?; Ok(String::from_utf8_lossy(self.take(n)?).into_owned()) }
        /// A header value: numbers and text are kept, lists are passed over.
        fn val(&mut self, t: u32) -> Res<Option<String>> {
            Ok(match t {
                0 | 1 | 7 => Some(self.take(1)?[0].to_string()), 2 | 3 => Some(u16::from_le_bytes(self.take(2)?.try_into().unwrap()).to_string()), 4 | 5 => Some(self.u32()?.to_string()), 6 => Some(f32::from_bits(self.u32()?).to_string()),
                8 => Some(self.str()?), 10 | 11 => Some(self.u64()?.to_string()), 12 => { self.take(8)?; None }
                9 => { let (e, n) = (self.u32()?, self.u64()?); for _ in 0..n { self.val(e)?; } None } _ => return Err(format!("GGUF: unknown value type {t}")),
            })
        }
    }
    let mut r = R { b: &map, p: 4 }; let ver = r.u32()?; if !(2..=3).contains(&ver) { return Err(format!("GGUF version {ver} is not supported")) }
    let (nt, nk) = (r.u64()?, r.u64()?); let mut kv = HashMap::new();
    for _ in 0..nk { let k = r.str()?; let t = r.u32()?; if let Some(v) = r.val(t)? { kv.insert(k, v); } }
    let arch = kv.get("general.architecture").cloned().unwrap_or_default();
    if !matches!(arch.as_str(), "llama" | "qwen2" | "qwen3") { return Err(format!("GGUF files of the {arch} family are not supported yet")) }
    let num = |k: &str| kv.get(&format!("{arch}.{k}")).and_then(|v| v.parse::<usize>().ok());
    let n_heads = num("attention.head_count").ok_or("GGUF: no head count")?; let kv_heads = num("attention.head_count_kv").unwrap_or(n_heads);
    let (mut tensors, mut heads) = (HashMap::new(), HashMap::new()); let mut list = vec![];
    // llama-quantize pads every shape to 4 dimensions with 1s, which the trailing pops drop
    for _ in 0..nt { let n = r.str()?; let d = r.u32()? as usize; if d > 4 { return Err(format!("{n}: {d} dimensions")) } let mut sh = vec![]; for _ in 0..d { sh.push(r.u64()?) } while sh.len() > 1 && sh.last() == Some(&1) { sh.pop(); } sh.reverse(); let ty = r.u32()?; list.push((n, sh, ty, r.u64()?)) }
    let al = kv.get("general.alignment").and_then(|a| a.parse().ok()).unwrap_or(32usize).max(1); let start = r.p.div_ceil(al) * al;
    for (n, sh, ty, off) in list {
        let count = sh.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).ok_or("GGUF: a tensor is too large")?;
        let (dt, len) = match ty { 0 => ("F32", count * 4), 1 => ("F16", count * 2), 30 => ("BF16", count * 2), 14 if sh.last().is_some_and(|n| n % 256 == 0) => ("Q6_K", count / 256 * 210), 2 => ("Q4_0", count / 32 * 18), 3 => ("Q4_1", count / 32 * 20), 6 => ("Q5_0", count / 32 * 22), 7 => ("Q5_1", count / 32 * 24), 8 => ("Q8_0", count / 32 * 34),
            t => return Err(format!("{n}: weight format type {t} is not supported (F32, F16, BF16, Q8_0, Q6_K, Q5_0, Q5_1, Q4_0 and Q4_1 are)")) };
        if start + off + len > map.len() { return Err(format!("{n}: offsets out of bounds")) }
        let hf = match n.as_str() {
            "token_embd.weight" => "model.embed_tokens.weight".to_string(), "output_norm.weight" => "model.norm.weight".into(), "output.weight" => "lm_head.weight".into(), "rope_freqs.weight" => continue,
            _ => {
                let mut p = n.splitn(3, '.'); let (Some("blk"), Some(i), Some(rest)) = (p.next(), p.next(), p.next()) else { return Err(format!("GGUF: unknown tensor {n}")) };
                let (part, end) = rest.rsplit_once('.').unwrap_or((rest, "weight"));
                let part = match part { "attn_norm" => "input_layernorm", "ffn_norm" => "post_attention_layernorm", "attn_q" => "self_attn.q_proj", "attn_k" => "self_attn.k_proj", "attn_v" => "self_attn.v_proj", "attn_output" => "self_attn.o_proj",
                    "attn_q_norm" => "self_attn.q_norm", "attn_k_norm" => "self_attn.k_norm", "ffn_gate" => "mlp.gate_proj", "ffn_up" => "mlp.up_proj", "ffn_down" => "mlp.down_proj", p => return Err(format!("GGUF: unknown tensor {p}")) };
                format!("model.layers.{i}.{part}.{end}")
            }
        };
        // llama.cpp stores the rows of these two in another order, for the way it turns the positions
        if arch == "llama" && hf.ends_with("q_proj.weight") { heads.insert(hf.clone(), n_heads); }
        if arch == "llama" && hf.ends_with("k_proj.weight") { heads.insert(hf.clone(), kv_heads); }
        tensors.insert(hf, (dt.to_string(), sh, off, off + len));
    }
    Ok(StFile { map, start, tensors, heads })
}

/// Blocks of 32 weights back to f32. `None` for a format that is not one of these.
fn unpack(dt: &str, b: &[u8]) -> Option<Vec<f32>> {
    let f = |c: &[u8]| f16(u16::from_le_bytes([c[0], c[1]])); let mut o = Vec::with_capacity(b.len() * 2);
    let nib = |c: &[u8], i: usize| if i < 16 { c[i] & 15 } else { c[i - 16] >> 4 }; let hi = |c: &[u8], i: usize| (c[i / 8] >> (i % 8) & 1) << 4;
    match dt {
        "Q8_0" => for c in b.chunks_exact(34) { let d = f(c); o.extend(c[2..].iter().map(|x| *x as i8 as f32 * d)) },
        "Q4_0" => for c in b.chunks_exact(18) { let d = f(c); o.extend((0..32).map(|i| (nib(&c[2..], i) as f32 - 8.0) * d)) },
        "Q4_1" => for c in b.chunks_exact(20) { let (d, m) = (f(c), f(&c[2..])); o.extend((0..32).map(|i| nib(&c[4..], i) as f32 * d + m)) },
        "Q5_0" => for c in b.chunks_exact(22) { let d = f(c); o.extend((0..32).map(|i| ((nib(&c[6..], i) | hi(&c[2..6], i)) as f32 - 16.0) * d)) },
        "Q5_1" => for c in b.chunks_exact(24) { let (d, m) = (f(c), f(&c[2..])); o.extend((0..32).map(|i| (nib(&c[8..], i) | hi(&c[4..8], i)) as f32 * d + m)) },
        // 256 weights: their low four bits, their high two, sixteen scales, one scale for all
        "Q6_K" => for c in b.chunks_exact(210) { let d = f(&c[208..]); for h in 0..2 { let (l, u, s) = (&c[h * 64..], &c[128 + h * 32..], &c[192 + h * 8..]); for p in 0..4 { for i in 0..32 { let x = l[i + (p % 2) * 32]; let q = (if p < 2 { x & 15 } else { x >> 4 }) | ((u[i] >> (2 * p)) & 3) << 4; o.push(d * s[p * 2 + i / 16] as i8 as f32 * (q as f32 - 32.0)) } } } },
        _ => return None,
    }
    Some(o)
}
/// Undo the row order llama.cpp gives the query and key matrices.
fn unpermute(w: &[f32], heads: usize, inp: usize) -> Vec<f32> {
    let hd = w.len() / inp / heads; let h2 = hd / 2; let mut o = vec![0f32; w.len()];
    for h in 0..heads { for i in 0..h2 { for j in 0..2 { let (a, b) = (h * hd + i * 2 + j, h * hd + j * h2 + i); o[b * inp..(b + 1) * inp].copy_from_slice(&w[a * inp..(a + 1) * inp]) } } }
    o
}

/// f32 to IEEE half, rounding to nearest even (what torch's .half() does).
pub fn to_f16(x: f32) -> u16 {
    let b = x.to_bits(); let s = ((b >> 16) & 0x8000) as u16; let e = ((b >> 23) & 0xff) as i32; let m = b & 0x7f_ffff;
    if e == 255 { return s | 0x7c00 | if m != 0 { 0x200 } else { 0 } }
    let e2 = e - 127 + 15;
    if e2 >= 31 { return s | 0x7c00 }
    if e2 <= 0 {
        if e2 < -10 { return s }
        let m = m | 0x80_0000; let shift = (14 - e2) as u32; let half = 1u32 << (shift - 1);
        let r = m >> shift; let rest = m & ((1 << shift) - 1);
        return s | (r + (rest > half || (rest == half && r & 1 == 1)) as u32) as u16;
    }
    let r = (m >> 13) as u16; let rest = m & 0x1fff;
    let v = ((e2 as u16) << 10) | r;
    s | (v + (rest > 0x1000 || (rest == 0x1000 && v & 1 == 1)) as u16) // a carry into the exponent is the right answer
}
pub fn to_bf16(x: f32) -> u16 { let b = x.to_bits(); if x.is_nan() { return 0x7fc0 } ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16 }

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Dt { F32, F16, BF16 }

/// Serialize tensors to safetensors.
pub fn write(tensors: &[(String, Vec<usize>, &[f32])], dt: Dt) -> Vec<u8> { let mut v = vec![]; write_to(&mut v, tensors, dt).unwrap(); v }

/// The same bytes as `write`, streamed one tensor at a time (a whole checkpoint can be larger than free RAM).
pub fn write_to(out: &mut impl std::io::Write, tensors: &[(String, Vec<usize>, &[f32])], dt: Dt) -> std::io::Result<()> {
    let es = if dt == Dt::F32 { 4 } else { 2 };
    let mut h = serde_json::Map::new(); let mut off = 0;
    for (name, shape, d) in tensors {
        let n = d.len() * es;
        h.insert(name.clone(), serde_json::json!({"dtype": format!("{dt:?}"), "shape": shape, "data_offsets": [off, off + n]})); off += n;
    }
    h.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
    let mut hs = serde_json::to_vec(&h).unwrap(); while hs.len() % 8 != 0 { hs.push(b' ') }
    out.write_all(&(hs.len() as u64).to_le_bytes())?; out.write_all(&hs)?;
    for (_, _, d) in tensors {
        let b: Vec<u8> = d.iter().flat_map(|&x| match dt { Dt::F32 => x.to_le_bytes().to_vec(), Dt::F16 => to_f16(x).to_le_bytes().to_vec(), Dt::BF16 => to_bf16(x).to_le_bytes().to_vec() }).collect();
        out.write_all(&b)?;
    }
    Ok(())
}

#[test]
fn half_rounding_and_round_trip() {
    for x in [1.0f32, -2.5, 65504.0, 1e-7, 3.14159, 0.0, 6.1e-5, 1.0009766] { assert_eq!(f16(to_f16(x)).to_bits(), f16(to_f16(f16(to_f16(x)))).to_bits()); assert!((f16(to_f16(x)) - x).abs() <= x.abs() * 1e-3 + 6e-8, "{x}") }
    assert_eq!(to_f16(1.0 + 1.0 / 2048.0), 0x3c00); // exact tie rounds to even
    assert_eq!(to_bf16(1.0), 0x3f80);
    let b = write(&[("a".into(), vec![2], &[1.0, 2.0][..])], Dt::BF16); let p = std::env::temp_dir().join("owlore_st_test.safetensors"); std::fs::write(&p, b).unwrap();
    assert_eq!(StFile::open(&p).unwrap().get("a").unwrap().0, [1.0, 2.0]);
}

/// One block of Q6_K, against the values the gguf package of llama.cpp reads in it.
#[test]
fn q6_k_reads_like_llama_cpp() {
    let mut b: Vec<u8> = (0..210u32).map(|i| ((i * 37 + 11) % 256) as u8).collect(); b[208] = 0x00; b[209] = 0x38; let y = unpack("Q6_K", &b).unwrap(); assert_eq!(y.len(), 256);
    for (i, v) in [(0usize, -715.5f32), (1, 848.0), (17, 256.0), (32, 115.5), (63, -290.0), (64, -1520.0), (95, 1488.0), (127, 750.0), (128, -175.5), (200, 544.5), (255, -30.0)] { assert_eq!(y[i], v, "weight {i}") } assert_eq!(y.iter().sum::<f32>(), 2306.0);
}

#[test]
fn f16_values() { assert_eq!(f16(0x3c00), 1.0); assert_eq!(f16(0xc000), -2.0); assert_eq!(f16(0x0001), 2f32.powi(-24)); assert_eq!(f16(0x7bff), 65504.0) }
