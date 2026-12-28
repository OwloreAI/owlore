//! Browser build of the Owlore engine: a small C ABI around owlore-core, driven from a Web Worker.
//! Strings go in as (pointer, length) pairs of UTF-8 written into memory from `alloc`; text and JSON results
//! come back in `out_ptr`/`out_len`; a call that fails returns -1 and leaves its message at `err_ptr`/`err_len`.
use owlore_core::{chat::ChatTemplate, data, export, generate::{Rng, Sampler}, gguf, lesson::{self, Lessons, Rehearsal}, model::{Kv, TARGETS}, st::StFile, train::{self, AdamW, Ex, Grads, Lora}, trick::Trick, xarchive, Cfg, Model, Res, Tokenizer};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

struct Gen { merged: Option<Model>, kv: Kv, lg: Vec<f32>, seen: Vec<u32>, out: Vec<u32>, sent: usize, rng: Rng }
struct Text { s: String, jsonl: bool, per_line: bool, val: f32, t: usize, train: Vec<Ex>, held: Vec<Ex> }
struct State {
    m: Model, tok: Tokenizer, tpl: Option<ChatTemplate>, tc: Value, stops: Vec<u32>, text: Option<Text>,
    lora: Option<Lora>, full: bool, g: Option<Grads>, opt: AdamW, rng: Rng, snap: Option<(Option<Lora>, Option<Model>)>,
    taught: Vec<Value>, lessons: Option<Lessons>, day: Option<Rehearsal>, gens: HashMap<i32, Gen>, out: Vec<u8>, moved: Vec<f32>, trick: Option<Trick>,
}
static mut S: Option<State> = None;
static mut ERR: String = String::new();
#[allow(static_mut_refs)] fn st() -> &'static mut State { unsafe { S.as_mut().expect("load a model first") } }
#[allow(static_mut_refs)] fn fail(e: String) -> i32 { unsafe { ERR = e } -1 }
fn text(p: *const u8, n: usize) -> String { if n == 0 { return String::new() } String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(p, n) }).into_owned() }
fn out(s: impl Into<Vec<u8>>) -> i32 { let s2 = st(); s2.out = s.into(); s2.out.len() as i32 }
fn res(r: Res<i32>) -> i32 { r.unwrap_or_else(fail) }

#[no_mangle] pub extern "C" fn alloc(n: usize) -> *mut u8 { let mut v = Vec::<u8>::with_capacity(n.max(1)); let p = v.as_mut_ptr(); std::mem::forget(v); p }
#[no_mangle] pub extern "C" fn dealloc(p: *mut u8, n: usize) { unsafe { drop(Vec::from_raw_parts(p, 0, n.max(1))) } }
#[allow(static_mut_refs)] #[no_mangle] pub extern "C" fn err_ptr() -> *const u8 { unsafe { ERR.as_ptr() } }
#[allow(static_mut_refs)] #[no_mangle] pub extern "C" fn err_len() -> usize { unsafe { ERR.len() } }
#[no_mangle] pub extern "C" fn out_ptr() -> *const u8 { st().out.as_ptr() }
#[no_mangle] pub extern "C" fn out_len() -> usize { st().out.len() }

/// config.json, tokenizer.json, model.safetensors. The weights buffer (from `alloc`, `wn` bytes) is taken over
/// and freed here, so a model is never held twice; do not `dealloc` it afterwards.
#[no_mangle] pub extern "C" fn load(cp: *const u8, cn: usize, tp: *const u8, tn: usize, wp: *mut u8, wn: usize) -> i32 {
    res((|| {
        let cfg = Cfg::from_json(&text(cp, cn))?; let tok = Tokenizer::from_json(&text(tp, tn))?;
        let w = unsafe { Vec::from_raw_parts(wp, wn, wn.max(1)) };
        let m = Model::load(cfg, &[StFile::from_bytes(w)?])?; let stops = m.cfg.eos.clone();
        unsafe { S = Some(State { m, tok, tpl: None, tc: Value::Null, stops, text: None, lora: None, full: false, g: None, opt: AdamW::new(0.0), rng: Rng::new(1), snap: None, taught: vec![], lessons: None, day: None, gens: HashMap::new(), out: vec![], moved: vec![], trick: None }) }
        Ok(0)
    })())
}
#[no_mangle] pub extern "C" fn n_params() -> f64 { st().m.tensors().iter().map(|t| t.2.len()).sum::<usize>() as f64 }
#[no_mangle] pub extern "C" fn n_trainable() -> f64 { let s = st(); match &s.lora { Some(l) => l.tensors(&s.m).iter().map(|t| t.2.len()).sum::<usize>() as f64, None => n_params() } }
/// Threads: this build runs on the worker's own thread, so a helper has nothing to do and returns at once.
#[no_mangle] pub extern "C" fn worker_loop() {}
#[no_mangle] pub extern "C" fn seal_pool() {}
/// How many helper threads are ready: none in this build.
#[no_mangle] pub extern "C" fn helpers() -> i32 { 0 }

/// The model's chat template (tokenizer_config.json's chat_template, bos_token, eos_token). 0 on success.
#[no_mangle] pub extern "C" fn set_template(sp: *const u8, sn: usize, bp: *const u8, bn: usize, ep: *const u8, en: usize) -> i32 {
    res((|| {
        let (src, bos, eos) = (text(sp, sn), text(bp, bn), text(ep, en)); let s = st();
        let mut vars = Map::new(); vars.insert("bos_token".into(), json!(bos)); vars.insert("eos_token".into(), json!(eos));
        s.tpl = Some(ChatTemplate::new(&src, vars)?); s.tc = json!({"chat_template": src, "bos_token": bos, "eos_token": eos});
        if let Some(id) = s.tok.token_id(&eos) { if !s.stops.contains(&id) { s.stops.push(id) } }
        for m in ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>"] { if let Some(id) = s.tok.token_id(m).filter(|&i| s.tok.is_added(i)) { if !s.stops.contains(&id) { s.stops.push(id) } } }
        Ok(0)
    })())
}
/// Render a JSON list of messages with the chat template, opening the assistant's turn. Text in out_ptr/out_len.
#[no_mangle] pub extern "C" fn chat_prompt(p: *const u8, n: usize) -> i32 {
    res((|| { let msgs: Value = serde_json::from_str(&text(p, n)).map_err(|e| e.to_string())?; let r = st().tpl.as_ref().ok_or("no chat template")?.render(&msgs, None, true)?; Ok(out(r)) })())
}
/// True (1) if the text is conversations in the chat format: JSON lines with a "messages" list.
#[no_mangle] pub extern "C" fn is_chat(p: *const u8, n: usize) -> i32 { is_chat_jsonl(&text(p, n)) as i32 }
fn is_chat_jsonl(t: &str) -> bool { let mut l = t.lines().filter(|l| !l.trim().is_empty()).peekable(); l.peek().is_some() && l.all(|l| serde_json::from_str::<Value>(l).is_ok_and(|v| v["messages"].is_array())) }

fn set(s: String, jsonl: bool, per_line: bool, val: f32) -> Res<i32> {
    let st = st(); st.text = Some(Text { s, jsonl, per_line, val, t: 0, train: vec![], held: vec![] }); windows(st, 256)?;
    Ok(st.text.as_ref().unwrap().train.iter().map(|e| e.0.len()).sum::<usize>() as i32)
}
/// The examples cut at `t` tokens (cut again only when `t` changes); the last `val` share is held out.
fn windows(s: &mut State, t: usize) -> Res<()> {
    let x = s.text.as_mut().ok_or("give it text first")?; if x.t == t { return Ok(()) }
    let mut ex = data::from_text(&x.s, "text", x.jsonl, &s.tok, s.tpl.as_ref(), s.m.cfg.eos.first().cloned(), x.per_line, t)?;
    if ex.is_empty() { return Err("nothing to learn in this text".into()) }
    let n_held = if ex.len() >= 5 { ((ex.len() as f32 * x.val).round() as usize).max(1) } else { 0 };
    x.held = ex.split_off(ex.len() - n_held); x.train = ex; x.t = t; Ok(())
}
/// Conversations, one JSON {"messages": [...]} per line; the loss counts the assistant's turns only.
/// Returns the number of training tokens, or -1.
#[no_mangle] pub extern "C" fn set_chat(p: *const u8, n: usize, val: f32) -> i32 { res(set(text(p, n), true, false, val)) }
/// Plain text (blank-line documents, or one per line); the last `val` share is held out. Returns the training tokens.
#[no_mangle] pub extern "C" fn set_text(p: *const u8, n: usize, per_line: i32, val: f32) -> i32 { res(set(text(p, n), false, per_line != 0, val)) }

/// The posts inside the .zip archive X gives you, one per line in out_ptr/out_len, to go on to `set_text`.
#[no_mangle] pub extern "C" fn read_archive(p: *const u8, n: usize) -> i32 {
    res((|| { let z = unsafe { std::slice::from_raw_parts(p, n) }; Ok(out(xarchive::posts(&xarchive::unzip(std::io::Cursor::new(z), "archive")?)?.join("\n"))) })())
}

/// Attach a fresh LoRA adapter (or train every weight with r = 0).
#[no_mangle] pub extern "C" fn init_training(r: i32, alpha: f32, seed: u32) {
    let s = st(); s.full = r <= 0; s.lora = (r > 0).then(|| Lora::new(&s.m, r as usize, alpha, &[true; TARGETS.len()], seed as u64));
    s.g = Some(Grads::new(&s.m, s.lora.as_ref())); s.opt = AdamW::new(0.0); s.rng = Rng::new(seed as u64);
}
/// Held-out loss over windows of `t` tokens; base = 1 leaves the adapter out.
#[no_mangle] pub extern "C" fn eval(base: i32, t: i32) -> f32 {
    let s = st(); if windows(s, t.max(2) as usize).is_err() { return f32::NAN }
    let x = s.text.as_ref().unwrap(); let d = if x.held.is_empty() { &x.train } else { &x.held };
    train::eval_loss(&s.m, if base != 0 { None } else { s.lora.as_ref() }, d).unwrap_or(f32::NAN)
}
/// One step on `b` random examples of `t` tokens, gradients clipped at 1. Returns the step's loss.
#[no_mangle] pub extern "C" fn train_step(lr: f32, b: i32, t: i32) -> f32 {
    let s = st(); if windows(s, t.max(2) as usize).is_err() || s.g.is_none() { return f32::NAN }
    let b = b.max(1) as usize; let (x, g) = (s.text.as_ref().unwrap(), s.g.as_mut().unwrap()); let mut sum = 0.0;
    for _ in 0..b {
        let (ids, mask) = &x.train[(s.rng.uniform() * x.train.len() as f64) as usize % x.train.len()];
        match train::loss(&s.m, s.lora.as_ref(), ids, mask, Some(g), 1.0 / b as f32, false) { Ok(l) => sum += l, Err(_) => return f32::NAN }
    }
    let n = g.norm(); let k = if n > 1.0 { 1.0 / n } else { 1.0 };
    match s.lora.as_mut() { Some(l) => s.opt.step(l.tensors_mut(), g.list(), lr, k), None => s.opt.step(s.m.tensors_mut(), g.list(), lr, k) }
    g.zero(); s.gens.clear(); sum / b as f32
}

/// Corrected answers: one {"chat": id, "messages": [...]} per line, "weight": 0 on answers that are only context.
/// What was taught before stays on the list, and the adapter goes on from where it is (a new one gets rank `r`).
/// Returns the number of answers to learn, or -1.
#[no_mangle] pub extern "C" fn teach(p: *const u8, n: usize, seq: i32, r: i32) -> i32 {
    res((|| {
        let s = st(); let now: Vec<Value> = text(p, n).lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
        let before = s.taught.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n");
        let rows = lesson::rows(&before, &now); let tpl = s.tpl.as_ref().ok_or("This model only continues text. Pick an Instruct model to teach it answers")?;
        let ls = Lessons::new(&s.tok, tpl, &rows, seq.max(16) as usize)?;
        if s.lora.is_none() { let r = r.max(1) as usize; s.lora = Some(Lora::new(&s.m, r, 2.0 * r as f32, &[true; TARGETS.len()], 0)) }
        s.day = Some(Rehearsal::start(&s.tok, tpl, ls.rehearsal_len())?); s.g = Some(Grads::new(&s.m, s.lora.as_ref())); s.opt = AdamW::new(0.0);
        let k = ls.n() as i32; s.lessons = Some(ls); s.taught = rows; s.gens.clear(); Ok(k)
    })())
}
/// Before the first step the model goes over everyday conversations, two per call. Returns how many are left.
#[no_mangle] pub extern "C" fn teach_read() -> i32 { let s = st(); let d = s.day.as_mut().unwrap(); d.read_next(&s.m, s.lora.as_ref()); d.read_next(&s.m, s.lora.as_ref()) as i32 }
/// Loss on the answer it knows least.
#[no_mangle] pub extern "C" fn teach_worst() -> f32 { let s = st(); s.lessons.as_mut().unwrap().measure(&s.m, s.lora.as_ref().unwrap()).unwrap_or(f32::NAN) }
/// 1 once every answer is known.
#[no_mangle] pub extern "C" fn teach_known() -> i32 { st().lessons.as_ref().unwrap().known() as i32 }
#[no_mangle] pub extern "C" fn teach_steps() -> i32 { st().lessons.as_ref().unwrap().steps() as i32 }
/// Step number `i` (from 0) of the lesson; returns its loss. `lr` 0 picks the rate lessons use for this model's size.
#[no_mangle] pub extern "C" fn teach_step(i: i32, lr: f32) -> f32 {
    let s = st(); let lr = if lr > 0.0 { lr } else { lesson::rate(&s.m) }; s.gens.clear();
    s.lessons.as_mut().unwrap().step(&s.m, s.lora.as_mut().unwrap(), s.day.as_ref().unwrap(), s.g.as_mut().unwrap(), &mut s.opt, i.max(0) as usize, lr).unwrap_or(f32::NAN)
}
/// How far the adapter moved the weight matrices, as `n` equal blocks in model order (layer by layer, 7 matrices each).
#[no_mangle] pub extern "C" fn moved(n: i32) -> *const f32 {
    let s = st(); let v = s.lora.as_ref().map(lesson::moved).unwrap_or_default(); let n = n.max(1) as usize;
    s.moved = (0..n).map(|i| { let (a, b) = (i * v.len() / n, ((i + 1) * v.len() / n).max(i * v.len() / n + 1).min(v.len())); if a >= v.len() { 0.0 } else { v[a..b].iter().sum::<f32>() / (b - a) as f32 } }).collect();
    s.moved.as_ptr()
}
/// Keep a copy of the trainable weights (best so far); `restore` puts it back.
#[no_mangle] pub extern "C" fn snapshot() { let s = st(); s.snap = Some((s.lora.clone(), s.full.then(|| s.m.clone()))) }
#[no_mangle] pub extern "C" fn restore() { let s = st(); if let Some((l, m)) = s.snap.take() { s.lora = l; if let Some(m) = m { s.m = m } s.gens.clear() } }

/// The model to generate with: the base, or a copy with the adapter folded in.
fn model_for(s: &State, lora: bool) -> Option<Model> {
    // shortcut: a copy per generation with the adapter folded in; run LoRA inside the forward pass if browser models get large
    s.lora.as_ref().filter(|_| lora).map(|l| { let mut m = s.m.clone(); l.merge_into(&mut m); m })
}
/// Start generating in `slot` after the text (a rendered chat prompt, or plain text). Returns the prompt's token count.
#[no_mangle] pub extern "C" fn gen_start(slot: i32, p: *const u8, n: usize, lora: i32, seed: u32) -> i32 {
    res((|| {
        let s = st(); let t = text(p, n); let ids = s.tok.encode(&t, s.tpl.is_none())?; if ids.is_empty() { return Err("empty prompt".into()) }
        let merged = model_for(s, lora != 0); let m = merged.as_ref().unwrap_or(&s.m); let mut kv = Kv::new(m);
        let lg = train::prefill(m, &ids, &mut kv); let k = ids.len() as i32;
        s.gens.insert(slot, Gen { merged, kv, lg, seen: ids, out: vec![], sent: 0, rng: Rng::new(seed as u64) }); Ok(k)
    })())
}
/// Sample one token; the newly decoded text is in out_ptr/out_len. Returns the token, or -1 at the end of the text
/// (or when `cont` is 0, which ends the slot).
#[no_mangle] pub extern "C" fn gen_next(slot: i32, temp: f32, top_p: f32, cont: i32) -> i32 {
    let s = st(); if cont == 0 { s.gens.remove(&slot); return -1 }
    let Some(g) = s.gens.get_mut(&slot) else { return -1 };
    let sm = Sampler { temperature: temp, top_k: 0, top_p, repeat_penalty: 1.0 }; let t = sm.pick(&mut g.lg, &g.seen, &mut g.rng);
    if s.stops.contains(&t) { s.gens.remove(&slot); return -1 }
    g.out.push(t); g.seen.push(t); let txt = s.tok.decode(&g.out); let safe = txt.trim_end_matches('\u{FFFD}').len();
    let new = if safe > g.sent { txt[g.sent..safe].to_string() } else { String::new() }; g.sent = g.sent.max(safe);
    let m = g.merged.as_ref().unwrap_or(&s.m); g.lg = m.step(t, &mut g.kv); s.out = new.into_bytes(); t as i32
}

/// PEFT adapter files as one JSON {config, safetensors_base64} in out_ptr/out_len, for download.
#[no_mangle] pub extern "C" fn adapter_json() -> i32 {
    res((|| { let s = st(); let l = s.lora.as_ref().ok_or("no adapter trained yet")?; let (b, c) = export::adapter_files(&s.m, l, "owlore-browser"); Ok(out(json!({"config": c, "safetensors_base64": base64(&b)}).to_string())) })())
}
/// The model as one GGUF file (adapter folded in when `lora`; f16 = 1 for 16-bit matrices, else 8-bit) in out_ptr/out_len.
#[no_mangle] pub extern "C" fn export_gguf(np: *const u8, nn: usize, f16: i32, lora: i32) -> i32 {
    res((|| {
        let s = st(); let merged = model_for(s, lora != 0); let mut b = vec![];
        gguf::write_to(&mut b, merged.as_ref().unwrap_or(&s.m), &s.tok, &s.tc, s.tc["chat_template"].as_str().map(String::from), if f16 != 0 { gguf::GFmt::F16 } else { gguf::GFmt::Q8 }, &text(np, nn))?;
        Ok(out(b))
    })())
}
/// Tokens of a text as JSON [{"id": .., "t": ".."}].
#[no_mangle] pub extern "C" fn tokenize(p: *const u8, n: usize) -> i32 {
    res((|| { let s = st(); let ids = s.tok.encode(&text(p, n), false)?; let v: Vec<Value> = ids.iter().map(|&i| json!({"id": i, "t": s.tok.decode(&[i])})).collect(); Ok(out(Value::Array(v).to_string())) })())
}
/// The `k` most likely next tokens after a text, as JSON [{"t": "..", "p": 0.12}].
#[no_mangle] pub extern "C" fn next_top(p: *const u8, n: usize, lora: i32, k: i32) -> i32 {
    res((|| {
        let s = st(); let ids = s.tok.encode(&text(p, n), true)?; if ids.is_empty() { return Err("empty text".into()) }
        let merged = model_for(s, lora != 0); let m = merged.as_ref().unwrap_or(&s.m); let lg = train::prefill(m, &ids, &mut Kv::new(m));
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let z: f64 = lg.iter().map(|x| ((x - mx) as f64).exp()).sum();
        let v: Vec<Value> = train::likeliest(&lg, k.max(1) as usize).iter().map(|(t, _)| json!({"t": s.tok.decode(&[*t]), "p": ((lg[*t as usize] - mx) as f64).exp() / z})).collect();
        Ok(out(Value::Array(v).to_string()))
    })())
}

fn base64(b: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; let mut s = String::with_capacity(b.len() / 3 * 4 + 4);
    for c in b.chunks(3) { let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32; for i in 0..4 { s.push(if i <= c.len() { A[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' }) } }
    s
}

#[cfg(test)]
mod tests {
    #[test] fn base64_matches_the_standard() { assert_eq!(super::base64(b"Man"), "TWFu"); assert_eq!(super::base64(b"Ma"), "TWE="); assert_eq!(super::base64(b"M"), "TQ=="); assert_eq!(super::base64(b""), "") }
}

/// A yes-or-no trick: a JSON list of [text, true or false], learned by the last `last` layers. Returns how many steps it
/// takes, or -1. What the model learned before this way is forgotten.
#[no_mangle] pub extern "C" fn trick_begin(p: *const u8, n: usize, last: i32) -> i32 {
    res((|| {
        let rows: Vec<Value> = serde_json::from_str(&text(p, n)).map_err(|e| e.to_string())?; let rows: Vec<(String, bool)> = rows.iter().map(|r| Some((r[0].as_str()?.to_string(), r[1].as_bool()?))).collect::<Option<_>>().ok_or("each answer is [text, true or false]")?;
        let s = st(); if s.trick.is_none() { s.trick = Some(Trick::new(&s.m, &s.tok, last.max(1) as usize)?) }
        let t = s.trick.as_mut().unwrap(); t.begin(&s.m, &s.tok, &rows)?; Ok(if rows.is_empty() { 0 } else { t.steps as i32 })
    })())
}
/// One step over all the answers; returns how far the model was from them.
#[no_mangle] pub extern "C" fn trick_step() -> f32 { st().trick.as_mut().map_or(f32::NAN, |t| t.step()) }
/// How sure the model is that the answer is yes, from 0 to 1 (NaN when it cannot say).
#[no_mangle] pub extern "C" fn trick_answer(p: *const u8, n: usize) -> f32 { let s = st(); s.trick.as_ref().and_then(|t| t.answer(&s.m, &s.tok, &text(p, n)).ok()).unwrap_or(f32::NAN) }
/// How far each of n equal blocks of the weights that learn has moved.
#[no_mangle] pub extern "C" fn trick_moved(n: i32) -> *const f32 { let s = st(); s.moved = s.trick.as_mut().map_or(vec![], |t| t.moved(n.max(1) as usize)); s.moved.as_ptr() }
