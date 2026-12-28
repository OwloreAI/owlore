//! A loaded model with its chat template and end tokens, and generation that streams text and honors stop strings.
use owlore_core::{chat::ChatTemplate, generate::{Rng, Sampler}, model::Kv, train::{prefill, Lora}, Model, Res, Tokenizer};
use owlore_gpu::{GpuModel, WFmt, CTX};
use serde_json::Value;
use std::{path::Path, sync::Mutex, time::Instant};

/// Where the forward pass runs, with what its cache holds, so a conversation's next turn reads only what is new.
enum Back { Cpu(Model, Kv), Gpu(GpuModel) }
struct Live { back: Back, cached: Vec<u32> }
impl Live {
    fn step(&mut self, t: u32) -> Vec<f32> { self.cached.push(t); match &mut self.back { Back::Cpu(m, kv) => m.step(t, kv), Back::Gpu(g) => g.step(t) } }
    /// Logits after `prompt`, reusing the part of it the cache already holds.
    fn read(&mut self, prompt: &[u32]) -> Vec<f32> {
        let keep = self.cached.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len().saturating_sub(1));
        self.cached.truncate(keep);
        match &mut self.back { Back::Cpu(m, kv) => kv.truncate(m, keep), Back::Gpu(g) => g.truncate(keep) }
        if let Back::Cpu(m, kv) = &mut self.back {
            // the attention table of a prefill is heads x n x n floats, so very long prompts go one token at a time
            if keep == 0 && (2..=2048).contains(&prompt.len()) { self.cached = prompt.to_vec(); return prefill(m, prompt, kv) }
        }
        let mut lg = vec![]; for &t in &prompt[keep..] { lg = self.step(t) } lg
    }
}

pub struct Engine { live: Mutex<Live>, pub tok: Tokenizer, pub tpl: Option<ChatTemplate>, pub stops: Vec<u32>, pub name: String }
/// `cached` prompt tokens were read before; `read` and `write` are the seconds spent on the rest of the prompt and on the answer.
pub struct Out { pub text: String, pub tokens: usize, pub finish: &'static str, pub cached: usize, pub read: f64, pub write: f64 }

/// Fold an adapter into the weights, or take it out (by adding it with its sign turned).
// shortcut: folding in and out repeats a float rounding each time; keep an unmerged copy if answers drift after many switches
pub fn fold(l: &Lora, m: &mut Model, on: bool) {
    if on { l.merge_into(m) } else { let mut neg = l.clone(); for t in neg.tensors_mut().into_iter().skip(1).step_by(2) { for x in t.iter_mut() { *x = -*x } } neg.merge_into(m) }
}

/// Tokens that end a reply: the config's eos, generation_config's and tokenizer_config's, and the template's end-of-turn marker.
pub fn end_tokens(dir: &Path, eos: &[u32], tok: &Tokenizer) -> Vec<u32> {
    let json = |f: &str| std::fs::read_to_string(dir.join(f)).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok()).unwrap_or(Value::Null);
    let mut stops = eos.to_vec();
    let ge = json("generation_config.json")["eos_token_id"].clone();
    stops.extend(ge.as_array().cloned().unwrap_or(vec![ge]).iter().filter_map(|x| x.as_u64()).map(|x| x as u32));
    let tc = json("tokenizer_config.json");
    if let Some(id) = tc["eos_token"].as_str().or(tc["eos_token"]["content"].as_str()).and_then(|s| tok.token_id(s)) { stops.push(id) }
    // the template's end-of-turn marker is often not the configured eos
    for s in ["<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<end_of_turn>", "<|end|>"] { if let Some(id) = tok.token_id(s).filter(|&i| tok.is_added(i)) { stops.push(id) } }
    stops.sort(); stops.dedup();
    stops
}

impl Engine {
    /// A model folder, with a PEFT LoRA adapter folded in when `adapter` is given, on the GPU with `gpu`.
    pub fn load(dir: &Path, adapter: Option<&Path>, gpu: Option<WFmt>) -> Res<Engine> {
        let tok = Tokenizer::from_json(&std::fs::read_to_string(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?)?;
        let back = match gpu {
            Some(_) if adapter.is_some() => return Err("on the GPU a model folder runs as it is; fold the adapter in first: owlore export <model> --adapter DIR --merged OUT".into()),
            Some(f) => { let g = GpuModel::load(dir, f)?; eprintln!("[gpu] weights {f:?}"); Back::Gpu(g) }
            None => { let m = owlore_core::load_with_adapter(dir, adapter)?.0; let kv = Kv::new(&m); Back::Cpu(m, kv) }
        };
        let cfg = match &back { Back::Cpu(m, _) => m.cfg.clone(), Back::Gpu(g) => g.cfg.clone() };
        let tpl = ChatTemplate::from_dir(dir)?;
        let stops = end_tokens(dir, &cfg.eos, &tok);
        let name = dir.canonicalize().ok().as_deref().unwrap_or(dir).file_name().map_or("model".into(), |n| n.to_string_lossy().into_owned());
        Ok(Engine { live: Mutex::new(Live { back, cached: vec![] }), tok, tpl, stops, name })
    }

    /// Generate up to `max` tokens after `prompt`, stopping at an end token (not returned) or when `on` returns false.
    fn generate(&self, prompt: &[u32], max: usize, s: &Sampler, seed: u64, mut on: impl FnMut(u32) -> bool) -> (Vec<u32>, usize, f64, f64) {
        let mut l = self.live.lock().unwrap_or_else(|e| e.into_inner()); let mut rng = Rng::new(seed);
        let gpu = matches!(l.back, Back::Gpu(_));
        if prompt.is_empty() || gpu && prompt.len() >= CTX { return (vec![], 0, 0.0, 0.0) }
        let cached = l.cached.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len() - 1); let t0 = Instant::now();
        let mut lg = l.read(prompt); let read = t0.elapsed().as_secs_f64(); let (mut seen, mut out) = (prompt.to_vec(), vec![]);
        for _ in 0..max {
            let t = s.pick(&mut lg, &seen, &mut rng);
            if self.stops.contains(&t) { break }
            out.push(t); seen.push(t);
            if !on(t) || gpu && l.cached.len() + 1 >= CTX { break }
            lg = l.step(t);
        }
        (out, cached, read, t0.elapsed().as_secs_f64() - read)
    }

    /// Work on the weights themselves; nothing is generated meanwhile, and what was read before is forgotten.
    pub fn model<R>(&self, f: impl FnOnce(&mut Model) -> R) -> Res<R> {
        let mut l = self.live.lock().unwrap_or_else(|e| e.into_inner()); l.cached.clear();
        match &mut l.back { Back::Cpu(m, kv) => { let r = f(m); *kv = Kv::new(m); Ok(r) } Back::Gpu(_) => Err("this needs the model on the processor: leave out --gpu".into()) }
    }

    /// Messages rendered with the model's template, ready for the assistant's reply.
    pub fn chat_ids(&self, msgs: &Value, tools: Option<&Value>) -> Res<Vec<u32>> {
        let t = self.tpl.as_ref().ok_or("this model has no chat template")?;
        self.tok.encode(&t.render(msgs, tools, true)?, false)
    }

    /// Generate after `ids`, handing text to `emit` as it becomes final (false stops early).
    /// Text that could be the start of a stop string is held back until it is resolved; output is cut at the stop.
    pub fn run(&self, ids: &[u32], max: usize, s: &Sampler, seed: u64, stop: &[String], mut emit: impl FnMut(&str) -> bool) -> Out {
        let (mut out, mut sent, mut cut, mut gone) = (vec![], 0, None, false);
        let (toks, cached, read, write) = self.generate(ids, max, s, seed, |t| {
            out.push(t);
            let text = self.tok.decode(&out);
            if let Some(p) = stop.iter().filter_map(|s| text.find(s.as_str())).min() {
                let p = p.max(sent);
                if p > sent { emit(&text[sent..p]); }
                cut = Some(text[..p].to_string());
                return false;
            }
            // an unfinished UTF-8 sequence decodes as U+FFFD; wait for the rest
            let mut safe = text.trim_end_matches('\u{FFFD}').len();
            let held = stop.iter().flat_map(|s| (1..s.len()).filter(|&k| s.is_char_boundary(k) && text[..safe].ends_with(&s[..k]))).max().unwrap_or(0);
            safe -= held;
            if safe > sent { if !emit(&text[sent..safe]) { gone = true; return false } sent = safe }
            true
        });
        let finish = if cut.is_some() || gone || toks.len() < max { "stop" } else { "length" };
        let text = cut.unwrap_or_else(|| { let t = self.tok.decode(&toks); if !gone && t.len() > sent { emit(&t[sent..]); } t });
        Out { text, tokens: toks.len(), finish, cached, read, write }
    }
}
