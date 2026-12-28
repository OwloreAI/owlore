//! Learning a handful of corrected answers without forgetting the rest. Every step pairs one answer with
//! everyday conversations on which the model must go on answering as it did (`Rehearsal`), and training
//! ends as soon as every answer is known. The terminal and the desktop app both teach through this.
use crate::{chat::ChatTemplate, generate::Rng, model::{Model, TARGETS}, train::{likely, loss_y, AdamW, Grads, Lora}, Res, Tokenizer};
use serde_json::{json, Value};

/// Loss at which an answer counts as learned, and how many everyday conversations go with each one.
pub const LEARNED: f32 = 0.05;
pub const KEEP: usize = 3;
/// 24 short everyday conversations the model must keep answering as before.
pub const EVERYDAY: &str = include_str!("everyday.jsonl");

fn learned(m: &Value) -> bool { m["role"] == "assistant" && m["weight"].as_f64() != Some(0.0) }
/// True if these messages hold an answer to learn: an assistant's turn without "weight": 0.
pub fn teaches(messages: &[Value]) -> bool { messages.iter().any(learned) }

/// The conversations to learn from: those learned before (JSONL text), then the new ones. A chat (told by
/// its "chat" id) that taught something before counts once, as it is now.
pub fn rows(before: &str, now: &[Value]) -> Vec<Value> {
    let mut rows: Vec<Value> = vec![];
    for v in before.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).chain(now.iter().cloned()).filter(|v| v["messages"].is_array()) {
        rows.retain(|r| *r != v && (v["chat"].is_null() || r["chat"] != v["chat"])); rows.push(v)
    }
    rows
}

/// One conversation per answer to learn, ending with it.
pub fn one_by_one(rows: &[Value]) -> Vec<Vec<Value>> {
    rows.iter().flat_map(|r| { let m = r["messages"].as_array().cloned().unwrap_or_default(); (0..m.len()).filter(|&i| learned(&m[i])).map(|i| m[..=i].to_vec()).collect::<Vec<_>>() }).collect()
}

/// Ids of a conversation and the targets of its last turn only (-1 elsewhere).
fn last_turn(tok: &Tokenizer, tpl: &ChatTemplate, msgs: &[Value]) -> Res<(Vec<u32>, Vec<i32>)> {
    let clean: Vec<Value> = msgs.iter().map(|m| json!({"role": m["role"], "content": m["content"]})).collect();
    let (ids, mask) = tpl.conversation(tok, &json!(clean), None)?;
    let from = tok.encode(&tpl.render(&json!(clean[..clean.len() - 1]), None, true)?, false)?.len();
    Ok((ids.clone(), (0..ids.len()).map(|p| if p + 1 >= from && p + 1 < ids.len() && mask[p + 1] { ids[p + 1] as i32 } else { -1 }).collect()))
}

/// What the model said on the everyday conversations before training, so it can be asked to say it again.
pub struct Rehearsal { pub texts: Vec<(Vec<u32>, Vec<bool>)>, was: Vec<Vec<Vec<(u32, f32)>>> }
impl Rehearsal {
    /// How many choices are remembered at each position.
    pub const CHOICES: usize = 64;
    /// Run the model once over every conversation (each cut at `t` tokens) and remember its choices.
    pub fn new(m: &Model, lora: Option<&Lora>, tok: &Tokenizer, tpl: &ChatTemplate, t: usize, mut on: impl FnMut(f32) -> bool) -> Res<Option<Rehearsal>> {
        let mut r = Self::start(tok, tpl, t)?;
        while r.read_next(m, lora) > 0 { if !on(r.was.len() as f32 / r.texts.len() as f32) { return Ok(None) } }
        on(1.0); Ok(Some(r))
    }
    /// The conversations, not read yet: `read_next` reads them one at a time (a browser shows progress between).
    pub fn start(tok: &Tokenizer, tpl: &ChatTemplate, t: usize) -> Res<Rehearsal> {
        let mut texts = vec![];
        for l in EVERYDAY.lines() { let (mut ids, mut mask) = tpl.conversation(tok, &serde_json::from_str::<Value>(l).map_err(|e| e.to_string())?["messages"], None)?; ids.truncate(t); mask.truncate(t); texts.push((ids, mask)) }
        Ok(Rehearsal { texts, was: vec![] })
    }
    /// Read one more conversation; returns how many are left.
    pub fn read_next(&mut self, m: &Model, lora: Option<&Lora>) -> usize {
        if let Some((ids, _)) = self.texts.get(self.was.len()) { self.was.push(likely(m, lora, ids, Self::CHOICES)) } self.texts.len() - self.was.len()
    }
    /// One conversation with targets drawn from the shares the model gave before; questions ask for nothing.
    pub fn draw(&self, rng: &mut Rng) -> (Vec<u32>, Vec<i32>) {
        let r = (rng.uniform() * self.texts.len() as f64) as usize % self.texts.len(); let (ids, mask) = &self.texts[r];
        (ids.clone(), (0..ids.len()).map(|p| if p + 1 < ids.len() && mask[p + 1] { let mut u = rng.uniform() as f32; let c = &self.was[r][p]; c.iter().find(|c| { u -= c.1; u <= 0.0 }).unwrap_or(&c[0]).0 as i32 } else { -1 }).collect())
    }
}

pub struct Lessons { items: Vec<(Vec<u32>, Vec<i32>)>, rng: Rng, /** loss on each answer, from the last `measure` */ pub now: Vec<f32> }
impl Lessons {
    /// `seq` is the most tokens a lesson may take; a longer one keeps its end (the answer).
    pub fn new(tok: &Tokenizer, tpl: &ChatTemplate, rows: &[Value], seq: usize) -> Res<Lessons> {
        let mut items = vec![];
        for msgs in one_by_one(rows) { let (ids, y) = last_turn(tok, tpl, &msgs)?; let from = ids.len().saturating_sub(seq.max(16)); items.push((ids[from..].to_vec(), y[from..].to_vec())) }
        if items.is_empty() { return Err("Correct an answer, or keep a good one, first.".into()) }
        let n = items.len(); Ok(Lessons { items, rng: Rng::new(1), now: vec![f32::INFINITY; n] })
    }
    pub fn n(&self) -> usize { self.items.len() }
    /// How many steps at most.
    pub fn steps(&self) -> usize { 60 + 20 * self.n().min(20) }
    pub fn measure(&mut self, m: &Model, lora: &Lora) -> Res<f32> { self.now = self.items.iter().map(|(x, y)| loss_y(m, Some(lora), x, y, None, 1.0, false)).collect::<Res<_>>()?; Ok(self.worst()) }
    pub fn worst(&self) -> f32 { self.now.iter().cloned().fold(0.0, f32::max) }
    pub fn known(&self) -> bool { self.worst() < LEARNED }
    /// The next step: mostly an answer it does not know yet, now and then one it does, plus `KEEP` everyday conversations.
    pub fn batch(&mut self, day: &Rehearsal) -> Vec<(Vec<u32>, Vec<i32>)> {
        let open: Vec<usize> = (0..self.n()).filter(|&k| self.now[k] >= LEARNED).collect();
        let pick = |rng: &mut Rng, n: usize| (rng.uniform() * n as f64) as usize % n;
        let n = self.n(); let k = if !open.is_empty() && self.rng.uniform() < 0.8 { open[pick(&mut self.rng, open.len())] } else { pick(&mut self.rng, n) };
        let mut b = vec![self.items[k].clone()]; for _ in 0..KEEP { b.push(day.draw(&mut self.rng)) } b
    }
    /// Learning rate of a step: a short warm-up, then steady.
    pub fn lr(&self, step: usize, lr: f32) -> f32 { lr * ((step + 1) as f32 / 10.0).min(1.0) }
    /// The longest lesson, clamped to what the everyday conversations are cut at.
    pub fn rehearsal_len(&self) -> usize { self.items.iter().map(|i| i.0.len()).max().unwrap_or(0).clamp(16, 96) }
    /// One training step (number `step`, from 0); returns its loss.
    pub fn step(&mut self, m: &Model, lora: &mut Lora, day: &Rehearsal, g: &mut Grads, opt: &mut AdamW, step: usize, lr: f32) -> Res<f32> {
        let b = self.batch(day); let r = self.lr(step, lr);
        let n: usize = b.iter().map(|(_, y)| y.iter().filter(|v| **v >= 0).count()).sum();
        let mut loss = 0.0;
        // each text weighs by its targets, so the step is the mean over every target token of the batch
        for (x, y) in &b { let k = y.iter().filter(|v| **v >= 0).count(); if k > 0 { loss += loss_y(m, Some(lora), x, y, Some(g), k as f32 / n as f32, false)? * k as f32 / n as f32 } }
        opt.step(lora.tensors_mut(), g.list(), r, 1.0); g.zero(); Ok(loss)
    }
}

pub enum Now { /** share of the everyday conversations read */ Read(f32), /** loss on the answer it knows least */ Worst { step: usize, loss: f32 }, Step { step: usize, loss: f32, lr: f32 } }
pub struct Taught { pub steps: usize, pub first: f32, pub last: f32, pub stopped: bool, pub secs: f64 }

/// A new LoRA the way lessons train one: rank 16, alpha 32, every matrix.
pub fn new_lora(m: &Model) -> Lora { Lora::new(m, 16, 32.0, &[true; TARGETS.len()], 0) }
/// The learning rate lessons use for a model of this size.
pub fn rate(m: &Model) -> f32 { if m.tensors().iter().map(|t| t.2.len()).sum::<usize>() < 300_000_000 { 5e-4 } else { 3e-4 } }

/// Teach `rows` into `lora` on the CPU. `on` hears about every step and returns false to stop there.
pub fn teach(m: &Model, lora: &mut Lora, tok: &Tokenizer, tpl: &ChatTemplate, ls: &mut Lessons, lr: f32, mut on: impl FnMut(Now, &Lora) -> bool) -> Res<Taught> {
    let t0 = std::time::Instant::now();
    let Some(day) = Rehearsal::new(m, Some(lora), tok, tpl, ls.rehearsal_len(), |p| on(Now::Read(p), lora))? else { return Ok(Taught { steps: 0, first: 0.0, last: 0.0, stopped: true, secs: t0.elapsed().as_secs_f64() }) };
    let first = ls.measure(m, lora)?; let mut go = on(Now::Worst { step: 0, loss: first }, lora);
    let (mut g, mut opt, max, mut step) = (Grads::Lora(lora.zeros_like()), AdamW::new(0.0), ls.steps(), 0);
    while go && step < max && !ls.known() {
        let loss = ls.step(m, lora, &day, &mut g, &mut opt, step, lr)?; let r = ls.lr(step, lr); step += 1;
        go = on(Now::Step { step, loss, lr: r }, lora);
        if step >= 6 && step % 2 == 0 || step == max || !go { let v = ls.measure(m, lora)?; go = on(Now::Worst { step, loss: v }, lora) && go }
    }
    Ok(Taught { steps: step, first, last: ls.worst(), stopped: !go && !ls.known(), secs: t0.elapsed().as_secs_f64() })
}

/// How far the adapter moved each matrix, layer by layer (7 values a layer, 0 where it has none), for a picture of the training.
pub fn moved(lora: &Lora) -> Vec<f32> {
    let n = |v: &[f32]| (v.iter().map(|x| (x * x) as f64).sum::<f64>() / v.len().max(1) as f64).sqrt();
    lora.ab.iter().flatten().map(|ab| ab.as_ref().map_or(0.0, |(a, b)| (n(a) * n(b)) as f32)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_chat_teaches_once_and_each_answer_is_one_lesson() {
        let row = |id: &str, a: &str| json!({"chat": id, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": a}, {"role": "user", "content": "r"}, {"role": "assistant", "content": "skip", "weight": 0}, {"role": "user", "content": "s"}, {"role": "assistant", "content": "two", "weight": 1}]});
        let before = [row("1", "old"), row("3", "kept")].iter().map(|r| r.to_string()).collect::<Vec<_>>().join("\n");
        let r = rows(&before, &[row("1", "new"), row("2", "other"), json!("text")]);
        assert_eq!(r.iter().map(|r| r["messages"][1]["content"].as_str().unwrap()).collect::<Vec<_>>(), ["kept", "new", "other"]);
        assert_eq!(one_by_one(&r).iter().map(|m| m.len()).collect::<Vec<_>>(), [2, 6, 2, 6, 2, 6]);
    }
    #[test]
    fn only_the_last_answer_is_trained() {
        let tok = Tokenizer::from_json(r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"<":2,">":3,"|":4,"u":5,"q":6},"merges":[]},"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},"added_tokens":[{"id":7,"content":"<e>","special":true}]}"#).unwrap();
        let tpl = ChatTemplate::new("{% for m in messages %}|{{ m.content }}<e>{% endfor %}{% if add_generation_prompt %}|{% endif %}", Default::default()).unwrap();
        let msgs = [json!({"role": "user", "content": "q"}), json!({"role": "assistant", "content": "ab"}), json!({"role": "user", "content": "u"}), json!({"role": "assistant", "content": "ba"})];
        let (ids, y) = last_turn(&tok, &tpl, &msgs).unwrap();
        let want: Vec<u32> = ids.iter().zip(&y).filter(|(_, y)| **y >= 0).map(|(_, y)| *y as u32).collect();
        assert_eq!(tok.decode(&want), "ba<e>");
    }
}
