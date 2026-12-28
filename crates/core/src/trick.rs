//! A yes-or-no trick, learned from a handful of answers. Only the last layers learn, so everything under them is
//! worked out once, and the vocabulary is two words. No chance is involved anywhere: the same answers always give the
//! same model, and the same score, which is how a score can be checked by anybody.
use crate::{model::Model, train::{embed, has_tail, loss_x, lower, tail, AdamW, Grads}, Res, Tokenizer};

/// What follows a text, before the answer.
const ASK: &str = " ->";
/// `top` holds the layers that learn, with " yes" and " no" as its whole vocabulary; `was` is `top` before any answer.
pub struct Trick { from: usize, was: Model, top: Model, rows: Vec<(Vec<f32>, u32)>, i: usize, pub steps: usize, pub lr: f32, g: Grads, opt: AdamW }

/// The matrices and norms of the layers, without the vocabulary and the last norm, which stay as they are.
fn learns(m: &mut Model) -> Vec<&mut Vec<f32>> { m.tensors_mut().into_iter().skip(2).collect() }

impl Trick {
    /// The last `last` layers will learn. `m` itself is never changed.
    pub fn new(m: &Model, tok: &Tokenizer, last: usize) -> Res<Trick> {
        let one = |s: &str| -> Res<usize> { match tok.encode(s, false)?[..] { [t] => Ok(t as usize), _ => Err(format!("{s:?} is not one token of this model")) } };
        let from = m.cfg.layers.saturating_sub(last.max(1)); let (d, w) = (m.cfg.dim, m.head.as_ref().unwrap_or(&m.embed));
        let two = [one(" yes")?, one(" no")?].iter().flat_map(|&t| w[t * d..(t + 1) * d].to_vec()).collect();
        let mut cfg = m.cfg.clone(); cfg.layers -= from; cfg.windowed.drain(..from); cfg.vocab = 2;
        let top = Model { cfg, embed: two, head: None, norm: m.norm.clone(), layers: m.layers[from..].to_vec(), vocab: 2, pre: m.pre.clone() };
        Ok(Trick { from, g: Grads::new(&top, None), was: top.clone(), top, rows: vec![], i: 0, steps: 30, lr: 1e-3, opt: AdamW::new(0.0) })
    }
    fn read(&self, m: &Model, tok: &Tokenizer, s: &str) -> Res<Vec<f32>> {
        let v = tok.encode(&format!("{}{ASK}", s.trim()), false)?; let mut ids = vec![0]; ids.extend(&v[v.len().saturating_sub(63)..]);
        Ok(lower(m, embed(m, &ids), self.from))
    }
    /// Forget what was learned, and read these answers.
    pub fn begin(&mut self, m: &Model, tok: &Tokenizer, rows: &[(String, bool)]) -> Res<()> {
        self.rows = rows.iter().map(|(s, yes)| Ok((self.read(m, tok, s)?, !*yes as u32))).collect::<Res<_>>()?;
        self.top = self.was.clone(); self.opt = AdamW::new(0.0); self.g.zero(); self.i = 0; Ok(())
    }
    /// One step over all the answers. Returns how far it was from them.
    pub fn step(&mut self) -> f32 {
        if self.rows.is_empty() { return 0.0 } let (n, d) = (self.rows.len() as f32, self.top.cfg.dim); let mut sum = 0.0;
        if let (true, Grads::Full(g)) = (has_tail(&self.top), &mut self.g) {
            let (h, len, y): (Vec<f32>, Vec<usize>, Vec<u32>) = (self.rows.iter().flat_map(|r| r.0.iter().copied()).collect(), self.rows.iter().map(|r| r.0.len() / d).collect(), self.rows.iter().map(|r| r.1).collect());
            sum = tail(&self.top, &h, &len, &y, g, 1.0 / n)
        } else { for (x, y) in &self.rows { sum += loss_x(&self.top, None, x.clone(), &[(x.len() / d - 1, *y)], Some((&mut self.g, None)), 1.0 / n, false) } }
        let s = self.i as f32; let k = ((s + 1.0) / 6.0).min(1.0) * (1.0 - 0.9 * s / self.steps as f32);
        self.opt.step(learns(&mut self.top), self.g.list().into_iter().skip(2).collect(), self.lr * k, 1.0); self.g.zero(); self.i += 1; sum / n
    }
    pub fn done(&self) -> bool { self.i >= self.steps || self.rows.is_empty() }
    /// How sure the model is that the answer is yes, from 0 to 1.
    pub fn answer(&self, m: &Model, tok: &Tokenizer, s: &str) -> Res<f32> { let x = self.read(m, tok, s)?; let last = x.len() / self.top.cfg.dim - 1; Ok((-loss_x(&self.top, None, x, &[(last, 0)], None, 1.0, false)).exp()) }
    /// How far each of `n` equal blocks of the weights that learn has moved.
    pub fn moved(&mut self, n: usize) -> Vec<f32> {
        let (a, b) = (learns(&mut self.top), learns(&mut self.was)); let per = a.iter().map(|x| x.len()).sum::<usize>().div_ceil(n.max(1)).max(1); let mut o = vec![0f32; n];
        for (k, (x, y)) in a.into_iter().flatten().zip(b.into_iter().flatten()).enumerate() { o[k / per] += (*x - *y) * (*x - *y) } o.iter().map(|x| (x / per as f32).sqrt()).collect()
    }
}

#[test]
fn the_same_answers_give_the_same_model() {
    let words = ["<s>", "war", "sad", "sun", "joy", "Ġ->", "Ġyes", "Ġno", "Ġ", "-", ">", "y", "e", "s", "n", "o", "Ġ-", "Ġy", "Ġye", "Ġn", "w", "a", "r", "wa", "d", "sa", "u", "su", "j", "jo"];
    let vocab: serde_json::Map<String, serde_json::Value> = words.iter().enumerate().map(|(i, w)| (w.to_string(), i.into())).collect();
    let merges = ["Ġ -", "Ġ- >", "Ġ y", "Ġy e", "Ġye s", "Ġ n", "Ġn o", "w a", "wa r", "s a", "sa d", "s u", "su n", "j o", "jo y"];
    let tok = Tokenizer::from_json(&serde_json::json!({"model": {"type": "BPE", "vocab": vocab, "merges": merges}, "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}}).to_string()).unwrap();
    let cfg = crate::Cfg::from_json(r#"{"hidden_size":32,"intermediate_size":48,"num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":30}"#).unwrap(); let mut m = Model::scratch(cfg, 3);
    // the vocabulary stays frozen, and a fresh one is so small that no training could bring the loss under 0.34
    for x in m.head.as_mut().unwrap_or(&mut m.embed) { *x *= 10.0 }
    let rows: Vec<(String, bool)> = [("war", false), ("sun", true), ("sad", false), ("joy", true)].iter().map(|x| (x.0.to_string(), x.1)).collect();
    let mut t = Trick::new(&m, &tok, 1).unwrap(); t.lr = 2e-2; t.steps = 120; let before = t.answer(&m, &tok, "war").unwrap();
    // two words alone say what the whole model says about them
    let mut lg = vec![]; let mut kv = crate::Kv::new(&m); for i in [0].into_iter().chain(tok.encode("war ->", false).unwrap()) { lg = m.step(i, &mut kv) } let full = 1.0 / (1.0 + (lg[7] - lg[6]).exp()); assert!((full - before).abs() < 1e-4, "{full} {before}");
    let play = |t: &mut Trick| { t.begin(&m, &tok, &rows).unwrap(); let first = t.step(); let mut last = first; while !t.done() { last = t.step() } (first, last, t.answer(&m, &tok, "war").unwrap(), t.answer(&m, &tok, "joy").unwrap()) };
    let a = play(&mut t); assert_eq!(a, play(&mut t)); assert!(a.1 < a.0 * 0.3 && a.2 < 0.5 && a.3 > 0.5, "{a:?}"); assert!(t.moved(8).iter().all(|x| *x > 0.0));
    // the short way gives the gradients of the whole layer
    t.begin(&m, &tok, &rows).unwrap(); let (mut a, mut b) = (Grads::new(&t.top, None), Grads::new(&t.top, None)); let d = t.top.cfg.dim; let mut l = 0.0; assert!(has_tail(&t.top));
    for (x, y) in &t.rows { l += loss_x(&t.top, None, x.clone(), &[(x.len() / d - 1, *y)], Some((&mut a, None)), 0.25, false) }
    let h: Vec<f32> = t.rows.iter().flat_map(|r| r.0.clone()).collect(); let (len, y): (Vec<usize>, Vec<u32>) = t.rows.iter().map(|r| (r.0.len() / d, r.1)).unzip();
    let Grads::Full(g) = &mut b else { unreachable!() }; let k = tail(&t.top, &h, &len, &y, g, 0.25); assert!((l - k).abs() < 1e-4, "{l} {k}");
    for (i, (a, b)) in a.list().into_iter().zip(b.list()).enumerate().skip(2) { let (e, m) = a.iter().zip(b.iter()).fold((0f32, 0f32), |s, (x, y)| (s.0.max((x - y).abs()), s.1.max(x.abs()))); assert!(m > 0.0 && e < 1e-4 * m + 1e-7, "tensor {i}: off by {e} of {m}") }
    t.begin(&m, &tok, &[]).unwrap(); assert_eq!(t.answer(&m, &tok, "war").unwrap(), before);
}
