//! Sampling and the generation loop.
use crate::model::{Kv, Model};

pub struct Sampler { pub temperature: f32, pub top_k: usize, pub top_p: f32, pub repeat_penalty: f32 }
impl Default for Sampler { fn default() -> Self { Sampler { temperature: 0.8, top_k: 50, top_p: 0.95, repeat_penalty: 1.1 } } }
impl Sampler { pub fn greedy() -> Sampler { Sampler { temperature: 0.0, top_k: 0, top_p: 1.0, repeat_penalty: 1.0 } } }

/// xorshift64*: enough randomness for sampling, reproducible from a seed.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    pub fn uniform(&mut self) -> f64 { self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27; (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64 }
}

pub fn argmax(x: &[f32]) -> usize { let mut b = 0; for i in 1..x.len() { if x[i] > x[b] { b = i } } b }

impl Sampler {
    pub fn pick(&self, logits: &mut [f32], seen: &[u32], rng: &mut Rng) -> u32 {
        if self.repeat_penalty != 1.0 { for &t in seen { let l = &mut logits[t as usize]; *l = if *l > 0.0 { *l / self.repeat_penalty } else { *l * self.repeat_penalty } } }
        if self.temperature <= 0.0 { return argmax(logits) as u32 }
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_unstable_by(|a, b| logits[*b].total_cmp(&logits[*a]));
        if self.top_k > 0 { idx.truncate(self.top_k) }
        let mx = logits[idx[0]];
        let mut p: Vec<f64> = idx.iter().map(|&i| (((logits[i] - mx) / self.temperature) as f64).exp()).collect();
        let z: f64 = p.iter().sum(); let mut acc = 0.0; let mut cut = p.len();
        for (i, x) in p.iter_mut().enumerate() { *x /= z; acc += *x; if acc >= self.top_p as f64 { cut = i + 1; break } }
        let mut r = rng.uniform() * p[..cut].iter().sum::<f64>();
        for i in 0..cut { r -= p[i]; if r <= 0.0 { return idx[i] as u32 } }
        idx[cut - 1] as u32
    }
}

/// Generate up to `max` tokens after `prompt`, stopping at a token in `stop` (not returned) or when `on_token` returns false.
pub fn generate(m: &Model, prompt: &[u32], max: usize, s: &Sampler, seed: u64, stop: &[u32], mut on_token: impl FnMut(u32) -> bool) -> Vec<u32> {
    let mut kv = Kv::new(m); let mut rng = Rng::new(seed);
    // the attention table of a prefill is heads x n x n floats, so very long prompts go one token at a time
    let mut lg = vec![];
    if (2..=2048).contains(&prompt.len()) && prompt.iter().all(|&t| (t as usize) < m.vocab) { lg = crate::train::prefill(m, prompt, &mut kv) } else { for &t in prompt { lg = m.step(t, &mut kv) } }
    let mut seen = prompt.to_vec(); let mut out = vec![];
    if lg.is_empty() { return out }
    for _ in 0..max {
        let t = s.pick(&mut lg, &seen, &mut rng);
        if stop.contains(&t) { break }
        out.push(t); seen.push(t);
        if !on_token(t) { break }
        lg = m.step(t, &mut kv);
    }
    out
}

#[test]
fn sampler_greedy_and_top_k_one() {
    let mut l = vec![0.1, 2.0, -1.0, 1.9]; assert_eq!(Sampler::greedy().pick(&mut l.clone(), &[], &mut Rng::new(1)), 1);
    // a repeat penalty pushes the seen best below the runner-up
    assert_eq!(Sampler { repeat_penalty: 2.0, ..Sampler::greedy() }.pick(&mut l.clone(), &[1], &mut Rng::new(1)), 3);
    let s = Sampler { temperature: 1.0, top_k: 1, top_p: 1.0, repeat_penalty: 1.0 };
    for seed in 0..20 { assert_eq!(s.pick(&mut l, &[], &mut Rng::new(seed)), 1) }
}
