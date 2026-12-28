//! GPU LoRA training against owlore_core::train on tiny random models: loss and LoRA gradients for llama (GQA),
//! qwen2 (bias), qwen3 (QK norm) and gemma3 (windowed), with the base in f32 and, against the CPU on the same
//! dequantized weights, in f16, Q8 and Q4.
use owlore_core::{model::{random, Model}, st, train::{loss, Grads, Lora}, Cfg};
use owlore_gpu::{pack, unpack, GpuTrainer, WFmt};

/// The same model with every matrix replaced by what the GPU sees after storing it in `f`.
fn dequantized(m: &Model, json: &str, f: WFmt) -> Model {
    let ts: Vec<(String, Vec<usize>, Vec<f32>)> = m.tensors().into_iter().map(|(n, s, v)| {
        let v = if s.len() == 2 { unpack(f, &pack(f, v)) } else if m.cfg.gemma && n.ends_with("norm.weight") { v.iter().map(|x| x - 1.0).collect() } else { v.clone() };
        (n, s, v)
    }).collect();
    let refs: Vec<(String, Vec<usize>, &[f32])> = ts.iter().map(|(n, s, v)| (n.clone(), s.clone(), &v[..])).collect();
    let p = std::env::temp_dir().join(format!("owlore_dq_{}.safetensors", std::process::id()));
    std::fs::write(&p, st::write(&refs, st::Dt::F32)).unwrap();
    let out = Model::load(Cfg::from_json(json).unwrap(), &[st::StFile::open(&p).unwrap()]).unwrap(); out
}
/// max |a - b| / max |b|
fn rel(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / b.iter().fold(1e-30f32, |m, y| m.max(y.abs())) }

#[test]
fn loss_and_lora_gradients_match_the_cpu() {
    let base = r#"{"hidden_size":64,"intermediate_size":96,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":4401"#; // over 2048 rows: the output head's split-k backward runs, with a leftover row
    let t = 70; let ids: Vec<u32> = (0..t).map(|i| (i * 7 % 50) as u32).collect(); let mask: Vec<bool> = (0..t).map(|i| i % 5 != 1).collect();
    // one device at a time: two at once crash the AMD Vulkan driver
    for (name, extra) in [("llama", ""), ("qwen2", r#","model_type":"qwen2""#), ("qwen3", r#","model_type":"qwen3""#), ("gemma3", r#","model_type":"gemma3_text","head_dim":16,"sliding_window":5,"query_pre_attn_scalar":16"#)] {
        let json = format!("{base}{extra}}}"); let m = random(Cfg::from_json(&json).unwrap(), 3);
        let mut lo = Lora::new(&m, 4, 8.0, &[true; 7], 5);
        for b in lo.tensors_mut() { for (i, x) in b.iter_mut().enumerate() { if *x == 0.0 { *x = ((i % 5) as f32 - 2.0) * 0.05 } } }
        for fmt in [WFmt::F32, WFmt::F16, WFmt::Q8, WFmt::Q4] {
            let cpu = if fmt == WFmt::F32 { m.clone() } else { dequantized(&m, &json, fmt) };
            let mut g = Grads::new(&cpu, Some(&lo)); let lc = loss(&cpu, Some(&lo), &ids, &mask, Some(&mut g), 0.5, false).unwrap();
            let Grads::Lora(gc) = g else { unreachable!() };
            let mut gt = GpuTrainer::new(&m, &lo, fmt).unwrap();
            let lg = gt.loss(&ids, &mask, 0.5, true).unwrap(); let le = gt.loss(&ids, &mask, 1.0, false).unwrap();
            let mut gg = lo.zeros_like(); gt.read_lora(&mut gg, true);
            let ge = gg.tensors(&m).iter().zip(gc.tensors(&m)).map(|(a, b)| rel(a.2, b.2)).fold(0f32, f32::max);
            let el = (lg - lc).abs() / lc.abs();
            eprintln!("{name:7} {:3}: loss cpu {lc:.6} gpu {lg:.6} (eval {le:.6}), rel err loss {el:.1e}, worst LoRA gradient {ge:.1e}", fmt.name());
            assert!(el < 1e-5 && (le - lg).abs() < 1e-6 && ge < 2e-5, "{name} {fmt:?}");
        }
    }
}
