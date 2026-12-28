//! PEFT adapter folders (save and load) and merged Hugging Face checkpoints.
use crate::{model::{Model, TARGETS}, st::{self, Dt, StFile}, train::Lora, Res};
use serde_json::{json, Value};
use std::{fs, path::Path};

fn write(p: &Path, b: impl AsRef<[u8]>) -> Res<()> { fs::write(p, b).map_err(|e| format!("{}: {e}", p.display())) }

/// adapter_model.safetensors + adapter_config.json, loadable by PEFT.
pub fn save_adapter(m: &Model, lora: &Lora, dir: &Path, base: &str) -> Res<()> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let (st, cfg) = adapter_files(m, lora, base);
    write(&dir.join("adapter_model.safetensors"), st)?;
    write(&dir.join("adapter_config.json"), cfg)
}

/// The two files of a PEFT adapter: adapter_model.safetensors and adapter_config.json.
pub fn adapter_files(m: &Model, lora: &Lora, base: &str) -> (Vec<u8>, String) {
    let ts: Vec<(String, Vec<usize>, &[f32])> = lora.tensors(m).into_iter().map(|(n, s, v)| (n, s, &v[..])).collect();
    let targets: Vec<&str> = lora.targets().iter().zip(TARGETS).filter(|(on, _)| **on).map(|(_, t)| t).collect();
    let cfg = json!({"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base, "r": lora.r, "lora_alpha": lora.alpha,
        "target_modules": targets, "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": false, "inference_mode": true, "use_rslora": false, "use_dora": false});
    (st::write(&ts, Dt::F32), serde_json::to_string_pretty(&cfg).unwrap())
}

/// Read a PEFT LoRA adapter folder for `m` (plain LoRA: no DoRA, no rsLoRA).
pub fn load_adapter(m: &Model, dir: &Path) -> Res<Lora> {
    let c: Value = serde_json::from_str(&fs::read_to_string(dir.join("adapter_config.json")).map_err(|e| format!("adapter_config.json: {e}"))?).map_err(|e| format!("adapter_config.json: {e}"))?;
    if c["use_dora"].as_bool() == Some(true) || c["use_rslora"].as_bool() == Some(true) { return Err("DoRA and rsLoRA adapters are not supported".into()) }
    if c["peft_type"].as_str().is_some_and(|t| t != "LORA") { return Err(format!("adapter type {} is not LoRA", c["peft_type"])) }
    let r = c["r"].as_u64().ok_or("adapter_config.json: no r")? as usize;
    let alpha = c["lora_alpha"].as_f64().unwrap_or(r as f64) as f32;
    let f = StFile::open(&dir.join("adapter_model.safetensors"))?;
    let get = |n: &str, want: usize| -> Res<Option<Vec<f32>>> {
        let n2 = n.replace(".weight", ".default.weight");
        let name = if f.has(n) { n } else if f.has(&n2) { &n2 } else { return Ok(None) };
        let v = f.get(name)?.0; if v.len() != want { return Err(format!("{name}: {} values, expected {want}", v.len())) } Ok(Some(v))
    };
    let mut ab = vec![]; let mut found = 0;
    for i in 0..m.cfg.layers {
        let mut row = vec![];
        for t in 0..7 {
            let (o, inp) = m.lin_shape(t); let n = format!("base_model.model.{}", m.lin_name(i, t));
            let x = match (get(&format!("{n}.lora_A.weight"), r * inp)?, get(&format!("{n}.lora_B.weight"), o * r)?) { (Some(a), Some(b)) => { found += 1; Some((a, b)) } _ => None };
            row.push(x);
        }
        ab.push(row);
    }
    if found == 0 { return Err(format!("{}: no LoRA weights for this model's layers", dir.display())) }
    Ok(Lora { r, alpha, ab })
}

/// The model (with `lora` folded in, if given) as a Hugging Face checkpoint: model.safetensors next to
/// copies of the source folder's config and tokenizer files.
pub fn save_merged(m: &Model, lora: Option<&Lora>, src: &Path, out: &Path, dt: Dt) -> Res<()> {
    if m.pre != "model." { return Err("saving Gemma checkpoints that also read images is not supported; save the adapter instead".into()) }
    fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    // a copy only when there is something to fold in (callers short of RAM merge into their own model and pass None)
    let merged = lora.map(|l| { let mut mm = m.clone(); l.merge_into(&mut mm); mm });
    let ts = merged.as_ref().unwrap_or(m).tensors();
    let norm = |n: &str| n.ends_with("norm.weight"); // Gemma holds these as 1 + w
    let owned: Vec<(String, Vec<usize>, Vec<f32>)> = ts.iter().filter(|(n, _, _)| m.cfg.gemma && norm(n)).map(|(n, s, v)| (n.clone(), s.clone(), v.iter().map(|x| x - 1.0).collect())).collect();
    let mut all: Vec<(String, Vec<usize>, &[f32])> = ts.iter().filter(|(n, _, _)| !(m.cfg.gemma && norm(n))).map(|(n, s, v)| (n.clone(), s.clone(), &v[..])).collect();
    all.extend(owned.iter().map(|(n, s, v)| (n.clone(), s.clone(), &v[..])));
    let p = out.join("model.safetensors");
    let mut f = std::io::BufWriter::new(fs::File::create(&p).map_err(|e| format!("{}: {e}", p.display()))?);
    st::write_to(&mut f, &all, dt).and_then(|_| std::io::Write::flush(&mut f)).map_err(|e| format!("{}: {e}", p.display()))?;
    for f in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"] {
        if src.join(f).exists() && src != out { fs::copy(src.join(f), out.join(f)).map_err(|e| format!("{f}: {e}"))?; }
    }
    // the checkpoint now holds what it holds, in this precision, untied only if it was untied
    let p = out.join("config.json"); let mut c: Value = serde_json::from_str(&fs::read_to_string(&p).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    c["torch_dtype"] = json!(match dt { Dt::F32 => "float32", Dt::F16 => "float16", Dt::BF16 => "bfloat16" });
    write(&p, serde_json::to_string_pretty(&c).unwrap())
}

#[test]
fn adapter_round_trip() {
    let cfg = crate::Cfg::from_json(r#"{"hidden_size":16,"intermediate_size":24,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":11}"#).unwrap();
    let m = crate::model::random(cfg, 2); let mut l = Lora::new(&m, 2, 4.0, &[true, false, true, false, false, true, false], 1);
    for t in l.tensors_mut() { for (i, x) in t.iter_mut().enumerate() { *x += i as f32 * 0.01 } }
    let d = std::env::temp_dir().join("owlore_adapter_test"); save_adapter(&m, &l, &d, "tiny").unwrap();
    let back = load_adapter(&m, &d).unwrap();
    assert_eq!(back.targets(), l.targets()); assert_eq!(back.alpha, 4.0);
    for (a, b) in back.tensors(&m).iter().zip(l.tensors(&m)) { assert_eq!(a.0, b.0); assert_eq!(a.2, b.2) }
}
