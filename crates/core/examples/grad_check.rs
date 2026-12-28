//! For tests/grad_check.py: loss and every gradient of a model folder on one sequence, full or LoRA.
//! cargo run --release --example grad_check -- <model dir> <case.json> <full|adapter dir|loss> <out.safetensors> [recompute]
//! "loss" only prints the loss of the model as it is (with `adapter` as the fifth argument, of the model plus that adapter).
use owlore_core::{export, model::Model, st, train::{loss, Grads}, Cfg};
use serde_json::Value;
use std::path::Path;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let dir = Path::new(&a[1]);
    let m = Model::load(Cfg::from_json(&std::fs::read_to_string(dir.join("config.json")).map_err(|e| e.to_string())?)?, &st::open_dir(dir)?)?;
    let c: Value = serde_json::from_str(&std::fs::read_to_string(&a[2]).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let ids: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let mask: Vec<bool> = c["mask"].as_array().unwrap().iter().map(|x| x.as_bool().unwrap()).collect();
    if a[3] == "loss" {
        let lora = a.get(5).map(|p| export::load_adapter(&m, Path::new(p))).transpose()?;
        println!("{}", serde_json::json!({"loss": loss(&m, lora.as_ref(), &ids, &mask, None, 1.0, false)?})); return Ok(())
    }
    let lora = if a[3] == "full" { None } else { Some(export::load_adapter(&m, Path::new(&a[3]))?) };
    let mut g = Grads::new(&m, lora.as_ref());
    let l = loss(&m, lora.as_ref(), &ids, &mask, Some(&mut g), 1.0, a.get(5).is_some_and(|x| x == "recompute"))?;
    let ts: Vec<(String, Vec<usize>, Vec<f32>)> = match &g {
        Grads::Full(gm) => gm.tensors().into_iter().map(|(n, s, v)| (n, s, v.clone())).collect(),
        Grads::Lora(gl) => gl.tensors(&m).into_iter().map(|(n, s, v)| (n, s, v.clone())).collect(),
    };
    let refs: Vec<(String, Vec<usize>, &[f32])> = ts.iter().map(|(n, s, v)| (n.clone(), s.clone(), &v[..])).collect();
    std::fs::write(&a[4], st::write(&refs, st::Dt::F32)).map_err(|e| e.to_string())?;
    println!("{}", serde_json::json!({"loss": l}));
    Ok(())
}
