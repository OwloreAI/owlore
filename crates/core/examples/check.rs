//! For tests/check.py: tokenize texts and greedily continue prompts, printed as JSON.
//! cargo run --release --example check -- <model dir> <cases.json>
use owlore_core::generate::{generate, Sampler};
use serde_json::{json, Value};

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 3 { return Err("usage: check <model dir> <cases.json>".into()) }
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(&a[2]).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let (m, tok) = owlore_core::load(std::path::Path::new(&a[1]))?;
    let enc: Vec<Value> = cases["texts"].as_array().ok_or("no texts")?.iter().map(|t| {
        let ids = tok.encode(t.as_str().unwrap_or(""), true)?; Ok(json!({"ids": ids, "text": tok.decode(&ids)}))
    }).collect::<Result<_, String>>()?;
    let n = cases["new"].as_u64().unwrap_or(32) as usize;
    let gen: Vec<Value> = cases["prompts"].as_array().ok_or("no prompts")?.iter().map(|p| {
        let ids = tok.encode(p.as_str().unwrap_or(""), true)?; let t = std::time::Instant::now();
        let out = generate(&m, &ids, n, &Sampler::greedy(), 0, &[], |_| true);
        eprintln!("{} tokens in {:.1}s", out.len(), t.elapsed().as_secs_f32());
        Ok(json!({"prompt": ids, "out": out, "text": tok.decode(&out)}))
    }).collect::<Result<_, String>>()?;
    println!("{}", json!({"enc": enc, "gen": gen}));
    Ok(())
}
