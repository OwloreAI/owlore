//! For tests/chat_check.py: render chat cases with the model's template, and the training ids + mask of each.
//! cargo run --release --example chat_check -- <model dir> <cases.json>
use owlore_core::{chat::ChatTemplate, Tokenizer};
use serde_json::{json, Value};

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&a[1]);
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(&a[2]).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let tok = Tokenizer::from_json(&std::fs::read_to_string(dir.join("tokenizer.json")).map_err(|e| e.to_string())?)?;
    let t = ChatTemplate::from_dir(dir)?.ok_or("no chat template")?;
    let out: Vec<Value> = cases.as_array().unwrap().iter().map(|c| {
        let tools = c.get("tools").filter(|x| !x.is_null());
        let text = t.render(&c["messages"], tools, c["add_generation_prompt"].as_bool().unwrap_or(false)).unwrap_or_else(|e| format!("ERROR {e}"));
        let conv = t.conversation(&tok, &c["messages"], tools).map(|(ids, mask)| json!({"ids": ids, "mask": mask})).unwrap_or_else(|e| json!({"error": e}));
        json!({"text": text, "conv": conv})
    }).collect();
    println!("{}", Value::Array(out));
    Ok(())
}
