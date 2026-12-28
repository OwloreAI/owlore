//! A tool-calling loop over the model's own chat template, with deterministic tools, a local memory file and
//! the user's verdict history (`judge`). Every finished run is a conversation in the format `owlore train`
//! reads: the calls and the verdict are trained, the question and the tool output are not.
pub mod chain;
pub mod judge;
pub mod memory;
pub mod parse;
pub mod tools;
pub mod watch;

pub use memory::Memory;
pub use parse::{parse_calls, Call};
use owlore_core::chat::ChatTemplate;
use serde_json::{json, Value};

pub const ROUNDS: usize = 6;
pub const SYSTEM: &str = "You are Owlore, a private research agent for crypto tokens. Use the tools for every number: never guess one. Check holders, liquidity and the deployer before giving a verdict. Answer in a few short sentences: the verdict first, then the facts that decide it.";

/// SYSTEM, the memory's rules always, and the verdicts and notes that share words with the question.
pub fn system_prompt(mem: &Memory, question: &str) -> String {
    let mut s = String::from(SYSTEM);
    let (rules, notes) = (mem.rules(), mem.recall(question, 3));
    if !rules.is_empty() { s += "\n\nThe user's rules:"; for r in rules { s += &format!("\n- {r}") } }
    if !notes.is_empty() { s += "\n\nEarlier, on similar questions:"; for n in notes { s += &format!("\n- {n}") } }
    s
}

/// `data[tool]` (the data file's arguments for that tool) with the model's own arguments on top.
fn merge(data: &Value, name: &str, over: &Value) -> Value {
    let mut m = data[name].as_object().cloned().unwrap_or_default();
    if let Some(o) = over.as_object() { for (k, v) in o { m.insert(k.clone(), v.clone()); } }
    Value::Object(m)
}

/// A finished run as one line of training data (`--save`), with the tool definitions it was rendered with.
pub fn to_jsonl(msgs: &[Value]) -> String { json!({"messages": msgs, "tools": tools::definitions()}).to_string() }

/// Answer `question`, running the tools the model calls, for up to ROUNDS model turns.
/// `data` maps a tool name to its arguments (the `--data` file; `json!({})` for none); the model's arguments win.
/// `generate` turns a rendered prompt into the model's reply (up to its end token); returns the answer and the conversation.
pub fn run(tpl: &ChatTemplate, mem: &mut Memory, question: &str, data: &Value, mut generate: impl FnMut(&str) -> Result<String, String>, mut log: impl FnMut(&str)) -> Result<(String, Vec<Value>), String> {
    let tools = tools::definitions();
    let mut msgs = vec![json!({"role": "system", "content": system_prompt(mem, question)}), json!({"role": "user", "content": question})];
    for _ in 0..ROUNDS {
        let out = generate(&tpl.render(&Value::Array(msgs.clone()), Some(&tools), true)?)?;
        let calls = parse_calls(&out);
        if calls.is_empty() {
            let answer = out.trim().to_string();
            msgs.push(json!({"role": "assistant", "content": answer}));
            return Ok((answer, msgs));
        }
        log(&format!("model: {}", out.trim()));
        // prose before a <tool_call> is kept, so it is trained on too (the other formats are nothing but the call)
        let before = if out.contains("<tool_call>") { out.split("<tool_call>").next().unwrap_or("").trim() } else { "" };
        let tc: Vec<Value> = calls.iter().map(|c| json!({"type": "function", "function": {"name": c.name, "arguments": c.arguments}})).collect();
        msgs.push(json!({"role": "assistant", "content": before, "tool_calls": tc}));
        for c in &calls {
            let r = tools::call(&c.name, &merge(data, &c.name, &c.arguments), mem);
            log(&format!("tool {} {} -> {r}", c.name, c.arguments));
            msgs.push(json!({"role": "tool", "name": c.name, "content": r}));
        }
    }
    Err(format!("no final answer after {ROUNDS} rounds"))
}

#[test]
fn loop_runs_tools_then_answers() {
    let tpl = ChatTemplate::new("{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}", Default::default()).unwrap();
    let mut mem = Memory::in_memory();
    mem.add("rule", "Be brief").unwrap();
    let mut prompts = vec![];
    let replies = ["<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"37*91+12\"}}</tool_call>", "It is 3379."];
    let (ans, msgs) = run(&tpl, &mut mem, "What is 37*91+12?", &json!({}), |p| { prompts.push(p.to_string()); Ok(replies[prompts.len() - 1].to_string()) }, |_| {}).unwrap();
    assert_eq!(ans, "It is 3379.");
    assert!(prompts[0].contains("- Be brief") && prompts[1].ends_with("[tool]3379"));
    assert_eq!(msgs[2]["tool_calls"][0]["function"]["arguments"]["expression"], "37*91+12");
    assert_eq!(msgs.len(), 5);
    let looping = run(&tpl, &mut mem, "x", &json!({}), |_| Ok("<tool_call>{\"name\": \"now\"}</tool_call>".into()), |_| {});
    assert!(looping.is_err());
}
