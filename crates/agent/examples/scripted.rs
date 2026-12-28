//! An investigation end to end, with a stand-in for the model: read a `--data` file, run the loop, save the run
//! as training data, remember the verdict, and see it recalled on the next question. No model, no network.
//!
//!   cargo run --release -p owlore-agent --example scripted
use owlore_agent::{run, to_jsonl, Memory};
use owlore_core::chat::ChatTemplate;
use serde_json::{json, Value as J};

fn main() -> Result<(), String> {
    let dir = std::env::temp_dir().join(format!("owlore-scripted-{}", std::process::id())); std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (data_file, mem_file, runs) = (dir.join("token.json"), dir.join("memory.jsonl"), dir.join("runs.jsonl"));
    std::fs::write(&data_file, json!({
        "holder_map": {"supply": 1_000_000, "holders": [{"address": "pool", "balance": 400_000, "label": "pool"}, {"address": "a1", "balance": 120_000, "funded_by": "dev"},
            {"address": "a2", "balance": 110_000, "funded_by": "dev"}, {"address": "a3", "balance": 80_000, "funded_by": "dev"}, {"address": "c1", "balance": 30_000}], "rules": {"max_cluster": 25}},
        "liquidity_check": {"market_cap_usd": 500_000, "now": 1_000_000, "pools": [{"dex": "uni", "liquidity_usd": 60_000, "locked_pct": 100, "unlock_at": 1_000_000 + 90 * 86400}]},
        "deployer_trace": {"deployer": "dev", "launches": [{"token": "OLD", "liquidity_removed": true}]}}).to_string()).map_err(|e| e.to_string())?;

    let tpl = ChatTemplate::new(include_str!("../tests/chatml.jinja"), Default::default())?;
    let data: J = serde_json::from_str(&std::fs::read_to_string(&data_file).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut mem = Memory::open(&mem_file)?;
    mem.add("rule", "Pass when linked wallets hold more than 25%")?;
    // the stand-in model: call the three checks, then count the failed ones in the tool output it was shown
    let model = |p: &str| Ok(if !p.contains("<tool_response>") {
        "<tool_call>\n{\"name\": \"holder_map\", \"arguments\": {\"top\": 10}}\n</tool_call>\n<tool_call>\n{\"name\": \"liquidity_check\", \"arguments\": {}}\n</tool_call>\n<tool_call>\n{\"name\": \"deployer_trace\", \"arguments\": {}}\n</tool_call>".to_string()
    } else { format!("Pass. {} of 3 checks failed: three wallets funded by dev hold 31%, and the deployer pulled liquidity before.", p.matches("\"pass\":false").count()) });
    let (answer, msgs) = run(&tpl, &mut mem, "Check this token before I buy.", &data, model, |l| eprintln!("[{}]", l.chars().take(140).collect::<String>()))?;
    println!("answer: {answer}");
    std::fs::write(&runs, to_jsonl(&msgs) + "\n").map_err(|e| e.to_string())?;
    assert_eq!(answer, "Pass. 2 of 3 checks failed: three wallets funded by dev hold 31%, and the deployer pulled liquidity before.");
    assert_eq!(msgs.len(), 7); // system, user, the calls, three results, the verdict

    // the user's verdict goes to memory, and comes back on a question about the same deployer
    mem.add("verdict", "DEVCOIN passed: three dev-funded wallets hold 31% and the deployer pulled liquidity")?;
    let mut first = String::new();
    run(&tpl, &mut Memory::open(&mem_file)?, "Has this deployer pulled liquidity before?", &data, |p| { if first.is_empty() { first = p.into() } Ok("Yes, on DEVCOIN.".into()) }, |_| {})?;
    assert!(first.contains("Earlier, on similar questions:\n- DEVCOIN passed") && first.contains("The user's rules:\n- Pass when linked wallets"));
    println!("ok: the run was saved as training data and the verdict was recalled on the next question");
    std::fs::remove_dir_all(&dir).ok(); Ok(())
}
