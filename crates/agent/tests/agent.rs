use owlore_agent::{memory::Memory, parse_calls, run, to_jsonl, tools, Call};
use owlore_core::{chat::ChatTemplate, Tokenizer};
use serde_json::{json, Value as J};

// a ChatML template with tools, in the style of Qwen 2.5 (written for these tests)
const TPL: &str = include_str!("chatml.jinja");

/// A byte-level tokenizer with no merges: one id per byte, plus the two ChatML markers.
fn tok() -> Tokenizer {
    // GPT-2 bytes_to_unicode: printable bytes stand for themselves, the rest move to 256 and up
    let mut bs: Vec<u32> = (33..127).chain(161..173).chain(174..256).collect(); let (mut cs, mut n) = (bs.clone(), 256);
    for b in 0..256 { if !bs.contains(&b) { bs.push(b); cs.push(n); n += 1 } }
    let vocab: serde_json::Map<String, J> = bs.iter().zip(&cs).map(|(b, c)| (char::from_u32(*c).unwrap().to_string(), json!(b))).collect();
    Tokenizer::from_json(&json!({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
        "decoder": {"type": "ByteLevel"}, "added_tokens": [{"id": 256, "content": "<|im_start|>", "special": true}, {"id": 257, "content": "<|im_end|>", "special": true}]}).to_string()).unwrap()
}

fn holders() -> J {
    json!({"supply": 1_000_000, "holders": [
        {"address": "pool", "balance": 400_000, "label": "pool"},
        {"address": "a1", "balance": 120_000, "funded_by": "dev"}, {"address": "a2", "balance": 110_000, "funded_by": "dev"},
        {"address": "a3", "balance": 80_000, "funded_by": "dev"}, {"address": "b1", "balance": 40_000, "funded_by": "cex"},
        {"address": "c1", "balance": 30_000}, {"address": "c2", "balance": 20_000}]})
}
fn call(name: &str, a: &J) -> Result<J, String> { tools::research(name, a).unwrap() }

#[test]
fn holder_map_counts_clusters_and_excludes_pools() {
    let r = call("holder_map", &holders()).unwrap();
    assert_eq!(r["holders_counted"], 6);
    assert_eq!(r["largest"]["pct"], 12.0);
    assert_eq!(r["clusters"][0]["funded_by"], "dev"); assert_eq!(r["clusters"][0]["wallets"], 3); assert_eq!(r["clusters"][0]["pct"], 31.0);
    assert_eq!(r["excluded"]["pool"]["pct"], 40.0);
    assert_eq!(r["top_pct"], 40.0); // 12 + 11 + 8 + 4 + 3 + 2
    assert_eq!(r["pass"], false);
    let f: Vec<String> = r["flags"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
    assert!(f.iter().any(|x| x.contains("3 wallets funded by dev hold 31%")), "{f:?}");
    // the user's own thresholds replace the defaults
    let mut h = holders(); h["rules"] = json!({"max_wallet": 15, "max_cluster": 35, "max_top": 50});
    assert_eq!(call("holder_map", &h).unwrap()["pass"], true);
}

#[test]
fn liquidity_and_deployer_and_flows() {
    let l = call("liquidity_check", &json!({"market_cap_usd": 500_000, "now": 1_000_000,
        "pools": [{"dex": "uni", "liquidity_usd": 15_000, "locked_pct": 100, "unlock_at": 1_000_000 + 10 * 86400}, {"dex": "pan", "liquidity_usd": 5_000, "locked_pct": 0}]})).unwrap();
    assert_eq!(l["liquidity_usd"], 20000.0); assert_eq!(l["ratio_to_mcap_pct"], 4.0); assert_eq!(l["locked_pct"], 75.0); assert_eq!(l["first_unlock_in_days"], 10.0);
    assert_eq!(l["flags"].as_array().unwrap().len(), 3);

    let d = call("deployer_trace", &json!({"deployer": "dev", "launches": [
        {"token": "t1", "liquidity_removed": true}, {"token": "t2", "peak_mcap_usd": 1e6, "current_mcap_usd": 2e4},
        {"token": "t3", "peak_mcap_usd": 1e5, "current_mcap_usd": 9e4}, {"token": "t4", "peak_mcap_usd": 5e5, "current_mcap_usd": 1e3}]})).unwrap();
    assert_eq!(d["liquidity_pulled"], json!(["t1"])); assert_eq!(d["collapsed"], json!(["t2", "t4"])); assert_eq!(d["still_alive"], json!(["t3"]));
    assert_eq!(d["pass"], false);

    let f = call("flow_scan", &json!({"pools": ["pool"], "watch": ["a1", "a2"], "transfers": [
        {"from": "pool", "to": "a1", "amount": 100, "ts": 1}, {"from": "a1", "to": "pool", "amount": 60, "ts": 2},
        {"from": "a2", "to": "a1", "amount": 5, "ts": 3}, {"from": "x", "to": "y", "amount": 999, "ts": 4}]})).unwrap();
    assert_eq!(f["wallets"][0]["wallet"], "a2"); assert_eq!(f["wallets"][0]["net"], -5.0);
    assert_eq!(f["wallets"][1]["net"], 45.0); assert_eq!(f["selling"], json!(["a1"])); assert_eq!(f["largest_moves"][0]["amount"], 100.0);
    assert!(call("holder_map", &json!({"holders": []})).unwrap_err().contains("supply"));
    // the command-line entry: the tool's own arguments, or a whole data file
    let one: J = serde_json::from_str(&tools::run_tool("holder_map", &holders().to_string()).unwrap()).unwrap();
    let all: J = serde_json::from_str(&tools::run_tool("holder_map", &json!({"holder_map": holders()}).to_string()).unwrap()).unwrap();
    assert_eq!(one, all); assert_eq!(one["top_pct"], 40.0);
    assert!(tools::run_tool("nope", "{}").is_err() && tools::run_tool("holder_map", "{").is_err());
    let defs = tools::definitions(); let names: Vec<&str> = defs.as_array().unwrap().iter().map(|t| t["function"]["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["holder_map", "liquidity_check", "deployer_trace", "flow_scan", "calculator", "now", "remember", "recall"]);
    let mut m = Memory::in_memory(); // a bad call comes back to the model as an error, not a crash
    assert_eq!(tools::call("liquidity_check", &json!({"pools": []}), &mut m), r#"{"error":"missing \"market_cap_usd\""}"#);
}

#[test]
fn parse_calls_in_every_format() {
    let q = "I'll check.\n<tool_call>\n{\"name\": \"holder_map\", \"arguments\": {\"top\": 20}}\n</tool_call>\n<tool_call>\n{\"name\": \"liquidity_check\", \"arguments\": \"{\\\"now\\\": 5}\"}\n</tool_call>";
    let c = parse_calls(q);
    assert_eq!(c.len(), 2); assert_eq!(c[0].name, "holder_map"); assert_eq!(c[0].arguments, json!({"top": 20})); assert_eq!(c[1].arguments, json!({"now": 5}));
    let m = parse_calls("[TOOL_CALLS] [{\"name\": \"deployer_trace\", \"arguments\": {\"deployer\": \"0xab\"}}]");
    assert_eq!(m, vec![Call { name: "deployer_trace".into(), arguments: json!({"deployer": "0xab"}) }]);
    let l = parse_calls("<|python_tag|>{\"name\": \"flow_scan\", \"parameters\": {\"since\": 1}}");
    assert_eq!(l[0].name, "flow_scan"); assert_eq!(l[0].arguments, json!({"since": 1}));
    assert!(parse_calls("Pass: three linked wallets hold 31%.").is_empty());
    assert!(parse_calls("{\"verdict\": \"pass\"}").is_empty());
}

#[test]
fn memory_keeps_rules_and_recalls_by_words() {
    let p = std::env::temp_dir().join(format!("owlore-mem-{}.jsonl", std::process::id())); std::fs::remove_file(&p).ok();
    let mut m = Memory::open(&p).unwrap();
    m.add("rule", "Pass when linked wallets hold more than 20%").unwrap();
    m.add("verdict", "PEPE2 passed: deployer pulled liquidity twice before").unwrap();
    m.add("verdict", "ORCA looked fine: liquidity locked for a year").unwrap();
    let m2 = Memory::open(&p).unwrap(); // read back from disk
    assert_eq!(m2.rules().len(), 1);
    assert_eq!(m2.recall("did this deployer pull liquidity before?", 1), ["PEPE2 passed: deployer pulled liquidity twice before"]);
    assert!(owlore_agent::system_prompt(&m2, "deployer liquidity").contains("Pass when linked wallets hold more than 20%"));
    std::fs::remove_file(&p).ok();
}

#[test]
fn the_loop_runs_tools_and_its_transcript_trains_only_the_agent() {
    let tok = tok(); let tpl = ChatTemplate::new(TPL, Default::default()).unwrap();
    let mut mem = Memory::in_memory(); mem.add("rule", "Pass when linked wallets hold more than 20%").unwrap();
    // a scripted model: first a tool call, then an answer that uses the tool's numbers
    let script = ["Checking.\n<tool_call>\n{\"name\": \"holder_map\", \"arguments\": {\"top\": 10}}\n</tool_call>",
                  "Pass. Three wallets funded by dev hold 31%, over your 20% rule."];
    let mut prompts = vec![]; let mut seen = vec![];
    let (answer, msgs) = run(&tpl, &mut mem, "Check this token", &json!({"holder_map": holders()}), |p| { prompts.push(p.to_string()); Ok(script[prompts.len() - 1].to_string()) },
        |l| if l.starts_with("tool ") { seen.push(l.to_string()) }).unwrap();
    assert_eq!(seen.len(), 1); assert!(seen[0].starts_with("tool holder_map {\"top\":10} -> ") && seen[0].contains("\"pct\":31.0"), "{seen:?}");
    assert_eq!(answer, "Pass. Three wallets funded by dev hold 31%, over your 20% rule.");
    assert_eq!(msgs[2]["content"], "Checking.");
    assert!(prompts[0].contains("Pass when linked wallets hold more than 20%"), "the user's rule is in the prompt");
    assert!(prompts[0].contains("\"name\": \"holder_map\""), "the tool definitions are in the prompt");
    assert!(prompts[1].contains("<tool_response>") && prompts[1].contains("\"pct\":31.0"), "the tool result is fed back");
    // the saved line is a training example: the tool call and the answer are trained, the question and the tool output are not
    let line: J = serde_json::from_str(&to_jsonl(&msgs)).unwrap();
    let (ids, mask) = tpl.conversation(&tok, &line["messages"], Some(&line["tools"])).unwrap();
    let trained: Vec<u32> = ids.iter().zip(&mask).filter(|x| *x.1).map(|x| *x.0).collect();
    let tt = tok.decode(&trained);
    assert!(tt.contains("Checking.") && tt.contains("\"name\": \"holder_map\"") && tt.contains("Pass. Three wallets funded by dev hold 31%"), "{tt}");
    assert!(!tt.contains("tool_response") && !tt.contains("Check this token") && !tt.contains("funded_by") && !tt.contains("research agent"), "{tt}");
}
