mod cmds;
mod engine;
mod export;
mod pay;
mod serve;
mod studio;
mod train;
mod tui;

use engine::Engine;
use owlore_agent::{tools, Memory};
use owlore_core::{generate::Sampler, Res};
use serde_json::{json, Value};
use std::io::Write;

const HELP: &str = "owlore: run, serve and fine-tune small language models

<model> is a folder (config.json, tokenizer.json, safetensors) or a Hugging Face id like Qwen/Qwen2.5-0.5B,
downloaded to models/ the first time (set HF_TOKEN for gated models).

  owlore generate <model> --prompt TEXT [--chat [--system TEXT]] [--max 256] [--temp 0.8] [--top-k 50] [--top-p 0.95] [--repeat 1.1] [--seed S]
  owlore                                the terminal interface: pick a model, talk, /fix its answer, /teach it
  owlore chat <model> [--system TEXT] [--plain]   the same with this model open; --plain for bare lines
  owlore serve <model> [--port 8080] [--host 127.0.0.1] [--api-key KEY] [--cors]   a chat page and an OpenAI-style API
      --site site                      the web pages of a folder instead: teach, train and export from the browser
      --price 10 --pay-to 0xWALLET --token 0xTOKEN [--rpc URL] [--chain-id 57073] [--ledger FILE]
                                       charge per answer in an ERC-20 token, paid straight to your wallet
  owlore agent <model> \"question\" [--memory memory.jsonl] [--save runs.jsonl] [--max 512]
  owlore agent <model> --data token.json [--ask TEXT]   the research agent on a token's data
  owlore tools | owlore tool <name> <args.json>   list the agent's tools, or run one
  owlore check <token> [--rule wallet=3,top=25] [--block N] [--json]   read a token on Ink, now or as it stood
                                       at a block, and check it against your rules
  owlore watch [--all]                  read every new launch on Hookit, and print the ones you would keep
  owlore remember \"text\" [--rule | --verdict] [--memory memory.jsonl]
  owlore train <model> <data .txt|.jsonl|x-archive.zip> [options]   (owlore train for the options)
  owlore export <model> [--adapter DIR] (--merged DIR | --gguf FILE [--weights f16|q8|q4|f32])
  owlore pull <org/model> [--dir models]
  owlore info <model>
  owlore eval <model> <text file> [--adapter DIR] [--seq 128]   loss and perplexity on a text
  owlore tokenize <model> <text>                 show how text is cut into tokens
  owlore predict <model> [--adapter DIR] --prompt TEXT [--top 10]   next-token probabilities
  owlore bench <model> [--seq 256] [--batch 4] [--lora 16] [--steps 5] [--full] [--scratch]
  owlore gpu-info
  owlore pc [--json]                    can this computer train an AI, and how large a one? about fifteen seconds
  owlore 3d (make | new | render | film | export | cut | check | words)   make things in 3D from a text: pictures, films, models
  owlore chat-text <model> <messages.json>       a conversation as the model reads it, with what training counts between ⟦ ⟧
  owlore update                         install the latest release over this program
  owlore version
  owlore help

--temp 0 is greedy. generate, chat, serve and agent take --adapter DIR (a trained LoRA adapter, PEFT folder)
and --gpu [--weights f16|q8|q4|f32] (or OWLORE_DEVICE=gpu, OWLORE_WEIGHTS=q4) to run on the graphics card.
";

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let rest = a.get(1..).unwrap_or(&[]);
    // on its own, or for a chat, in a terminal: the full interface; piped, or with --plain, the simple one
    let first = a.first().map(String::as_str);
    if first == Some("3d") { return owlore_3d::cli::run("owlore 3d", rest.to_vec()) }
    if (first.is_none() || first == Some("chat")) && tui::wanted() && !has(&a, "--plain") {
        let r = (|| -> Res<()> { tui::run(tui::Start { model: pos(rest).first().copied(), adapter: opt(rest, "--adapter"), system: opt(rest, "--system"), temp: num(rest, "--temp", 0.7)?, max: num(rest, "--max", 1024)?, plain: false }) })();
        if let Err(e) = r { eprintln!("error: {e}"); std::process::exit(1) } return;
    }
    let r = match first {
        Some("generate") => generate(rest),
        Some("chat") => chat(rest),
        Some("serve") => serve::main(rest),
        Some("agent") => agent(rest),
        Some("tools") => { println!("{}", serde_json::to_string_pretty(&tools::definitions()).unwrap()); Ok(()) }
        Some("tool") => match pos(rest)[..] {
            [name, file] => std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}")).and_then(|j| tools::run_tool(name, &j)).map(|o| println!("{o}")),
            _ => Err("usage: owlore tool <name> <args.json>".into()),
        },
        Some("remember") => remember(rest),
        Some("check") => check(rest),
        Some("watch") => watch(rest),
        Some("pc") => cmds::pc(rest),
        Some("chat-text") => cmds::chat_text(rest),
        Some("update") => cmds::update(),
        Some("version" | "--version" | "-V") => { println!("owlore {}", env!("CARGO_PKG_VERSION")); Ok(()) }
        Some("train") => train::main(rest),
        Some("pull") => cmds::pull(rest),
        Some("info") => cmds::info(rest),
        Some("eval") => cmds::eval(rest),
        Some("tokenize") => cmds::tokenize(rest),
        Some("predict") => cmds::predict(rest),
        Some("bench") => cmds::bench(rest),
        Some("gpu-info") => cmds::gpu_info(),
        Some("export") => export::main(rest),
        None if !tui::wanted() => tui::run(tui::Start { model: None, adapter: None, system: None, temp: 0.7, max: 1024, plain: true }),
        None | Some("help" | "--help" | "-h") => { print!("{HELP}"); Ok(()) }
        Some(c) => Err(format!("unknown command '{c}'; see `owlore help`")),
    };
    if let Err(e) = r { eprintln!("error: {e}"); std::process::exit(1) }
}

/// The value after flag `k`.
pub fn opt<'a>(a: &'a [String], k: &str) -> Option<&'a str> { a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map(String::as_str) }
/// Flags that take no value, so the word after them is not theirs.
const BARE: [&str; 11] = ["--json", "--all", "--chat", "--gpu", "--cpu", "--full", "--per-line", "--rule", "--verdict", "--cors", "--scratch"];
pub fn has(a: &[String], k: &str) -> bool { a.iter().any(|x| x == k) }
pub fn num<T: std::str::FromStr>(a: &[String], k: &str, default: T) -> Res<T> { opt(a, k).map_or(Ok(default), |v| v.parse().map_err(|_| format!("{k}: bad value '{v}'"))) }
/// `--gpu` (or OWLORE_DEVICE=gpu) runs on the GPU; `--weights f32|f16|q8|q4` (default f16) is how the weights are stored there.
pub fn gpu_fmt(a: &[String]) -> Res<Option<owlore_gpu::WFmt>> {
    use owlore_gpu::WFmt;
    if has(a, "--cpu") || !(has(a, "--gpu") || std::env::var("OWLORE_DEVICE").is_ok_and(|v| v == "gpu")) { return Ok(None) }
    let w = opt(a, "--weights").map(String::from).or(std::env::var("OWLORE_WEIGHTS").ok()).unwrap_or("f16".into());
    Ok(Some(match w.as_str() { "f32" => WFmt::F32, "f16" => WFmt::F16, "q8" => WFmt::Q8, "q4" => WFmt::Q4, _ => return Err(format!("--weights {w}: use f32, f16, q8 or q4")) }))
}
/// The system message first, when `--system` gives one.
fn with_system(a: &[String], mut msgs: Vec<Value>) -> Vec<Value> { if let Some(s) = opt(a, "--system") { msgs.insert(0, json!({"role": "system", "content": s})) } msgs }

/// Positional arguments come before the first flag.
pub fn pos(a: &[String]) -> Vec<&str> {
    let mut v = vec![]; let mut i = 0;
    while i < a.len() { if a[i].starts_with("--") { if !BARE.contains(&a[i].as_str()) { i += 1 } } else { v.push(a[i].as_str()) } i += 1 }
    v
}

fn sampler(a: &[String]) -> Res<(Sampler, u64)> {
    let d = Sampler::default();
    let s = Sampler { temperature: num(a, "--temp", d.temperature)?, top_k: num(a, "--top-k", d.top_k)?, top_p: num(a, "--top-p", d.top_p)?, repeat_penalty: num(a, "--repeat", d.repeat_penalty)? };
    let clock = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    Ok((s, num(a, "--seed", clock)?))
}

fn print(t: &str) -> bool { print!("{t}"); std::io::stdout().flush().is_ok() }

fn generate(a: &[String]) -> Res<()> {
    let dir = &cmds::resolve(pos(a).first().ok_or("usage: owlore generate <model> --prompt TEXT")?)?;
    let prompt = opt(a, "--prompt").ok_or("--prompt TEXT is required")?;
    let (s, seed) = sampler(a)?;
    let e = Engine::load(dir.as_path(), opt(a, "--adapter").map(std::path::Path::new), gpu_fmt(a)?)?;
    let ids = if has(a, "--chat") { e.chat_ids(&Value::Array(with_system(a, vec![json!({"role": "user", "content": prompt})])), None)? } else { e.tok.encode(prompt, true)? };
    e.run(&ids, num(a, "--max", 256)?, &s, seed, &[], print);
    println!();
    Ok(())
}

fn chat(a: &[String]) -> Res<()> {
    let dir = &cmds::resolve(pos(a).first().ok_or("usage: owlore chat <model>")?)?;
    let (s, mut seed) = sampler(a)?;
    let max = num(a, "--max", 512)?;
    let e = Engine::load(dir.as_path(), opt(a, "--adapter").map(std::path::Path::new), gpu_fmt(a)?)?;
    let mut msgs: Vec<Value> = vec![];
    eprintln!("chatting with {} (Ctrl+Z/Ctrl+D then Enter to quit)", e.name);
    loop {
        print!("\n> "); std::io::stdout().flush().ok();
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line).map_err(|e| e.to_string())? == 0 { return Ok(()) }
        if line.trim().is_empty() { continue }
        msgs.push(json!({"role": "user", "content": line.trim()}));
        // the engine keeps what it has read, so only the new turn is read
        let o = e.run(&e.chat_ids(&Value::Array(with_system(a, msgs.clone())), None)?, max, &s, seed, &[], print);
        println!();
        msgs.push(json!({"role": "assistant", "content": o.text}));
        seed = seed.wrapping_add(1);
    }
}

fn memory(a: &[String]) -> Res<Memory> { Memory::open(opt(a, "--memory").unwrap_or("memory.jsonl")) }

fn remember(a: &[String]) -> Res<()> {
    let text = *pos(a).first().ok_or("usage: owlore remember \"text\" [--rule | --verdict]")?;
    let kind = if has(a, "--rule") { "rule" } else if has(a, "--verdict") { "verdict" } else { "note" };
    memory(a)?.add(kind, text)?;
    println!("saved {kind}");
    Ok(())
}

/// A token, read on the chain and checked against the rules kept in the home folder: `owlore check 0x…`.
fn check(a: &[String]) -> Res<()> {
    use owlore_agent::{chain, judge::Desk};
    let mut d = Desk::open(&tui::home());
    for r in opt(a, "--rule").into_iter().flat_map(|r| r.split(',')) { let (k, v) = r.split_once('=').ok_or("--rule looks like wallet=3,top=25")?; d.rules.set(k.trim(), v.trim().trim_end_matches('%').parse().map_err(|_| "a rule needs a number")?)? }
    let token = pos(a).first().copied().ok_or("usage: owlore check <token contract> [--rule wallet=3] [--block N] [--json]")?; let json = has(a, "--json");
    let at = opt(a, "--block").map(|b| b.replace(',', "").parse::<u64>().map_err(|_| "--block needs the number of a block")).transpose()?;
    let r = chain::check_at(&chain::Http::new(&d.key()), token, &d.rules, at, &mut |s| if !json { eprintln!("reading {s}…") })?;
    d.file(&r.to_json()).ok();
    if json { println!("{}", serde_json::to_string_pretty(&r.to_json()).unwrap()) } else { print!("\n{}\n{}\n\nRead at block {n}. Anybody gets the same: owlore check {} --block {n}\n", r.text(), r.verdict(), r.address, n = r.facts["block"]) }
    Ok(())
}

/// Every new launch of Hookit, one line for each token the user would keep, or for all of them. Runs until Ctrl+C.
fn watch(a: &[String]) -> Res<()> {
    use owlore_agent::{chain::Http, judge::Desk, watch::Watch}; let mut w = Watch::default(); let mut told = 0;
    eprintln!("Watching the launches on Hookit. Ctrl+C stops.");
    loop {
        let d = Desk::open(&tui::home()); let s = |j: &Value, k: &str| j[k].as_str().unwrap_or("").to_string();
        let r = w.step(&Http::new(&d.key()), &d, &mut |j| { print(&format!("{}  {} ({})  {}\n", s(&j, "address"), s(&j, "name"), s(&j, "symbol"), s(&j, "verdict"))); });
        if w.read > told && (has(a, "--all") || w.read >= told + 10) { told = w.read; eprintln!("{} read, {} for you", w.read, w.called) }
        std::thread::sleep(std::time::Duration::from_secs(match r { Ok(true) => 2, Ok(false) => 30, Err(e) => { eprintln!("{e}. Trying again in a minute."); 60 } }))
    }
}

fn agent(a: &[String]) -> Res<()> {
    let usage = "usage: owlore agent <model> (\"question\" | --ask TEXT) [--data FILE] [--memory FILE] [--save FILE]";
    let p = pos(a); let dir = cmds::resolve(p.first().ok_or(usage)?)?;
    let question = opt(a, "--ask").or(p.get(1).copied()).ok_or(usage)?;
    let data: Value = match opt(a, "--data") { Some(f) => serde_json::from_str(&std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?).map_err(|e| format!("{f}: {e}"))?, None => json!({}) };
    let max = num(a, "--max", 512)?;
    let mut mem = memory(a)?;
    let e = Engine::load(dir.as_path(), opt(a, "--adapter").map(std::path::Path::new), gpu_fmt(a)?)?;
    let tpl = e.tpl.as_ref().ok_or("this model has no chat template")?;
    let gen = |p: &str| Ok(e.run(&e.tok.encode(p, false)?, max, &Sampler::greedy(), 0, &[], |_| true).text);
    let (answer, msgs) = owlore_agent::run(tpl, &mut mem, question, &data, gen, |l| eprintln!("[{l}]"))?;
    println!("{answer}");
    if let Some(f) = opt(a, "--save") {
        let line = owlore_agent::to_jsonl(&msgs) + "\n";
        std::fs::OpenOptions::new().create(true).append(true).open(f).and_then(|mut w| w.write_all(line.as_bytes())).map_err(|e| format!("{f}: {e}"))?;
    }
    Ok(())
}
