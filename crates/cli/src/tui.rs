//! `owlore` on its own, or `owlore chat <model>` in a terminal: pick a model with the arrows, talk to it, write the
//! answer it should have given, and it learns it on the spot. Chats, downloads and trained versions live in the
//! same folders as the desktop app (see `home`). Piped input, or --plain, gets bare lines instead.
use crossterm::{cursor, event::{self, Event, KeyCode, KeyEventKind, KeyModifiers}, execute, style::{Color, Stylize}, terminal::{self, Clear, ClearType}};
use owlore_agent::{chain::{self, Report}, judge::{self, Desk}};
use owlore_core::{chat::ChatTemplate, export, generate::{Rng, Sampler}, gguf, lesson::{self, Lessons, Now}, model::Kv, train::{prefill, Lora}, Model, Res, Tokenizer};
use serde_json::{json, Value};
use std::{fs, io::{stdout, IsTerminal, Write}, path::{Path, PathBuf}, sync::{mpsc, Mutex}, time::{Duration, SystemTime, UNIX_EPOCH}};

const HOT: Color = Color::Rgb { r: 255, g: 122, b: 40 }; const DIM: Color = Color::Rgb { r: 139, g: 142, b: 150 }; const OK: Color = Color::Rgb { r: 76, g: 195, b: 138 };

/// The folder the terminal and the desktop app share: OWLORE_HOME, else the system's app data folder.
pub fn home() -> PathBuf {
    if let Ok(h) = std::env::var("OWLORE_HOME") { return h.into() }
    let env = |k: &str| std::env::var(k).ok().map(PathBuf::from);
    if cfg!(windows) { env("APPDATA").unwrap_or(".".into()).join("Owlore") }
    else if cfg!(target_os = "macos") { env("HOME").unwrap_or(".".into()).join("Library/Application Support/Owlore") }
    else { env("XDG_DATA_HOME").or(env("HOME").map(|h| h.join(".local/share"))).unwrap_or(".".into()).join("owlore") }
}
/// True when both ends are a terminal, so the full interface can run.
pub fn wanted() -> bool { stdout().is_terminal() && std::io::stdin().is_terminal() }
fn color() -> bool { std::env::var("NO_COLOR").map_or(true, |v| v.is_empty()) }
fn paint(s: &str, c: Color) -> String { if color() { s.with(c).to_string() } else { s.to_string() } }
pub fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64) }
pub fn read_json(p: &Path) -> Value { fs::read_to_string(p).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(Value::Null) }
fn ask(prompt: &str) -> Option<String> {
    print!("{prompt}"); stdout().flush().ok(); let mut l = String::new();
    match std::io::stdin().read_line(&mut l) { Ok(0) | Err(_) => None, Ok(_) => Some(l.trim_end_matches(['\r', '\n']).to_string()) }
}

/// One thing to talk to: a model folder, or a version trained on top of one.
#[derive(Clone)] struct Choice { label: String, dir: PathBuf, run: Option<PathBuf> }
fn choices() -> Vec<Choice> {
    let mut v = vec![]; let h = home();
    for base in [h.join("models"), PathBuf::from("models")] {
        for e in fs::read_dir(&base).into_iter().flatten().flatten() { if e.path().join("config.json").exists() { v.push(Choice { label: e.file_name().to_string_lossy().replace("--", "/"), dir: e.path(), run: None }) } }
    }
    for e in fs::read_dir(h.join("runs")).into_iter().flatten().flatten() {
        let log = read_json(&e.path().join("train_log.json"));
        if let (Some(t), Some(b)) = (log["title"].as_str(), log["base"].as_str()) { if Path::new(b).join("config.json").exists() { v.push(Choice { label: format!("{t}  (yours, {} lessons)", log["lessons"]), dir: b.into(), run: Some(e.path()) }) } }
    }
    v
}
/// Arrows and Enter in a terminal, a number otherwise. The last line offers a download by Hugging Face id.
fn pick(items: &[String], plain: bool) -> Option<usize> {
    if plain {
        for (i, s) in items.iter().enumerate() { println!("  {}. {s}", i + 1) }
        // a contract or a token command can come here too, before any model is open
        loop { let a = ask("number: ")?; let a = a.trim(); let (c, arg) = a.split_once(' ').map_or((a, ""), |(c, b)| (c, b.trim())); if !a.contains(' ') && judge::find_address(a).is_some() { check(a) } else if !token(c, arg) { return a.parse::<usize>().ok().filter(|n| (1..=items.len()).contains(n)).map(|n| n - 1) } }
    }
    let (mut at, mut paste) = (0, String::new()); terminal::enable_raw_mode().ok()?; let mut out = stdout();
    let draw = |at: usize, out: &mut std::io::Stdout| { for (i, s) in items.iter().enumerate() { let l = if i == at { paint(&format!("› {s}"), HOT) } else { format!("  {s}") }; write!(out, "{l}\r\n").ok(); } out.flush().ok(); };
    draw(at, &mut out);
    let r = loop {
        if let Ok(Event::Key(k)) = event::read() {
            if k.kind != KeyEventKind::Press { continue }
            // a contract pasted here is a token to check; terminals paste it key by key
            if let KeyCode::Char(c) = k.code { if !paste.is_empty() || c == '0' { paste.push(c); if judge::find_address(&paste).is_some() { check(&std::mem::take(&mut paste)); draw(at, &mut out) } else if paste.len() > 42 { paste.clear() } continue } }
            match k.code { KeyCode::Up => at = (at + items.len() - 1) % items.len(), KeyCode::Down => at = (at + 1) % items.len(), KeyCode::Enter => break Some(at), KeyCode::Esc | KeyCode::Char('q') => break None, _ => continue }
            execute!(out, cursor::MoveUp(items.len() as u16)).ok(); draw(at, &mut out);
        }
    };
    terminal::disable_raw_mode().ok(); r
}

/// The open model: base weights with the trained adapter folded in or taken out, so `/base` can answer without it.
struct Open { name: String, dir: PathBuf, m: Model, tok: Tokenizer, tpl: Option<ChatTemplate>, stops: Vec<u32>, lora: Option<Lora>, on: bool, run: Option<PathBuf>, title: Option<String>, kv: Kv, cached: Vec<u32> }
impl Open {
    fn load(c: &Choice) -> Res<Open> {
        eprintln!("{}", paint(&format!("opening {}…", c.label), DIM));
        let (mut m, tok) = owlore_core::load(&c.dir)?; let tpl = ChatTemplate::from_dir(&c.dir)?;
        let stops = crate::engine::end_tokens(&c.dir, &m.cfg.eos, &tok);
        let lora = c.run.as_ref().map(|r| export::load_adapter(&m, r)).transpose()?; if let Some(l) = &lora { l.merge_into(&mut m) }
        let title = c.run.as_ref().and_then(|r| read_json(&r.join("train_log.json"))["title"].as_str().map(String::from));
        let kv = Kv::new(&m);
        Ok(Open { name: c.dir.file_name().map_or("model".into(), |n| n.to_string_lossy().rsplit("--").next().unwrap_or("model").to_string()), dir: c.dir.clone(), m, tok, tpl, stops, on: lora.is_some(), lora, run: c.run.clone(), title, kv, cached: vec![] })
    }
    /// Fold the adapter in or take it out (taking out adds the adapter with its sign turned).
    fn adapter(&mut self, on: bool) {
        if on == self.on { return } let Some(l) = &self.lora else { return };
        crate::engine::fold(l, &mut self.m, on);
        self.on = on; self.kv = Kv::new(&self.m); self.cached.clear();
    }
    /// A reply to `msgs`, printed as it comes; only what the cache does not hold yet is read.
    fn reply(&mut self, msgs: &[Value], temp: f32, max: usize) -> Res<String> {
        let ids = match &self.tpl { Some(t) => self.tok.encode(&t.render(&json!(msgs), None, true)?, false)?, None => self.tok.encode(msgs.last().and_then(|m| m["content"].as_str()).unwrap_or(""), true)? };
        if ids.is_empty() { return Ok(String::new()) }
        let keep = self.cached.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        self.cached.truncate(keep); self.kv.truncate(&self.m, keep);
        let mut lg = if keep == 0 && ids.len() <= 2048 { self.cached = ids.clone(); prefill(&self.m, &ids, &mut self.kv) } else { let mut l = vec![]; for &t in &ids[keep..] { self.cached.push(t); l = self.m.step(t, &mut self.kv) } l };
        let s = Sampler { temperature: temp, ..Sampler::default() }; let mut rng = Rng::new(now()); let (mut seen, mut out, mut sent) = (ids.clone(), vec![], 0);
        for _ in 0..max {
            let t = s.pick(&mut lg, &seen, &mut rng); if self.stops.contains(&t) { break }
            out.push(t); seen.push(t); let text = self.tok.decode(&out); let safe = text.trim_end_matches('\u{FFFD}').len();
            if safe > sent { print!("{}", &text[sent..safe]); stdout().flush().ok(); sent = safe }
            self.cached.push(t); lg = self.m.step(t, &mut self.kv);
        }
        println!(); Ok(self.tok.decode(&out))
    }
    fn label(&self) -> String { self.title.clone().unwrap_or(self.name.clone()) }
}

/// The picture of a lesson: a column per layer, a row per matrix, brighter where the answer moved it more.
fn picture(lora: &Lora) -> String {
    let v = lesson::moved(lora); let layers = v.len() / 7; let mut s = String::new();
    let (lo, hi) = v.iter().filter(|x| **x > 0.0).fold((f32::MAX, 0f32), |(a, b), &x| (a.min(x), b.max(x))); let span = (hi - lo).max(1e-12);
    for (r, n) in ["q", "k", "v", "o", "gate", "up", "down"].iter().enumerate() {
        s += &paint(&format!("{n:>5} "), DIM);
        for l in 0..layers {
            let k = if v[l * 7 + r] > 0.0 { ((v[l * 7 + r] - lo) / span).clamp(0.0, 1.0) } else { 0.0 };
            s += &if color() { let g = (40.0 + 215.0 * k) as u8; "█".with(Color::Rgb { r: g, g: (g as f32 * 0.48) as u8, b: (g as f32 * 0.16) as u8 }).to_string() } else { [" ", "░", "▒", "▓", "█"][(k * 4.0).round() as usize].to_string() };
        }
        s += "\n";
    }
    s
}

pub struct Start<'a> { pub model: Option<&'a str>, pub adapter: Option<&'a str>, pub system: Option<&'a str>, pub temp: f32, pub max: usize, pub plain: bool }

const HINTS: &str = "/fix  write the answer it should have given    /teach (or Enter on an empty line)  learn your corrections
/again  ask the last question in a new chat   /base  hear the model from before your training
/chats /new /model /name /system /temp /export   /quit
/check 0x…  check a token on Ink (or paste its contract)   /keep, /pass [why]  your call on it, to learn how you judge
/rules  what you accept in a token   /rule wallet 3  change one   /key KEY  your Blockscout key (empty removes it)";

pub fn run(st: Start) -> Res<()> {
    let h = home(); for d in ["models", "runs", "chats"] { fs::create_dir_all(h.join(d)).ok(); }
    #[cfg(windows)] // turns the colours on in the old console; other systems have them
    if color() { let _ = crossterm::ansi_support::supports_ansi(); }
    println!("{}  {}", paint("owlore", HOT).bold(), paint("talk to a model, correct it, and it learns", DIM));
    let mut o = match st.model {
        Some(m) => Open::load(&Choice { label: m.into(), dir: crate::cmds::resolve(m)?, run: st.adapter.map(PathBuf::from) })?,
        None => choose(st.plain)?.ok_or("no model chosen")?,
    };
    let (mut temp, mut system) = (st.temp, st.system.map(String::from));
    let mut chat = Chat::new(&o); let mut last_q: Option<Value> = None;
    println!("{}\n{}", paint(&format!("talking to {}", o.label()), OK), paint(HINTS, DIM));
    loop {
        let Some(line) = ask(&format!("\n{} ", paint("›", HOT))) else { return Ok(()) };
        let line = line.trim();
        let (cmd, arg) = line.split_once(' ').map_or((line, ""), |(a, b)| (a, b.trim()));
        match cmd {
            "/quit" | "/exit" => return Ok(()),
            "/help" => println!("{}", paint(HINTS, DIM)),
            "/temp" => match arg.parse::<f32>() { Ok(t) if t >= 0.0 => { temp = t; println!("temperature {t}") } _ => println!("/temp 0.7 (0 always picks the likeliest word)") },
            "/system" => { system = (!arg.is_empty()).then(|| arg.to_string()); println!("{}", if system.is_some() { "role set for the next answers" } else { "role cleared" }) }
            "/name" => match (&o.run, arg) { (None, _) => println!("teach it something first: a name goes to a version of yours"), (_, "") => println!("/name My helper"), (Some(r), t) => { let p = r.join("train_log.json"); let mut v = read_json(&p); v["title"] = json!(t); fs::write(&p, serde_json::to_string_pretty(&v).unwrap()).map_err(|e| e.to_string())?; o.title = Some(t.into()); println!("named {t}") } },
            "/new" => { chat = Chat::new(&o); println!("new chat") }
            "/model" => if let Some(n) = choose(st.plain)? { o = n; chat = Chat::new(&o); println!("{}", paint(&format!("talking to {}", o.label()), OK)) },
            "/chats" => {
                let mut list: Vec<Value> = fs::read_dir(h.join("chats")).into_iter().flatten().flatten().map(|e| read_json(&e.path())).filter(|c| c["messages"].is_array()).collect();
                list.sort_by_key(|c| std::cmp::Reverse(c["id"].as_str().unwrap_or("").to_string()));
                if list.is_empty() { println!("no saved chats yet"); continue }
                if let Some(i) = pick(&list.iter().map(|c| c["title"].as_str().unwrap_or("chat").to_string()).collect::<Vec<_>>(), st.plain) {
                    chat = Chat::from(&list[i]); for m in &chat.msgs { println!("{} {}", paint(if m["role"] == "user" { "you" } else { "model" }, DIM), m["content"].as_str().unwrap_or("")) }
                }
            }
            "/again" => match chat.msgs.iter().rev().find(|m| m["role"] == "user").cloned().or(last_q.clone()) {
                None => println!("nothing asked yet"),
                Some(q) => { chat = Chat::new(&o); println!("{} {}", paint("you", DIM), q["content"].as_str().unwrap_or("")); say(&mut o, &mut chat, q, &system, temp, st.max, &h)? }
            },
            "/base" => match (chat.msgs.iter().rev().find(|m| m["role"] == "user").cloned().or(last_q.clone()), o.lora.is_some()) {
                (None, _) => println!("nothing asked yet"), (_, false) => println!("this is the model before any training already"),
                (Some(q), true) => { o.adapter(false); println!("{}", paint("before your training:", DIM)); let r = o.reply(&with_system(&system, vec![q]), temp, st.max); o.adapter(true); r?; }
            },
            "/fix" => match chat.msgs.iter().rposition(|m| m["role"] == "assistant") {
                None => println!("ask something first, then fix its answer"),
                Some(i) => {
                    let right = if arg.is_empty() { ask(&format!("{} ", paint("the right answer ›", HOT))).unwrap_or_default() } else { arg.to_string() };
                    if right.trim().is_empty() { continue }
                    chat.msgs[i] = json!({"role": "assistant", "content": right.trim(), "weight": 1}); chat.save(&h)?; o.cached.clear();
                    println!("{}", paint("noted. /teach (or Enter on an empty line) to learn it", OK));
                }
            },
            "/teach" | "" => if chat.msgs.iter().any(|m| m["weight"] == 1) { last_q = chat.msgs.iter().rev().find(|m| m["role"] == "user").cloned(); teach(&mut o, &chat, &h)?; chat = Chat::new(&o) } else if cmd == "/teach" { println!("/fix an answer first") },
            "/export" => {
                let out = PathBuf::from(if arg.is_empty() { format!("{}.gguf", o.label().replace(' ', "-")) } else { arg.to_string() });
                o.adapter(true); gguf::write(&o.m, &o.tok, &o.dir, &out, gguf::GFmt::Q8, &o.label())?;
                let mf = out.with_file_name("Modelfile"); if !mf.exists() { fs::write(&mf, format!("FROM ./{}\n", out.file_name().unwrap().to_string_lossy())).ok(); }
                println!("{}", paint(&format!("wrote {} (for Ollama: ollama create mine -f {})", out.display(), mf.display()), OK));
            }
            c if token(c, arg) => {}
            c if c.starts_with('/') => println!("unknown command; /help"),
            _ if !line.contains(' ') && judge::find_address(line).is_some() => check(line),
            _ => say(&mut o, &mut chat, json!({"role": "user", "content": line}), &system, temp, st.max, &h)?,
        }
    }
}

fn choose(plain: bool) -> Res<Option<Open>> {
    let mut c = choices(); let mut items: Vec<String> = c.iter().map(|c| c.label.clone()).collect(); items.push("download a model from Hugging Face…".into());
    if c.is_empty() { println!("{}", paint("no models yet: pick the last line and give an id like HuggingFaceTB/SmolLM2-135M-Instruct", DIM)) }
    let Some(i) = pick(&items, plain) else { return Ok(None) };
    if i == c.len() {
        let id = ask("Hugging Face id: ").unwrap_or_default(); if id.trim().is_empty() { return Ok(None) }
        let dir = crate::cmds::pull_repo(id.trim(), &home().join("models"))?; c.push(Choice { label: id.trim().into(), dir, run: None });
    }
    Open::load(&c[i]).map(Some)
}

fn with_system(system: &Option<String>, mut msgs: Vec<Value>) -> Vec<Value> { if let Some(s) = system { msgs.insert(0, json!({"role": "system", "content": s})) } msgs }

fn say(o: &mut Open, chat: &mut Chat, q: Value, system: &Option<String>, temp: f32, max: usize, h: &Path) -> Res<()> {
    o.adapter(true); chat.msgs.push(q);
    let clean: Vec<Value> = chat.msgs.iter().map(|m| json!({"role": m["role"], "content": m["content"]})).collect();
    let a = o.reply(&with_system(system, clean), temp, max)?;
    chat.msgs.push(json!({"role": "assistant", "content": a, "weight": 0})); chat.save(h)
}

/// Learn the corrections of this chat (with every lesson of the version it runs on), as a new version.
fn teach(o: &mut Open, chat: &Chat, h: &Path) -> Res<()> {
    let tpl = o.tpl.take().ok_or("this model only continues text; pick an Instruct model to teach it answers")?;
    let r = teach_with(o, &tpl, chat, h); o.tpl = Some(tpl); r
}
fn teach_with(o: &mut Open, tpl: &ChatTemplate, chat: &Chat, h: &Path) -> Res<()> {
    let before = o.run.as_ref().and_then(|r| fs::read_to_string(r.join("lessons.jsonl")).ok()).unwrap_or_default();
    let rows = lesson::rows(&before, &[json!({"chat": chat.id, "messages": chat.msgs})]);
    let mut ls = Lessons::new(&o.tok, tpl, &rows, 512.min(o.m.cfg.max_pos.max(16)))?;
    // the lessons train the adapter on the base weights
    o.adapter(false); let mut lora = o.lora.take().unwrap_or_else(|| lesson::new_lora(&o.m)); let lr = lesson::rate(&o.m);
    println!("{}", paint(&format!("learning {} answer{}…", ls.n(), if ls.n() == 1 { "" } else { "s" }), DIM));
    let t = lesson::teach(&o.m, &mut lora, &o.tok, tpl, &mut ls, lr, |n, _| {
        match n { Now::Read(p) => print!("\r  reading everyday conversations {:>3.0}%", p * 100.0), Now::Worst { step, loss } => print!("\r  step {step:>3} · hardest answer {loss:.3}                    "), Now::Step { .. } => {} }
        stdout().flush().ok(); true
    })?;
    println!("\n{}", picture(&lora));
    let (out, title) = keep(h, &o.m, &lora, &o.dir, &o.name, o.title.as_deref(), &rows.iter().map(|r| r.to_string() + "\n").collect::<String>(), json!({"device": "cpu", "lessons": ls.n(), "base_val": t.first, "best_val": t.last, "steps": t.steps, "secs": t.secs}))?;
    o.lora = Some(lora); o.adapter(true); o.run = Some(out); o.title = Some(title.clone());
    println!("{}", paint(&format!("{} in {} steps, {:.0} s · saved as \"{title}\" · new chat", if t.last < lesson::LEARNED { "learned" } else { "partly learned" }, t.steps, t.secs), OK));
    Ok(())
}

/// Save an adapter as a new version in runs/, with the lessons it knows, named after the version it goes on from.
#[allow(clippy::too_many_arguments)]
pub fn keep(h: &Path, m: &Model, lora: &Lora, dir: &Path, name: &str, old: Option<&str>, lessons: &str, mut log: Value) -> Res<(PathBuf, String)> {
    let slug: String = name.chars().map(|c| if c.is_alphanumeric() || c == '.' || c == '_' { c } else { '-' }).collect();
    let out = h.join("runs").join(format!("{slug}-{:x}", now()));
    export::save_adapter(m, lora, &out, &dir.display().to_string())?;
    if !lessons.is_empty() { fs::write(out.join("lessons.jsonl"), lessons).map_err(|e| e.to_string())?; }
    let title = match old { None => format!("My {name}"), Some(t) => match t.rsplit_once(' ').and_then(|(a, n)| n.parse::<u32>().ok().map(|n| (a, n))) { Some((a, n)) if (2..1000).contains(&n) => format!("{a} {}", n + 1), _ => format!("{t} 2") } };
    log["title"] = json!(title); log["base"] = json!(fs::canonicalize(dir).map(|p| PathBuf::from(p.display().to_string().trim_start_matches(r"\\?\"))).unwrap_or(dir.into()));
    fs::write(out.join("train_log.json"), serde_json::to_string_pretty(&log).unwrap()).map_err(|e| e.to_string())?;
    Ok((out, title))
}

/// A conversation as stored in chats/<id>.json.
struct Chat { id: String, model: String, run: Option<PathBuf>, msgs: Vec<Value> }
impl Chat {
    fn new(o: &Open) -> Chat { Chat { id: format!("{:x}", now()), model: o.dir.display().to_string(), run: o.run.clone(), msgs: vec![] } }
    fn from(v: &Value) -> Chat { Chat { id: v["id"].as_str().unwrap_or("").into(), model: v["model"].as_str().unwrap_or("").into(), run: v["run"].as_str().map(PathBuf::from), msgs: v["messages"].as_array().cloned().unwrap_or_default() } }
    fn save(&self, h: &Path) -> Res<()> {
        let title: String = self.msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("chat").chars().take(60).collect();
        fs::write(h.join("chats").join(format!("{}.json", self.id)), serde_json::to_string_pretty(&json!({"id": self.id, "model": self.model, "run": self.run, "title": title, "messages": self.msgs})).unwrap()).map_err(|e| e.to_string())
    }
}

// ---------- a token ----------
/// The report shown last, for /keep and /pass.
static LAST: Mutex<Option<Value>> = Mutex::new(None);
fn desk() -> Desk { Desk::open(&home()) }
fn note(r: Res<String>) { match r { Ok(t) => println!("{}", paint(&t, OK)), Err(e) => println!("{}", paint(&e, HOT)) } }
/// The commands about tokens; false when `c` is not one of them.
fn token(c: &str, arg: &str) -> bool {
    match c {
        "/check" => check(arg),
        "/keep" | "/pass" => note(judge_last(c == "/keep", arg)),
        "/rules" => { for (n, what, v) in desk().rules.list() { println!("  {}{v:>6}  {}", paint(&format!("{n:<10}"), HOT), paint(what, DIM)) } println!("{}", paint("  /rule wallet 3 changes one. They stay on this computer.", DIM)) }
        "/rule" => { let mut x = arg.split_whitespace(); let mut d = desk(); note(match (x.next(), x.next().and_then(|v| v.trim_end_matches('%').parse::<f64>().ok())) { (Some(n), Some(v)) => d.rules.set(n, v).and_then(|_| d.save_rules()).map(|_| format!("{n} is now {v}. The next token is checked with it.")), _ => Err("Write a name and a number: /rule wallet 3. /rules lists them.".into()) }) }
        "/key" => note(desk().save_key(arg).map(|_| if arg.is_empty() { "No key: tokens are read from the public node alone. A free one comes from dev.blockscout.com: /key and the key." } else { "Kept on this computer. The next check also looks at where the ether of each wallet came from." }.into())),
        _ => return false,
    }
    true
}
fn judge_last(keep: bool, why: &str) -> Res<String> {
    let r = LAST.lock().unwrap().clone().ok_or("Check a token first: paste its contract.")?; let mut d = desk(); d.call(&r, Some(keep), why)?;
    let (n, on) = (d.calls.len(), judge::about(why));
    Ok(format!("Noted: you {} {}{}. {}", if keep { "keep" } else { "pass on" }, r["name"].as_str().unwrap_or("it"), if on.is_empty() { String::new() } else { format!(", because of the {}", on.join(" and the ")) }, if n == 1 { "The next token is read with that in mind.".to_string() } else { format!("{n} calls learned.") }))
}
enum Heard { Reading(String), Done(Res<Report>) }
/// Read a token on Ink in the background, then show its report. In a terminal Esc or ctrl+c stops it.
fn check(a: &str) {
    let Some(a) = judge::find_address(a) else { return println!("{}", paint("Paste the token's contract after it: /check 0x… (0x and 40 characters)", HOT)) };
    let (tx, rx) = mpsc::channel(); let d = desk();
    std::thread::spawn(move || { let t = tx.clone(); let r = chain::check(&chain::Http::new(&d.key()), &a, &d.rules, &mut |s| { t.send(Heard::Reading(s.into())).ok(); }); tx.send(Heard::Done(r)).ok(); });
    let tty = wanted(); let raw = tty && !terminal::is_raw_mode_enabled().unwrap_or(true) && terminal::enable_raw_mode().is_ok(); let mut out = stdout();
    let r = loop {
        if tty && event::poll(Duration::ZERO).unwrap_or(false) { if let Ok(Event::Key(k)) = event::read() { if k.kind == KeyEventKind::Press && (k.code == KeyCode::Esc || (k.code == KeyCode::Char('c') && k.modifiers.contains(KeyModifiers::CONTROL))) { break None } } }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(Heard::Reading(s)) => { let t = paint(&format!("  reading {s}…{}", if tty { "  esc to stop" } else { "" }), DIM); if tty { print!("\r{t}"); execute!(out, Clear(ClearType::UntilNewLine)).ok(); out.flush().ok(); } else { println!("{t}") } }
            Ok(Heard::Done(r)) => break Some(r),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(_) => break Some(Err("the check stopped".into())),
        }
    };
    if raw { terminal::disable_raw_mode().ok(); } if tty { print!("\r"); execute!(out, Clear(ClearType::CurrentLine)).ok(); }
    let t = match r { None => paint("  stopped", DIM) + "\n", Some(Err(e)) => paint(&format!("  {e}"), HOT) + "\n", Some(Ok(r)) => report(&r) };
    // the picker runs in raw mode, where a line needs its \r
    print!("{}", t.replace('\n', "\r\n")); out.flush().ok();
}
/// The supply as a hundred squares, then every check, the verdict, and what the user would likely do.
fn report(r: &Report) -> String {
    let f = &r.facts; let rgb = |r, g, b| Color::Rgb { r, g, b };
    let price = match (f["market_cap_usd"].as_f64(), f["liquidity_usd"].as_f64()) { (Some(m), Some(l)) => format!("  {} cap · {} liquidity", chain::usd(m), chain::usd(l)), (Some(m), None) => format!("  {} cap", chain::usd(m)), _ => String::new() };
    let mut s = format!("\n  {}  {}{}\n  {}\n\n", paint(&r.name, HOT), paint(&r.symbol, DIM), paint(&price, DIM), paint(&r.address, DIM));
    let kinds = [("deployer", "the deployer", HOT), ("linked", "linked to the deployer", rgb(255, 190, 90)), ("wallet", "wallets above 0.5%", rgb(236, 236, 232)), ("contract", "other contracts", rgb(170, 160, 210)), ("pool", "the pool", rgb(92, 120, 160)), ("locked", "locked", OK), ("burn", "burned", rgb(52, 54, 60))];
    let map: Vec<(&str, f64)> = f["map"].as_array().into_iter().flatten().map(|h| (h["kind"].as_str().unwrap_or(""), h["pct"].as_f64().unwrap_or(0.0))).collect();
    let mut parts: Vec<(&str, f64, Color)> = kinds.iter().map(|k| (k.1, map.iter().filter(|h| h.0 == k.0 && (k.0 != "wallet" || h.1 >= 0.5)).map(|h| h.1).sum::<f64>(), k.2)).filter(|x| x.1 >= 0.05).collect();
    parts.push(("everyone else", (100.0 - parts.iter().map(|x| x.1).sum::<f64>()).max(0.0), rgb(112, 115, 124)));
    if color() {
        let mut cells: Vec<Color> = vec![]; let mut acc = 0.0; for x in &parts { acc += x.1; while (cells.len() as f64) < acc.round() && cells.len() < 100 { cells.push(x.2) } } cells.resize(100, parts.last().unwrap().2);
        for row in cells.chunks(25) { s += "    "; for c in row { s += &"■ ".with(*c).to_string() } s += "\n" }
        s += &paint("    One square is 1% of the supply\n", DIM);
    }
    for x in &parts { s += &format!("    {} {:>5}  {}\n", paint("■", x.2), if x.1 >= 10.0 { format!("{:.0}%", x.1) } else { format!("{:.1}%", x.1) }, paint(x.0, DIM)) }
    s += "\n";
    for c in &r.checks { let (mark, col) = match c.state() { "ok" => ("■", OK), "flag" => ("■", HOT), "note" => ("·", DIM), _ => ("?", DIM) }; s += &format!("  {} {:<17} {}\n", paint(mark, col), c.title, if c.state() == "flag" { c.text.clone() } else { paint(&c.text, DIM) }) }
    let d = desk(); let j = d.file(&r.to_json()).unwrap_or_else(|_| r.to_json());
    let mine = match d.called(&r.address) { Some(c) => Some(format!("You {} it{}.", if c.keep { "kept" } else { "passed on" }, if c.why.is_empty() { String::new() } else { format!(": {}", c.why) })), None => d.guess(f).map(|g| g.text()) };
    *LAST.lock().unwrap() = Some(j);
    s += &format!("\n  {} {}\n", paint("■", if r.flags() == 0 { OK } else { HOT }), r.verdict());
    if let Some(t) = &mine { s += &format!("  {} {t}\n", paint("■", rgb(255, 190, 90))) }
    s + &paint(if mine.is_some() { "    /keep or /pass to tell it what you think\n" } else { "    What would you do? /keep or /pass, and why. It learns how you judge.\n" }, DIM)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn report_then_pass_then_guess() {
        let h = std::env::temp_dir().join(format!("owlore-tui-{:x}", now())); std::env::set_var("OWLORE_HOME", &h); std::env::set_var("NO_COLOR", "1");
        let c = |id, ok, title: &str| chain::Check { id, ok, title: title.into(), text: "some words".into(), who: vec![] };
        let r = |a: &str| Report { address: a.into(), name: "Frog".into(), symbol: "FRG".into(), facts: json!({"market_cap_usd": 50000.0, "liquidity_usd": 4000.0, "values": {"wallet": 12.0}, "holders": 40, "map": [{"kind": "deployer", "pct": 12.0}, {"kind": "pool", "pct": 30.0}]}), checks: vec![c("wallet", Some(false), "Largest wallet"), c("deployer", None, "The deployer now"), c("contract", Some(true), "Contract")], data: Default::default() };
        let s = report(&r("0x5651065ba240073bd8d3866d8f7789110baf1574"));
        assert!(s.contains("$50.0K cap · $4.0K liquidity") && s.contains("12%  the deployer") && s.contains("Largest wallet") && s.contains("/keep or /pass, and why"), "{s}");
        assert!(judge_last(false, "the largest wallet").unwrap().starts_with("Noted: you pass on Frog, because of the wallet"));
        let s = report(&r("0x1111111111111111111111111111111111111111"));
        assert!(s.contains("Learned from 1 call"), "{s}");
        fs::remove_dir_all(&h).ok();
    }
}
