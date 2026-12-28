//! `owlore serve <model> --site <folder>`: web pages in front of the model on this computer. They can teach it an
//! answer, train it on a text, switch between its versions and export it, through /api, for this computer only.
use crate::{engine::{fold, Engine}, tui::{keep, now, read_json}};
use owlore_core::{data, export, generate::{Rng, Sampler}, gguf::{self, GFmt}, lesson::{self, Lessons, Now}, model::TARGETS, st::{self, Dt}, train::{self, Lora, Opts}, Res};
use serde_json::{json, Value};
use std::{fs, hash::{DefaultHasher, Hash, Hasher}, panic::{catch_unwind, AssertUnwindSafe}, path::{Path, PathBuf}, sync::{atomic::{AtomicBool, Ordering::SeqCst}, Mutex, MutexGuard}};

/// The version in use: its adapter is folded into the engine's weights. `files` are the exports made of it.
#[derive(Default)] struct Version { lora: Option<Lora>, run: Option<PathBuf>, title: Option<String>, files: Vec<Value> }
/// One heavy job at a time; `log` is what the page has not seen yet, told by its index.
#[derive(Default)] struct Job { id: u64, kind: String, running: bool, steps: usize, error: Option<String>, result: Value, log: Vec<Value> }
pub struct Studio { site: PathBuf, dir: PathBuf, home: PathBuf, name: String, weights: usize, v: Mutex<Version>, job: Mutex<Job>, stop: AtomicBool }

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }
fn io(e: std::io::Error) -> String { e.to_string() }
fn text<'a>(b: &'a Value, k: &str, most: usize) -> Res<&'a str> { b[k].as_str().map(str::trim).filter(|s| !s.is_empty() && s.len() <= most).ok_or(format!("'{k}' must be a text of 1 to {most} bytes")) }
fn size(p: &Path) -> u64 { if p.is_dir() { fs::read_dir(p).into_iter().flatten().flatten().map(|e| e.metadata().map_or(0, |m| m.len())).sum() } else { fs::metadata(p).map_or(0, |m| m.len()) } }

/// True when a page of this very server is asking: another site's page, or a name made to point here, is not.
pub fn ours(host: &str, origin: Option<&str>, port: u16) -> bool {
    ["127.0.0.1", "localhost", "[::1]"].iter().any(|h| host.eq_ignore_ascii_case(&format!("{h}:{port}"))) && origin.is_none_or(|o| o.strip_prefix("http://").is_some_and(|o| o.eq_ignore_ascii_case(host)))
}
/// A file of the site for a path like /img/a.webp, or /engine for engine.html; hidden files and anything outside the folder do not exist.
fn file(site: &Path, path: &str) -> Option<(PathBuf, &'static str)> {
    let p = if path.ends_with('/') { format!("{path}index.html") } else { path.into() }; let mut f = site.to_path_buf();
    for s in p.strip_prefix('/')?.split('/') { if s.is_empty() || s.starts_with('.') || s.ends_with('.') || !s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b)) { return None } f.push(s) }
    if f.extension().is_none() { f.set_extension("html"); }
    let t = match f.extension()?.to_str()? { "html" => "text/html; charset=utf-8", "css" => "text/css; charset=utf-8", "js" => "text/javascript; charset=utf-8", "webp" => "image/webp", "png" => "image/png", "svg" => "image/svg+xml", "woff2" => "font/woff2", "ico" => "image/x-icon", "wasm" => "application/wasm", "json" => "application/json", "md" => "text/plain; charset=utf-8", "gguf" => "application/octet-stream", "zip" => "application/zip", "safetensors" => "application/octet-stream", "mp4" => "video/mp4", _ => return None };
    f.is_file().then_some((f, t))
}

impl Studio {
    pub fn open(site: &str, dir: &Path, run: Option<&str>, e: &Engine) -> Res<Studio> {
        let site = PathBuf::from(site); if !site.join("index.html").exists() { return Err(format!("--site {}: no index.html there", site.display())) }
        let s = Studio { site, dir: fs::canonicalize(dir).map(|p| PathBuf::from(p.display().to_string().trim_start_matches(r"\\?\"))).unwrap_or(dir.into()), home: crate::tui::home(), name: e.name.rsplit("--").next().unwrap_or("model").into(),
            weights: e.model(|m| m.tensors().iter().map(|t| t.2.len()).sum())?, v: Default::default(), job: Default::default(), stop: AtomicBool::new(false) };
        if let Some(r) = run { s.change(e, Some(Path::new(r)))? } Ok(s)
    }
    /// A page or picture of the site. The first page is told that there is a model behind it.
    pub fn page(&self, path: &str) -> Option<(&'static str, Vec<u8>)> {
        let (f, t) = file(&self.site, path)?; let b = fs::read(&f).ok()?;
        Some((t, if t.starts_with("text/html") { String::from_utf8_lossy(&b).replacen("<html", "<html data-live", 1).into_bytes() } else { b }))
    }
    pub fn busy(&self) -> bool { lock(&self.job).running }

    /// Versions trained on top of this model, the newest first.
    fn versions(&self) -> Vec<(PathBuf, Value)> {
        let mut v: Vec<_> = fs::read_dir(self.home.join("runs")).into_iter().flatten().flatten().map(|e| (e.path(), read_json(&e.path().join("train_log.json")))).filter(|(_, l)| l["title"].is_string() && l["base"].as_str().is_some_and(|b| Path::new(b) == self.dir)).collect();
        v.sort_by_key(|(p, _)| std::cmp::Reverse(p.file_name().and_then(|n| n.to_str()).and_then(|n| n.rsplit('-').next()).and_then(|n| u64::from_str_radix(n, 16).ok()))); v
    }
    fn state(&self, since: usize) -> Value {
        let versions: Vec<Value> = self.versions().into_iter().map(|(p, l)| json!({"id": p.file_name().map(|n| n.to_string_lossy()), "title": l["title"], "lessons": l["lessons"], "steps": l["steps"], "secs": l["secs"], "first": l["base_val"], "last": l["best_val"]})).collect();
        let v = lock(&self.v); let j = lock(&self.job);
        let lessons: Vec<Value> = v.run.as_ref().and_then(|r| fs::read_to_string(r.join("lessons.jsonl")).ok()).unwrap_or_default().lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
        json!({"model": self.name, "weights": self.weights, "threads": std::thread::available_parallelism().map_or(1, |n| n.get()), "version": v.run.as_ref().and_then(|r| r.file_name()).map(|n| n.to_string_lossy()), "title": v.title, "versions": versions, "lessons": lessons, "files": v.files,
            "job": {"id": j.id, "kind": j.kind, "running": j.running, "steps": j.steps, "error": j.error, "result": j.result, "at": j.log.len(), "log": j.log.get(since.min(j.log.len())..)}})
    }
    /// Take the version in use out of the weights and fold in another, or none.
    fn change(&self, e: &Engine, run: Option<&Path>) -> Res<()> {
        let mut v = lock(&self.v);
        e.model(|m| { let new = run.map(|r| export::load_adapter(m, r)).transpose()?; if let Some(l) = &v.lora { fold(l, m, false) } if let Some(l) = &new { fold(l, m, true) }
            *v = Version { lora: new, run: run.map(Into::into), title: run.map(|r| read_json(&r.join("train_log.json"))["title"].as_str().unwrap_or("adapter").to_string()), files: vec![] }; Ok(()) })?
    }

    /// The answers of /api. `go` runs a job on a thread of its own.
    pub fn api(&self, e: &Engine, method: &str, path: &str, query: &str, body: &[u8], go: impl FnOnce(&'static str, Value)) -> Result<Value, (u16, String)> {
        if (method, path) == ("GET", "/api/state") { return Ok(self.state(query.strip_prefix("since=").and_then(|n| n.parse().ok()).unwrap_or(0))) }
        if method != "POST" { return Err((405, format!("{method} is not allowed on {path}"))) }
        let b: Value = serde_json::from_slice(body).map_err(|x| (400, format!("body is not valid JSON: {x}")))?; let bad = |m: String| (400, m);
        let kind = match path {
            "/api/stop" => { self.stop.store(true, SeqCst); return Ok(json!({})) }
            "/api/version" => {
                // only a version from the list: the page never names a folder
                let run = match b["id"].as_str() { None => None, Some(id) => Some(self.versions().into_iter().find(|(p, _)| p.file_name().is_some_and(|n| n == id)).ok_or((404, "no such version".to_string()))?.0) };
                self.begin("version", 0)?; let r = self.change(e, run.as_deref()); lock(&self.job).running = false; r.map_err(|m| (500, m))?; return Ok(self.state(usize::MAX))
            }
            "/api/teach" => { text(&b, "question", 4000).map_err(bad)?; text(&b, "answer", 4000).map_err(bad)?; if e.tpl.is_none() { return Err((400, "this model only continues text; serve an Instruct model to teach it answers".into())) } "teach" }
            "/api/train" => { text(&b, "text", 1 << 20).map_err(bad)?; "train" }
            "/api/export" => { let f = b["format"].as_str().unwrap_or(""); if !["q8", "q4", "f16", "adapter", "merged"].contains(&f) { return Err((400, "'format' is q8, q4, f16, adapter or merged".into())) } if f == "adapter" && lock(&self.v).lora.is_none() { return Err((400, "teach or train it first: an adapter holds only what the training changed".into())) } "export" }
            p => return Err((404, format!("unknown route {p}"))),
        };
        self.begin(kind, 0)?; go(kind, b); Ok(json!({"started": kind}))
    }
    fn begin(&self, kind: &str, steps: usize) -> Result<(), (u16, String)> {
        let mut j = lock(&self.job); if j.running { return Err((409, "still busy with the previous task".into())) }
        *j = Job { id: now(), kind: kind.into(), running: true, steps, ..Default::default() }; self.stop.store(false, SeqCst); Ok(())
    }
    fn tell(&self, v: Value) -> bool { lock(&self.job).log.push(v); !self.stop.load(SeqCst) }
    pub fn work(&self, e: &Engine, kind: &str, b: &Value) {
        let r = catch_unwind(AssertUnwindSafe(|| match kind { "teach" => self.teach(e, b), "train" => self.train(e, b), _ => self.export(e, b) })).unwrap_or(Err("internal error: start owlore again".into()));
        let mut j = lock(&self.job); j.running = false; match r { Ok(v) => j.result = v, Err(m) => { eprintln!("{kind}: {m}"); j.error = Some(m) } }
    }

    /// Run `f` on the base weights with a copy of the adapter. What it returns becomes the version in use; on an error or None the old one stays.
    fn learn(&self, e: &Engine, f: impl FnOnce(&mut owlore_core::Model, Option<Lora>, &Version) -> Res<Option<(Lora, String, Value)>>) -> Res<Value> {
        let mut v = lock(&self.v).copy();
        e.model(|m| {
            if let Some(l) = &v.lora { fold(l, m, false) }
            let r = f(m, v.lora.clone(), &v).and_then(|r| r.map(|(l, lessons, mut log)| { log["device"] = json!("cpu"); let (run, title) = keep(&self.home, m, &l, &self.dir, &self.name, v.title.as_deref(), &lessons, log.clone())?; log["title"] = json!(title); Ok((Version { lora: Some(l), run: Some(run), title: Some(title), files: vec![] }, log)) }).transpose());
            let out = match r { Ok(Some((n, log))) => { v = n; Ok(log) } Ok(None) => Ok(json!({"stopped": true})), Err(x) => Err(x) };
            if let Some(l) = &v.lora { fold(l, m, true) } *lock(&self.v) = v; out
        })?
    }
    fn ask(&self, e: &Engine, q: &str) -> Res<String> { Ok(e.run(&e.chat_ids(&json!([{"role": "user", "content": q}]), None)?, 80, &Sampler::greedy(), 0, &[], |_| true).text.trim().to_string()) }

    /// One corrected answer, learned with every lesson of the version in use. The same question again replaces its lesson.
    fn teach(&self, e: &Engine, b: &Value) -> Res<Value> {
        let (q, a) = (text(b, "question", 4000)?, text(b, "answer", 4000)?); let tpl = e.tpl.as_ref().ok_or("this model has no chat template")?;
        let was = self.ask(e, q)?; self.tell(json!({"k": "was", "text": was}));
        let mut h = DefaultHasher::new(); q.to_lowercase().hash(&mut h); let id = format!("web-{:x}", h.finish());
        let r = self.learn(e, |m, lora, v| {
            let before = v.run.as_ref().and_then(|r| fs::read_to_string(r.join("lessons.jsonl")).ok()).unwrap_or_default();
            let rows = lesson::rows(&before, &[json!({"chat": id, "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a, "weight": 1}], "was": was})]);
            let mut ls = Lessons::new(&e.tok, tpl, &rows, 512.min(m.cfg.max_pos.max(16)))?; lock(&self.job).steps = ls.steps(); let mut lora = lora.unwrap_or_else(|| lesson::new_lora(m)); let lr = lesson::rate(m);
            let t = lesson::teach(m, &mut lora, &e.tok, tpl, &mut ls, lr, |n, _| self.tell(match n { Now::Read(p) => json!({"k": "read", "p": p}), Now::Worst { step, loss } => json!({"k": "eval", "step": step, "loss": loss}), Now::Step { step, loss, .. } => json!({"k": "step", "step": step, "loss": loss}) }))?;
            if t.stopped { return Ok(None) }
            Ok(Some((lora, rows.iter().map(|r| r.to_string() + "\n").collect(), json!({"lessons": ls.n(), "base_val": t.first, "best_val": t.last, "steps": t.steps, "secs": t.secs, "learned": t.last < lesson::LEARNED}))))
        })?;
        if r["stopped"] == true { return Ok(r) }
        // what it says now is kept beside the lesson
        let now = self.ask(e, q)?; let mut r = r; r["was"] = json!(was); r["now"] = json!(now); r["question"] = json!(q);
        if let Some(p) = lock(&self.v).run.as_ref().map(|r| r.join("lessons.jsonl")) { let s: String = fs::read_to_string(&p).map_err(io)?.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).map(|mut l| { if l["chat"] == id { l["now"] = json!(now) } l.to_string() + "\n" }).collect(); fs::write(&p, s).map_err(io)? }
        Ok(r)
    }
    /// Learn from a text, going on from the version in use. The adapter that did best on the held-out part is kept.
    fn train(&self, e: &Engine, b: &Value) -> Res<Value> {
        let t = text(b, "text", 1 << 20)?; let chats = b["name"].as_str().is_some_and(|n| n.to_lowercase().ends_with(".jsonl"));
        let p = self.home.join("data").join(format!("pasted-{:x}.{}", now(), if chats { "jsonl" } else { "txt" })); fs::create_dir_all(self.home.join("data")).map_err(io)?; fs::write(&p, t).map_err(io)?;
        self.learn(e, |m, lora, v| {
            let mut ex = data::examples(&p, &e.tok, e.tpl.as_ref(), m.cfg.eos.first().cloned(), !t.contains("\n\n") && t.lines().count() > 20, 256.min(m.cfg.max_pos))?;
            if ex.is_empty() { return Err("not enough text to learn from: add more".into()) }
            let mut rng = Rng::new(1); for i in (1..ex.len()).rev() { ex.swap(i, (rng.uniform() * (i + 1) as f64) as usize % (i + 1)) }
            // a tenth is held out to measure honestly; with very little text, it is measured on the text itself
            let mut held = ex.split_off(ex.len() - if ex.len() >= 5 { (ex.len() / 10).max(1) } else { 0 }); let apart = !held.is_empty(); if !apart { held = ex.clone() }
            let steps = b["steps"].as_u64().unwrap_or((ex.len() as u64 * 3).div_ceil(4).max(20)).clamp(1, 1000) as usize; lock(&self.job).steps = steps;
            let mut lora = lora.unwrap_or_else(|| Lora::new(m, 16, 32.0, &[true; TARGETS.len()], 0)); let first = train::eval_loss(m, Some(&lora), &held)?;
            self.tell(json!({"k": "data", "examples": ex.len(), "held": if apart { held.len() } else { 0 }, "tokens": ex.iter().map(|x| x.0.len()).sum::<usize>()})); self.tell(json!({"k": "eval", "step": 0, "loss": first}));
            let o = Opts { steps, lr: 2e-4, batch: 4, warmup: (steps / 10).max(1), clip: 1.0, wd: 0.0, eval_every: (steps / 10).clamp(5, 100), seed: 1, budget: 1_000_000_000 };
            let (mut best, mut kept, mut done, mut secs) = (first, None::<Lora>, 0, 0.0);
            train::train(m, Some(&mut lora), &ex, &held, &o, |p, _, l| {
                done = p.step; secs = p.secs; let go = self.tell(json!({"k": "step", "step": p.step, "loss": p.loss}));
                if let Some(x) = p.eval { self.tell(json!({"k": "eval", "step": p.step, "loss": x, "best": x < best})); if x < best { best = x; kept = l.cloned() } } go
            })?;
            let Some(l) = kept else { return if self.stop.load(SeqCst) { Ok(None) } else { Err("the held-out loss did not fall, so nothing was kept: try more text".into()) } };
            let lessons = v.run.as_ref().and_then(|r| fs::read_to_string(r.join("lessons.jsonl")).ok()).unwrap_or_default();
            Ok(Some((l, lessons.clone(), json!({"lessons": lessons.lines().count(), "base_val": first, "best_val": best, "steps": done, "secs": secs, "held": apart}))))
        })
    }
    /// Write the version in use to exports/, then read the file again to say what is in it.
    fn export(&self, e: &Engine, b: &Value) -> Res<Value> {
        let f = b["format"].as_str().unwrap_or(""); let t0 = std::time::Instant::now(); let v = lock(&self.v).copy(); let title = v.title.clone().unwrap_or(self.name.clone());
        let d = self.home.join("exports").join(v.run.as_ref().and_then(|r| r.file_name()).map_or(self.name.clone().into(), |n| n.to_os_string())); fs::create_dir_all(&d).map_err(io)?;
        let slug: String = title.chars().map(|c| if c.is_alphanumeric() || c == '.' || c == '_' { c } else { '-' }).collect();
        let gg = |x: GFmt, n: &str| { let p = d.join(format!("{slug}-{n}.gguf")); e.model(|m| gguf::write(m, &e.tok, &self.dir, &p, x, &title))??; Ok::<_, String>(p) };
        let out = match f {
            "q8" => gg(GFmt::Q8, "Q8_0")?, "q4" => gg(GFmt::Q4, "Q4_0")?, "f16" => gg(GFmt::F16, "F16")?,
            "adapter" => { let p = d.join("adapter"); e.model(|m| export::save_adapter(m, v.lora.as_ref().ok_or("nothing trained yet")?, &p, &self.dir.display().to_string()))??; p }
            _ => { let p = d.join("merged"); e.model(|m| export::save_merged(m, None, &self.dir, &p, Dt::BF16))??; p }
        };
        let open = || if out.is_dir() { st::StFile::open(&out.join(if f == "adapter" { "adapter_model.safetensors" } else { "model.safetensors" })) } else { st::StFile::open(&out) };
        // a GGUF of Gemma is written but not read here, so it has no table
        let (t, n) = open().map_or((vec![], 0), |s| (s.list(), s.numel())); let r = json!({"format": f, "name": out.file_name().map(|n| n.to_string_lossy()), "path": out.display().to_string(), "size": size(&out), "secs": t0.elapsed().as_secs_f64(), "tensors": t.len(), "weights": n, "rows": t.iter().take(14).map(|(n, d, s)| json!([n, s, d])).collect::<Vec<_>>()});
        let mut v = lock(&self.v); v.files.retain(|x| x["format"] != f); v.files.push(r.clone()); Ok(r)
    }
}
impl Version { fn copy(&self) -> Version { Version { lora: self.lora.clone(), run: self.run.clone(), title: self.title.clone(), files: self.files.clone() } } }

#[test]
fn only_this_computers_pages_and_only_files_of_the_site() {
    assert!(ours("127.0.0.1:8080", None, 8080) && ours("localhost:8080", Some("http://localhost:8080"), 8080));
    for (h, o) in [("evil.example:8080", None), ("", None), ("127.0.0.1:80", None), ("127.0.0.1:8080", Some("http://evil.example")), ("127.0.0.1:8080", Some("null")), ("127.0.0.1:8080", Some("http://localhost:3000"))] { assert!(!ours(h, o, 8080), "{h} {o:?}") }
    let d = std::env::temp_dir().join(format!("owlore-site-{}", std::process::id())); fs::create_dir_all(d.join("site/img")).unwrap(); for f in ["site/index.html", "site/engine.html", "site/img/a.webp", "site/.env", "site/notes.txt", "secret.html"] { fs::write(d.join(f), "x").unwrap() }
    let s = d.join("site"); assert!(file(&s, "/").is_some() && file(&s, "/engine").is_some() && file(&s, "/img/a.webp").is_some());
    for p in ["/../secret.html", "/img/../../secret.html", "/..\\secret.html", "/%2e%2e/secret.html", "/.env", "/notes.txt", "//index.html", "/C:/secret.html", "/img", "/img/", "/engine/", "/index.html."] { assert!(file(&s, p).is_none(), "{p}") }
    fs::remove_dir_all(&d).ok();
}
