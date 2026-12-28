#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! Owlore desktop: one window around the engine. Pick a model, give it text, train a LoRA adapter
//! (CPU, or GPU for text), talk to it, teach it answers, export it. See THIRD_PARTY_NOTICES.md.
//! Every heavy call runs on a worker thread and reports progress as events.

use owlore_core::{
    chat::ChatTemplate, data, export, gguf::{self, GFmt}, generate::{Rng, Sampler}, model::{Kv, TARGETS}, st::Dt,
    train::{self, prefill, Lora, Opts, Progress}, xarchive, Cfg, Model, Tokenizer,
};
use owlore_gpu::{GpuModel, WFmt, CTX};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::{Read, Write},
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{atomic::{AtomicBool, Ordering}, Mutex, MutexGuard, OnceLock},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Emitter, Manager};

mod nali;
mod talk;
mod tokens;
#[cfg(feature = "selftest")]
mod selftest;

type Res<T> = Result<T, String>;

// ---------- the folder shared with the terminal ----------

/// OWLORE_HOME, else the system's app data folder (the same rule as `owlore` in a terminal).
fn home() -> PathBuf {
    if let Ok(h) = std::env::var("OWLORE_HOME") { return h.into() }
    let env = |k: &str| std::env::var(k).ok().map(PathBuf::from);
    if cfg!(windows) { env("APPDATA").unwrap_or(".".into()).join("Owlore") }
    else if cfg!(target_os = "macos") { env("HOME").unwrap_or(".".into()).join("Library/Application Support/Owlore") }
    else { env("XDG_DATA_HOME").or(env("HOME").map(|h| h.join(".local/share"))).unwrap_or(".".into()).join("owlore") }
}
fn models_dir() -> PathBuf { home().join("models") }
fn runs_dir() -> PathBuf { home().join("runs") }
fn demo_dir(app: &AppHandle) -> Option<PathBuf> {
    let mut c = vec![];
    if let Ok(r) = app.path().resource_dir() { c.push(r.join("models").join("base-3m")) }
    #[cfg(any(debug_assertions, feature = "selftest"))] // not in the app people download: it is a path of the computer that built it
    c.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("models").join("base-3m"));
    c.into_iter().find(|p| p.join("config.json").exists())
}
const DEMO: &str = "Demo 3M";
fn dir_mb(d: &Path) -> f64 { fs::read_dir(d).map(|it| it.flatten().filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum::<u64>() as f64 / 1e6).unwrap_or(0.0) }
fn now_ms() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64) }
fn read_json(p: &Path) -> Option<Value> { serde_json::from_str(&fs::read_to_string(p).ok()?).ok() }
/// Write next to the file, then swap: a crash never leaves half a file.
fn write_json(p: &Path, v: &Value) -> Res<()> {
    if let Some(d) = p.parent() { fs::create_dir_all(d).map_err(|e| e.to_string())? }
    let t = p.with_extension("part"); fs::write(&t, serde_json::to_string_pretty(v).unwrap()).and_then(|_| fs::rename(&t, p)).map_err(|e| format!("{}: {e}", p.display()))
}

// ---------- state ----------

/// What the model has read so far, so the next turn of a conversation reads only what is new.
#[derive(Default)]
struct Mind { kv: Option<Kv>, cached: Vec<u32>, on_gpu: bool, adapter: bool }

struct Loaded { dir: PathBuf, name: String, m: Model, tok: Tokenizer, tpl: Option<ChatTemplate>, stops: Vec<u32>,
    /// the trained adapter, and whether it is folded into `m` right now
    lora: Option<Lora>, on: bool, run: Option<PathBuf>, title: Option<String>, gpu: Option<GpuModel>, mind: Mind }
impl Loaded {
    fn params(&self) -> usize { self.m.tensors().iter().map(|t| t.2.len()).sum() }
    /// Fold the adapter in, or take it out (by adding it with B negated).
    // shortcut: folding in and out repeats a float rounding each time; keep an unmerged copy if answers drift after many switches
    fn set_adapter(&mut self, on: bool) {
        let on = on && self.lora.is_some(); if on == self.on { return }
        let l = self.lora.as_ref().unwrap();
        if on { l.merge_into(&mut self.m) } else { let mut neg = l.clone(); for t in neg.tensors_mut().into_iter().skip(1).step_by(2) { for x in t.iter_mut() { *x = -*x } } neg.merge_into(&mut self.m) }
        self.on = on; self.mind = Mind::default();
    }
    /// How many tokens fit where the answer is computed.
    fn context(&self, gpu: bool) -> usize { if gpu { CTX.min(self.m.cfg.max_pos) } else { self.m.cfg.max_pos } }
    /// Generate after `ids`, reusing the part of them already read. The GPU holds the base weights only,
    /// so an answer with the adapter is computed on the CPU. Returns the tokens and how many prompt tokens were reused.
    fn answer(&mut self, dev: Dev, ids: &[u32], max: usize, s: &Sampler, seed: u64, mut on: impl FnMut(&Tokenizer, u32) -> bool) -> Res<(Vec<u32>, usize)> {
        if ids.is_empty() { return Ok((vec![], 0)) }
        let gpu = match dev { Dev::Gpu(f) if !self.on => {
            if self.gpu.as_ref().map_or(true, |g| g.fmt != f) { self.gpu = None; self.mind = Mind::default(); self.gpu = Some(GpuModel::load(&self.dir, f)?) }
            true
        } _ => false };
        if self.mind.on_gpu != gpu || self.mind.adapter != self.on { self.mind = Mind { on_gpu: gpu, adapter: self.on, ..Default::default() } }
        let ctx = self.context(gpu); if ids.len() + 1 >= ctx { return Err(format!("The prompt is longer than the model's context ({ctx} tokens).")) }
        let max = max.min(ctx - ids.len() - 1);
        let keep = self.mind.cached.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        let (m, mind) = (&self.m, &mut self.mind);
        let mut lg = if gpu {
            let g = self.gpu.as_mut().unwrap(); g.truncate(keep); let mut l = vec![]; for &t in &ids[keep..] { l = g.step(t) } l
        } else {
            let kv = mind.kv.get_or_insert_with(|| Kv::new(m)); kv.truncate(m, keep);
            // the attention table of a prefill is heads x n x n floats, so very long prompts go one token at a time
            if keep == 0 && (2..=2048).contains(&ids.len()) { prefill(m, ids, kv) } else { let mut l = vec![]; for &t in &ids[keep..] { l = m.step(t, kv) } l }
        };
        mind.cached = ids.to_vec();
        let mut rng = Rng::new(seed); let (mut seen, mut out) = (ids.to_vec(), vec![]);
        for _ in 0..max {
            let t = s.pick(&mut lg, &seen, &mut rng);
            if self.stops.contains(&t) { break }
            out.push(t); seen.push(t);
            if !on(&self.tok, t) { break }
            mind.cached.push(t);
            lg = if gpu { self.gpu.as_mut().unwrap().step(t) } else { m.step(t, mind.kv.as_mut().unwrap()) };
        }
        Ok((out, keep))
    }
}

/// A file to learn from. Pasted text is kept as a file in the app folder, so every source is read the same way.
#[derive(Clone)]
struct Source { name: String, path: PathBuf, chars: usize, per_line: bool }

#[derive(Clone, Deserialize, Serialize)]
struct Compute { device: String, weights: String }
impl Default for Compute { fn default() -> Self { Compute { device: "auto".into(), weights: "auto".into() } } }

#[derive(Default)]
struct Engine { cur: Option<Loaded>, data: Vec<Source>, /** {"chat", "messages"} rows to learn */ lessons: Vec<Value>, compute: Compute }

#[derive(Default)]
struct St { eng: Mutex<Engine>, stop: AtomicBool, busy: AtomicBool }
impl St { fn lock(&self) -> MutexGuard<'_, Engine> { self.eng.lock().unwrap_or_else(|p| p.into_inner()) } }

/// Only one heavy job at a time: loading, training, generating, exporting.
struct Busy<'a>(&'a AtomicBool);
impl<'a> Busy<'a> {
    fn take(b: &'a AtomicBool) -> Res<Busy<'a>> { if b.swap(true, Ordering::SeqCst) { Err("Owlore is still busy with the previous task.".into()) } else { Ok(Busy(b)) } }
}
impl Drop for Busy<'_> { fn drop(&mut self) { self.0.store(false, Ordering::SeqCst) } }

fn panic_msg(e: Box<dyn std::any::Any + Send>) -> String {
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "internal error".into())
}
/// Run `f` on a worker thread; a panic comes back as an error instead of closing the app.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Res<T> + Send + 'static) -> Res<T> {
    tauri::async_runtime::spawn_blocking(move || catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|e| Err(panic_msg(e)))).await.map_err(|e| e.to_string())?
}

// ---------- hardware and compute choice ----------

/// (name, backend, kind) of the graphics card wgpu finds.
static GPU: OnceLock<Result<(String, String, String), String>> = OnceLock::new();
fn gpu_info() -> &'static Result<(String, String, String), String> {
    GPU.get_or_init(|| owlore_gpu::Gpu::new().map(|g| (g.info.name.clone(), format!("{:?}", g.info.backend), format!("{:?}", g.info.device_type))))
}
fn real_gpu() -> bool { matches!(gpu_info(), Ok(i) if i.2 != "Cpu") }
fn threads() -> usize { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) }

#[tauri::command]
async fn hardware() -> Res<Value> {
    blocking(|| Ok(match gpu_info() {
        Ok((name, backend, kind)) => json!({"gpu": {"name": name, "backend": backend, "kind": if kind == "Cpu" { "software" } else if kind == "DiscreteGpu" { "discrete" } else { "integrated" }}, "threads": threads()}),
        Err(e) => json!({"gpu": null, "gpu_error": e, "threads": threads()}),
    })).await
}

fn bytes_per_weight(f: WFmt) -> f64 { match f { WFmt::F32 => 4.0, WFmt::F16 => 2.0, WFmt::Q8 => 34.0 / 32.0, WFmt::Q4 => 18.0 / 32.0 } }
/// Weight format for the GPU when left on auto: keep the base under ~3 GB.
fn auto_format(params: usize) -> WFmt {
    let p = params as f64; if p * 2.0 <= 3e9 { WFmt::F16 } else if p * bytes_per_weight(WFmt::Q8) <= 3e9 { WFmt::Q8 } else { WFmt::Q4 }
}
#[derive(Clone, Copy, PartialEq)]
enum Dev { Cpu, Gpu(WFmt) }
fn resolve(c: &Compute, params: usize) -> Dev {
    // small models are faster on the CPU: each GPU dispatch has a fixed cost
    let gpu = match c.device.as_str() { "gpu" => gpu_info().is_ok(), "cpu" => false, _ => real_gpu() && params >= 50_000_000 };
    if !gpu { return Dev::Cpu }
    Dev::Gpu(match c.weights.as_str() { "auto" | "" => auto_format(params), w => WFmt::parse(w).unwrap_or(WFmt::F16) })
}
fn dev_label(d: Dev) -> String {
    match d {
        Dev::Cpu => format!("CPU · {} threads", threads()),
        Dev::Gpu(f) => format!("{} · {}", gpu_info().as_ref().map(|i| i.0.clone()).unwrap_or_else(|_| "GPU".into()), f.name()),
    }
}

#[tauri::command]
async fn set_compute(app: AppHandle, device: String, weights: String) -> Res<String> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?;
        let mut e = st.lock(); e.compute = Compute { device, weights };
        let params = e.cur.as_ref().map(|l| l.params()).unwrap_or(0); Ok(dev_label(resolve(&e.compute, params)))
    }).await
}

// ---------- models ----------

#[derive(Serialize)]
struct Entry { name: String, dir: String, source: &'static str, size_mb: f64, when: u64, base: Option<String> }

#[tauri::command]
fn list_models(app: AppHandle) -> Vec<Entry> {
    let mut v = vec![];
    if let Some(d) = demo_dir(&app) { v.push(Entry { name: DEMO.into(), dir: d.to_string_lossy().into(), source: "built-in", size_mb: dir_mb(&d), when: 0, base: None }) }
    if let Ok(it) = fs::read_dir(models_dir()) {
        let mut ds: Vec<PathBuf> = it.flatten().map(|e| e.path()).filter(|p| p.join("config.json").exists()).collect(); ds.sort();
        for d in ds { let n = d.file_name().unwrap().to_string_lossy().replacen("--", "/", 1); v.push(Entry { name: n, size_mb: dir_mb(&d), dir: d.to_string_lossy().into(), source: "downloaded", when: 0, base: None }) }
    }
    v.extend(talk::trained()); v
}

#[derive(Serialize)]
struct ModelInfo { name: String, dir: String, arch: String, params: usize, layers: usize, dim: usize, heads: usize, kv_heads: usize, vocab: usize,
    context: usize, mem_mb: Vec<(String, f64)>, ram_mb: f64, recommended: String, device: String, adapter: bool, chat: bool, run: Option<String>, title: Option<String> }

fn info(l: &Loaded, c: &Compute) -> ModelInfo {
    let (m, p) = (&l.m, l.params());
    let mem_mb = [WFmt::F32, WFmt::F16, WFmt::Q8, WFmt::Q4].iter().map(|&f| (f.name().to_string(), p as f64 * bytes_per_weight(f) / 1e6)).collect();
    ModelInfo { name: l.name.clone(), dir: l.dir.to_string_lossy().into(), arch: m.cfg.arch.clone(), params: p, layers: m.cfg.layers, dim: m.cfg.dim,
        heads: m.cfg.heads, kv_heads: m.cfg.kv_heads, vocab: m.vocab, context: m.cfg.max_pos, mem_mb, ram_mb: p as f64 * 4.0 / 1e6,
        recommended: auto_format(p).name().into(), device: dev_label(resolve(c, p)), adapter: l.lora.is_some(), chat: l.tpl.is_some(),
        run: l.run.as_ref().map(|r| r.to_string_lossy().into()), title: l.title.clone() }
}

/// Tokens that end a reply: the config's eos, generation_config's and tokenizer_config's, and the template's end-of-turn marker.
fn end_tokens(dir: &Path, eos: &[u32], tok: &Tokenizer) -> Vec<u32> {
    let json = |f: &str| read_json(&dir.join(f)).unwrap_or(Value::Null);
    let mut stops = eos.to_vec();
    let ge = json("generation_config.json")["eos_token_id"].clone();
    stops.extend(ge.as_array().cloned().unwrap_or(vec![ge]).iter().filter_map(|x| x.as_u64()).map(|x| x as u32));
    let tc = json("tokenizer_config.json");
    if let Some(id) = tc["eos_token"].as_str().or(tc["eos_token"]["content"].as_str()).and_then(|s| tok.token_id(s)) { stops.push(id) }
    for s in ["<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<end_of_turn>", "<|end|>"] { if let Some(id) = tok.token_id(s).filter(|&i| tok.is_added(i)) { stops.push(id) } }
    stops.sort(); stops.dedup(); stops
}

fn model_name(app: &AppHandle, d: &Path) -> String {
    if Some(d) == demo_dir(app).as_deref() { return DEMO.into() }
    d.file_name().map(|s| s.to_string_lossy().replacen("--", "/", 1)).unwrap_or_else(|| "model".into())
}

#[tauri::command]
async fn open_model(app: AppHandle, dir: String) -> Res<ModelInfo> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?;
        let d = PathBuf::from(&dir);
        // a version trained here is an adapter: open the model it sits on, then fold the adapter in
        let run = if d.join("adapter_config.json").exists() { Some(d.clone()) } else { None };
        let d = match &run { Some(r) => talk::base_of(&app, r)?, None => d };
        if !d.join("config.json").exists() { return Err("This folder has no config.json. Pick a Hugging Face model folder.".into()) }
        st.lock().cur = None; // free the previous model first
        let (mut m, tok) = owlore_core::load(&d)?; let tpl = ChatTemplate::from_dir(&d)?;
        let lora = run.as_ref().map(|r| export::load_adapter(&m, r)).transpose()?; if let Some(l) = &lora { l.merge_into(&mut m) }
        let stops = end_tokens(&d, &m.cfg.eos, &tok);
        let l = Loaded { name: model_name(&app, &d), dir: d, stops, m, tok, tpl, on: lora.is_some(), lora, title: run.as_deref().map(talk::title_of), run, gpu: None, mind: Mind::default() };
        let mut e = st.lock(); let i = info(&l, &e.compute); e.cur = Some(l); Ok(i)
    }).await
}

const WANT: [&str; 7] = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "model.safetensors.index.json"];

/// Download a model from Hugging Face (or the server in HF_ENDPOINT; HF_TOKEN opens gated models) into models/org--name.
#[tauri::command]
async fn download_model(app: AppHandle, repo: String) -> Res<String> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; st.stop.store(false, Ordering::SeqCst);
        let repo = repo.trim().trim_matches('/').to_string();
        if repo.split('/').count() != 2 || repo.split('/').any(|s| s.is_empty() || s == ".." || s == ".") { return Err("Use the form organisation/model, for example Qwen/Qwen2.5-0.5B-Instruct.".into()) }
        let ep = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into()); let ep = ep.trim_end_matches('/');
        let req = |url: &str| { let r = ureq::get(url); match std::env::var("HF_TOKEN") { Ok(t) if !t.is_empty() => r.set("Authorization", &format!("Bearer {t}")), _ => r } };
        let fail = |e: ureq::Error| match e { ureq::Error::Status(401 | 403, _) => format!("{repo} needs a Hugging Face account and accepted terms. Set HF_TOKEN and try again."), ureq::Error::Status(404, _) => format!("{repo} was not found on the Hub."), e => format!("{repo}: {e}") };
        let meta: Value = req(&format!("{ep}/api/models/{repo}")).call().map_err(fail)?.into_json().map_err(|e| e.to_string())?;
        let files: Vec<String> = meta["siblings"].as_array().map(|s| s.iter().filter_map(|f| f["rfilename"].as_str().map(String::from)).collect()).unwrap_or_default();
        let out = models_dir().join(repo.replace('/', "--"));
        let light = owlore_core::st::light(&repo).filter(|_| !out.join("model.safetensors").exists());
        let mut get: Vec<String> = files.iter().filter(|f| WANT.contains(&f.as_str()) || (!f.contains('/') && f.ends_with(".safetensors"))).cloned().collect();
        if !get.iter().any(|f| f.ends_with(".safetensors")) { return Err(format!("{repo} has no safetensors weights.")) }
        fs::create_dir_all(&out).map_err(|e| e.to_string())?;
        let fetch = |f: &str, url: &str| -> Res<()> {
            let dest = out.join(f); if dest.exists() { return Ok(()) }
            let r = req(url).call().map_err(fail)?;
            let total: u64 = r.header("Content-Length").and_then(|x| x.parse().ok()).unwrap_or(0);
            let tmp = out.join(format!("{f}.part")); let mut w = fs::File::create(&tmp).map_err(|e| e.to_string())?;
            let (mut rd, mut buf, mut done, mut last) = (r.into_reader(), vec![0u8; 1 << 20], 0u64, Instant::now());
            loop {
                if st.stop.load(Ordering::SeqCst) { drop(w); fs::remove_file(&tmp).ok(); return Err("Download stopped.".into()) }
                let n = rd.read(&mut buf).map_err(|e| format!("{f}: {e}"))?; if n == 0 { break }
                w.write_all(&buf[..n]).map_err(|e| e.to_string())?; done += n as u64;
                if last.elapsed().as_millis() > 150 { last = Instant::now(); app.emit("download", json!({"file": f, "done": done, "total": total})).ok(); }
            }
            if total > 0 && done != total { drop(w); fs::remove_file(&tmp).ok(); return Err(format!("{f}: the download was cut short ({done} of {total} bytes).")) }
            drop(w); fs::rename(&tmp, &dest).map_err(|e| e.to_string())?;
            app.emit("download", json!({"file": f, "done": done, "total": total.max(done)})).ok();
            Ok(())
        };
        if let Some(l) = light { // the light file when it arrives whole and opens, else the full weights
            let gguf = out.join("model.gguf");
            let r = fetch("model.gguf", &format!("{ep}/{l}")).and_then(|_| owlore_core::st::StFile::open(&gguf).map(|_| ()));
            if st.stop.load(Ordering::SeqCst) { return Err("Download stopped.".into()) }
            match r { Ok(()) => get.retain(|f| !f.contains(".safetensors")), Err(_) => { fs::remove_file(&gguf).ok(); } }
        }
        for f in &get { fetch(f, &format!("{ep}/{repo}/resolve/main/{f}"))? }
        // fails early on architectures the engine does not support
        Cfg::from_json(&fs::read_to_string(out.join("config.json")).map_err(|e| e.to_string())?)?;
        Ok(out.to_string_lossy().into())
    }).await
}

// ---------- data ----------

#[derive(Serialize)]
struct DataInfo { sources: Vec<(String, usize, bool)>, chars: usize, tokens: Option<usize> }

fn data_info(e: &Engine) -> DataInfo {
    let mut sources: Vec<(String, usize, bool)> = e.data.iter().map(|s| (s.name.clone(), s.chars, s.path.extension().is_some_and(|x| x == "jsonl"))).collect();
    sources.extend(e.lessons.iter().map(|r| (format!("{LESSON}{}", r["name"].as_str().unwrap_or("")), r["messages"].to_string().len(), true)));
    // what training will see: the same windows, counted with the open model's tokenizer
    let tokens = e.cur.as_ref().filter(|_| !e.data.is_empty()).map(|l| e.data.iter().filter_map(|s| data::examples(&s.path, &l.tok, l.tpl.as_ref(), l.m.cfg.eos.first().cloned(), s.per_line, 512).ok()).flatten().map(|x| x.0.len()).sum());
    DataInfo { sources, chars: e.data.iter().map(|s| s.chars).sum(), tokens }
}

const LESSON: &str = "Chat: ";
const PASTED: &str = "Pasted text";
const TEXT: [&str; 11] = ["txt", "md", "markdown", "jsonl", "csv", "json", "html", "rs", "py", "ts", "js"];

#[tauri::command]
async fn add_data(app: AppHandle, paths: Vec<String>, text: Option<String>) -> Res<DataInfo> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?;
        let mut add = vec![];
        for p in paths {
            let p = PathBuf::from(p);
            let files: Vec<PathBuf> = if p.is_dir() { let mut f: Vec<PathBuf> = fs::read_dir(&p).map_err(|e| e.to_string())?.flatten().map(|e| e.path()).filter(|f| f.is_file()).collect(); f.sort(); f } else { vec![p] };
            for f in files {
                let ext = f.extension().map(|x| x.to_string_lossy().to_lowercase()).unwrap_or_default();
                let name: String = f.file_name().unwrap_or_default().to_string_lossy().into();
                if ext == "zip" {
                    let posts = xarchive::posts(&xarchive::read_zip(&f)?)?;
                    if posts.is_empty() { return Err("This X archive holds no posts of your own to learn from.".into()) }
                    add.push(Source { name: format!("X archive, {} posts", posts.len()), chars: posts.iter().map(|p| p.chars().count()).sum(), path: f, per_line: false }); continue;
                }
                if !TEXT.contains(&ext.as_str()) { continue }
                let Ok(t) = String::from_utf8(fs::read(&f).map_err(|e| format!("{}: {e}", f.display()))?) else { continue };
                if ext == "js" && !xarchive::is_posts_js(&t) { continue } // of .js files, only an X archive's posts
                // one example per line for lists of short posts, otherwise paragraphs
                add.push(Source { name, chars: t.chars().count(), per_line: !t.contains("\n\n") && t.lines().count() > 20, path: f });
            }
        }
        if let Some(t) = text.filter(|t| !t.trim().is_empty()) {
            let p = home().join("data").join(format!("pasted-{:x}.txt", now_ms())); fs::create_dir_all(p.parent().unwrap()).map_err(|e| e.to_string())?;
            fs::write(&p, &t).map_err(|e| e.to_string())?;
            add.push(Source { name: PASTED.into(), chars: t.chars().count(), per_line: !t.contains("\n\n") && t.lines().count() > 20, path: p });
        }
        if add.is_empty() { return Err("No readable text found. Use .txt, .md or .jsonl files, or your X archive (.zip).".into()) }
        let mut e = st.lock(); e.data.extend(add); Ok(data_info(&e))
    }).await
}

#[tauri::command]
async fn clear_data(app: AppHandle) -> Res<DataInfo> {
    blocking(move || { let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; let mut e = st.lock(); e.data.clear(); e.lessons.clear(); Ok(data_info(&e)) }).await
}

// ---------- training ----------

#[derive(Deserialize)]
struct TrainOpts { steps: usize, rank: usize, lr: f32, seq: usize, batch: usize, /** go on from what this version already learned */ #[serde(default)] resume: bool, /** only the lessons that come from chats */ #[serde(default)] lessons: bool }

/// What to call a new version: after its text, or the next number of the version it goes on from.
fn next_title(from: Option<&str>, model: &str, first: Option<&str>) -> String {
    if let Some(t) = from {
        return match t.rsplit_once(' ').and_then(|(a, n)| n.parse::<u32>().ok().map(|n| (a, n))) { Some((a, n)) if (2..1000).contains(&n) => format!("{a} {}", n + 1), _ => format!("{t} 2") };
    }
    let n = first.unwrap_or("");
    if n.is_empty() || n == PASTED || n.starts_with(LESSON) { return format!("My {}", model.rsplit('/').next().unwrap_or(model)) }
    let n = n.rsplit_once('.').filter(|x| x.1.len() <= 8 && !x.1.contains(' ')).map_or(n, |x| x.0);
    n.trim().chars().take(40).collect()
}
/// A new folder under runs/: the model's name, then the time in hexadecimal milliseconds.
fn run_dir(name: &str) -> PathBuf {
    let mut slug: String = name.chars().map(|c| if c.is_alphanumeric() || c == '.' || c == '_' { c } else { '-' }).collect();
    while slug.contains("--") { slug = slug.replace("--", "-") }
    runs_dir().join(format!("{}-{:x}", slug.trim_matches('-'), now_ms()))
}
fn abs(p: &Path) -> String { let c = fs::canonicalize(p).unwrap_or(p.to_path_buf()); c.to_string_lossy().trim_start_matches(r"\\?\").to_string() }

#[tauri::command]
async fn train(app: AppHandle, opts: TrainOpts) -> Res<Value> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; st.stop.store(false, Ordering::SeqCst);
        let mut guard = st.lock(); let e = &mut *guard;
        if e.cur.is_none() { return Err("Open a model first.".into()) }
        // a handful of answers to get right is another job than learning from a body of text
        if opts.lessons || (e.data.is_empty() && !e.lessons.is_empty()) { return talk::learn(&app, &st, e, &opts) }
        if e.data.is_empty() { return Err("Add some text to learn from first.".into()) }
        train_text(&app, &st, e, &opts)
    }).await
}

fn train_text(app: &AppHandle, st: &St, e: &mut Engine, o: &TrainOpts) -> Res<Value> {
    let t0 = Instant::now(); let dev = resolve(&e.compute, e.cur.as_ref().unwrap().params());
    let l = e.cur.as_mut().unwrap();
    let (seq, steps, batch, rank) = (o.seq.clamp(16, l.m.cfg.max_pos), o.steps.clamp(1, 100_000), o.batch.clamp(1, 64), o.rank.clamp(1, 256));
    let mut ex = vec![];
    for s in &e.data { ex.extend(data::examples(&s.path, &l.tok, l.tpl.as_ref(), l.m.cfg.eos.first().cloned(), s.per_line, seq).map_err(|x| format!("{}: {x}", s.name))?) }
    if ex.is_empty() { return Err("Not enough text yet: add more.".into()) }
    let mut rng = Rng::new(1); for i in (1..ex.len()).rev() { ex.swap(i, (rng.uniform() * (i + 1) as f64) as usize % (i + 1)) }
    // a tenth is held out to measure progress honestly; with very little text, progress is measured on the text itself
    let n_held = if ex.len() >= 5 { ((ex.len() as f64 * 0.1).round() as usize).max(1) } else { 0 };
    let held_part = ex.split_off(ex.len() - n_held); let held_ok = !held_part.is_empty(); let held = if held_ok { held_part } else { ex.clone() };

    let resume = o.resume && l.lora.is_some();
    let title = next_title(if resume { l.title.as_deref() } else { None }, &l.name, e.data.first().map(|s| s.name.as_str()));
    let known = l.run.as_ref().filter(|_| resume).and_then(|r| fs::read_to_string(r.join("lessons.jsonl")).ok());
    l.set_adapter(false);
    let mut lora = match l.lora.take() { Some(x) if resume => x, _ => Lora::new(&l.m, rank, 2.0 * rank as f32, &[true; TARGETS.len()], 0) };
    l.run = None; l.title = None; l.mind = Mind::default();
    let params = l.params(); let trainable: usize = lora.tensors(&l.m).iter().map(|t| t.2.len()).sum();
    let tokens: usize = ex.iter().map(|x| x.0.len()).sum(); let per = tokens as f64 / ex.len() as f64 * batch as f64;
    app.emit("train", json!({"phase": "start", "device": dev_label(dev), "steps": steps, "trainable": trainable, "params": params, "train_tokens": tokens, "val_tokens": held.iter().map(|x| x.0.len()).sum::<usize>(), "held": held_ok})).ok();
    let v0 = train::eval_loss(&l.m, Some(&lora), &held)?;
    app.emit("train", json!({"phase": "eval", "step": 0, "val": v0})).ok();
    let opts = Opts { steps, lr: o.lr, batch, warmup: 10.min(steps / 2).max(1), clip: 1.0, wd: 0.0, eval_every: (steps / 12).clamp(5, 100), seed: 1, budget: 1_500_000_000 };
    let (mut best, mut best_l, mut ema, mut last_eval, mut done, mut stopped) = (v0, None::<Lora>, f32::NAN, 0, 0, false);
    let mut log = vec![json!({"step": 0, "val": v0})];
    let on = |p: &Progress, _: &Model, lo: Option<&Lora>| {
        done = p.step; ema = if ema.is_nan() { p.loss } else { 0.9 * ema + 0.1 * p.loss };
        app.emit("train", json!({"phase": "step", "step": p.step, "steps": steps, "loss": p.loss, "ema": ema, "lr": p.lr, "secs": p.secs, "tok_s": p.step as f64 * per / p.secs.max(1e-9)})).ok();
        if let Some(v) = p.eval {
            last_eval = p.step; app.emit("train", json!({"phase": "eval", "step": p.step, "val": v})).ok(); log.push(json!({"step": p.step, "train": ema, "val": v, "secs": p.secs}));
            if v < best { best = v; best_l = lo.cloned() }
        }
        if st.stop.load(Ordering::SeqCst) { stopped = true; return false } true
    };
    match dev {
        Dev::Gpu(f) => owlore_gpu::train(&l.m, &mut lora, f, &ex, &held, &opts, on)?,
        Dev::Cpu => train::train(&mut l.m, Some(&mut lora), &ex, &held, &opts, on)?,
    }
    if stopped && done > last_eval {
        let v = train::eval_loss(&l.m, Some(&lora), &held)?; app.emit("train", json!({"phase": "eval", "step": done, "val": v})).ok();
        if v < best { best = v; best_l = None }
    }
    // keep the checkpoint that did best on the held-out text
    let lora = best_l.unwrap_or(lora);
    let out = run_dir(&l.name); let secs = t0.elapsed().as_secs_f64();
    export::save_adapter(&l.m, &lora, &out, &abs(&l.dir))?;
    let n_lessons = known.as_ref().map_or(0, |k| k.lines().filter(|x| !x.trim().is_empty()).count());
    if let Some(k) = known { fs::write(out.join("lessons.jsonl"), k).map_err(|x| x.to_string())?; } // what its chats taught it stays on the list
    write_json(&out.join("train_log.json"), &json!({"title": title, "base": abs(&l.dir), "device": dev_label(dev), "lessons": n_lessons, "base_val": v0, "best_val": best, "steps": done, "secs": secs, "log": log}))?;
    l.lora = Some(lora); l.set_adapter(true); l.run = Some(out.clone()); l.title = Some(title.clone());
    let r = json!({"phase": "done", "base_val": v0, "best_val": best, "steps": done, "stopped": stopped, "held": held_ok, "title": title, "out": out, "secs": secs});
    app.emit("train", r.clone()).ok(); Ok(r)
}

#[tauri::command]
fn stop(app: AppHandle) { app.state::<St>().stop.store(true, Ordering::SeqCst) }

// ---------- before and after ----------

#[derive(Deserialize)]
struct GenOpts { id: String, prompt: String, max: usize, temperature: f32, top_p: f32, adapter: bool, #[serde(default)] chat: bool, #[serde(default)] system: String }

#[tauri::command]
async fn generate_text(app: AppHandle, opts: GenOpts) -> Res<String> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; st.stop.store(false, Ordering::SeqCst);
        let mut guard = st.lock(); let e = &mut *guard; let dev = resolve(&e.compute, e.cur.as_ref().map_or(0, |l| l.params()));
        let l = e.cur.as_mut().ok_or("Open a model first.")?;
        l.set_adapter(opts.adapter);
        let ids = match (&l.tpl, opts.chat) {
            (Some(t), true) => {
                let mut msgs = vec![]; if !opts.system.trim().is_empty() { msgs.push(json!({"role": "system", "content": opts.system})) }
                msgs.push(json!({"role": "user", "content": opts.prompt})); l.tok.encode(&t.render(&Value::Array(msgs), None, true)?, false)?
            }
            _ => l.tok.encode(&opts.prompt, true)?,
        };
        let s = Sampler { temperature: opts.temperature.max(0.0), top_k: 50, top_p: opts.top_p.clamp(0.05, 1.0), repeat_penalty: 1.1 };
        let mut acc: Vec<u32> = vec![];
        let (out, _) = l.answer(dev, &ids, opts.max, &s, now_ms(), |tok, t| {
            acc.push(t); let txt = tok.decode(&acc); if !txt.ends_with('\u{FFFD}') { app.emit("gen", json!({"id": opts.id, "text": txt})).ok(); }
            !st.stop.load(Ordering::SeqCst)
        })?;
        Ok(l.tok.decode(&out))
    }).await
}

// ---------- export ----------

/// Can this computer train a model, and how large a one? A real training run of a few seconds.
#[tauri::command]
async fn pc_test(app: AppHandle) -> Res<Value> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; let mut e = st.lock(); if let Some(l) = e.cur.as_mut() { l.gpu = None; l.mind = Mind::default() } // the card is given back first
        owlore_gpu::pc::measure(&mut |s, v| { app.emit("pc", json!({"text": s, "at": v})).ok(); })
    }).await
}
/// Open X in the user's browser with a text ready. They read it and post it themselves.
#[tauri::command]
fn post_on_x(text: String) -> Res<()> {
    let q: String = text.chars().take(600).collect::<String>().bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect(); let url = format!("https://x.com/intent/post?text={q}");
    let (cmd, args): (&str, Vec<&str>) = if cfg!(windows) { ("rundll32", vec!["url.dll,FileProtocolHandler", &url]) } else if cfg!(target_os = "macos") { ("open", vec![&url]) } else { ("xdg-open", vec![&url]) };
    std::process::Command::new(cmd).args(args).spawn().map(|_| ()).map_err(|e| format!("The browser did not open: {e}"))
}

/// The 3D engine, in a window of its own.
#[tauri::command]
async fn studio_open(app: tauri::AppHandle) -> Res<()> {
    if let Some(w) = app.get_webview_window("studio") { w.unminimize().ok(); return w.set_focus().map_err(|e| e.to_string()) }
    tauri::WebviewWindowBuilder::new(&app, "studio", tauri::WebviewUrl::App("studio/index.html".into())).title("Owlore 3D").inner_size(1360.0, 840.0).min_inner_size(860.0, 560.0).build().map(|_| ()).map_err(|e| e.to_string())
}
/// What the studio made, where the person said: a picture, a film, a model or a text, and nothing else.
#[tauri::command]
fn studio_save(r: tauri::ipc::Request<'_>) -> Res<()> {
    let path = r.headers().get("path").and_then(|p| p.to_str().ok()).map(plain).ok_or("no name for the file")?; let tauri::ipc::InvokeBody::Raw(b) = r.body() else { return Err("nothing to save".into()) };
    if !kept(&path, b) { return Err("this is not what the name of the file says".into()) } fs::write(&path, b).map_err(|e| format!("{path}: {e}"))
}
/// %C3%A9 back to é.
fn plain(s: &str) -> String { let b = s.as_bytes(); let (mut o, mut i) = (vec![], 0); while i < b.len() { match (b[i], s.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok())) { (b'%', Some(x)) => { o.push(x); i += 3 } _ => { o.push(b[i]); i += 1 } } } String::from_utf8_lossy(&o).into_owned() }
fn kept(path: &str, b: &[u8]) -> bool { match Path::new(path).extension().and_then(|x| x.to_str()).map(|x| x.to_lowercase()).as_deref() { Some("png") => b.starts_with(b"\x89PNG"), Some("mp4") => b.len() > 32 && &b[4..8] == b"ftyp", Some("glb") => b.starts_with(b"glTF"), Some("phi") => std::str::from_utf8(b).is_ok(), Some("svg") => b.starts_with(b"<?xml") && std::str::from_utf8(b).is_ok_and(|s| s.trim_end().ends_with("</svg>")), Some("dxf") => b.starts_with(b"0\nSECTION") && b.ends_with(b"EOF\n"), _ => false } }

/// The film of a token, made in the page: an mp4 and nothing else.
#[tauri::command]
fn save_film(path: String, mp4: Vec<u8>) -> Res<()> { if mp4.len() < 32 || &mp4[4..8] != b"ftyp" || !path.to_lowercase().ends_with(".mp4") { return Err("not an mp4 video".into()) } std::fs::write(&path, mp4).map_err(|e| e.to_string()) }
/// The before and after image drawn by the page, saved where the person chose.
#[tauri::command]
async fn save_card(path: String, png: Vec<u8>) -> Res<()> {
    if !png.starts_with(b"\x89PNG") { return Err("not a PNG image".into()) }
    fs::write(&path, png).map_err(|e| format!("{path}: {e}"))
}

#[tauri::command]
async fn export_model(app: AppHandle, kind: String, dest: String, weights: Option<String>) -> Res<String> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?;
        let mut e = st.lock(); let l = e.cur.as_mut().ok_or("Open a model first.")?;
        let dest = PathBuf::from(dest);
        match kind.as_str() {
            "adapter" => { let lora = l.lora.as_ref().ok_or("Train first: there is no adapter yet.")?; export::save_adapter(&l.m, lora, &dest, &abs(&l.dir))?; }
            "merged" => { l.set_adapter(true); export::save_merged(&l.m, None, &l.dir, &dest, Dt::BF16)?; }
            "gguf" => {
                l.set_adapter(true);
                let fmt = match weights.as_deref().unwrap_or("q8") { "f32" => GFmt::F32, "f16" => GFmt::F16, "q4" => GFmt::Q4, _ => GFmt::Q8 };
                let name = l.title.clone().unwrap_or_else(|| l.name.rsplit('/').next().unwrap_or("model").to_string());
                gguf::write(&l.m, &l.tok, &l.dir, &dest, fmt, &name)?;
                // a Modelfile next to it, so `ollama create mine -f Modelfile` works as it is
                if let (Some(dir), Some(f)) = (dest.parent(), dest.file_name()) {
                    let mf = dir.join("Modelfile"); if !mf.exists() { fs::write(&mf, format!("FROM ./{}\n", f.to_string_lossy())).map_err(|x| format!("{}: {x}", mf.display()))? }
                }
            }
            _ => return Err(format!("unknown export {kind}")),
        }
        Ok(dest.to_string_lossy().into())
    }).await
}

#[tauri::command]
fn status(app: AppHandle) -> Value {
    let st = app.state::<St>();
    if st.busy.load(Ordering::SeqCst) { return json!({"busy": true}) }
    let e = st.lock();
    json!({"busy": false, "model": e.cur.as_ref().map(|l| info(l, &e.compute)), "run": e.cur.as_ref().and_then(|l| l.run.clone()), "compute": e.compute,
        "data": data_info(&e), "runs_dir": runs_dir(), "models_dir": models_dir(), "home": home()})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_studio_only_saves_what_it_makes() { assert_eq!(plain("C%3A%5C%C3%89t%C3%A9%5Ca%20b.png"), "C:\\Été\\a b.png"); assert_eq!(plain("100%"), "100%"); assert!(kept("a.PNG", b"\x89PNG1234") && kept("b.phi", "ball 1 # é".as_bytes()) && kept("c.glb", b"glTF\x02") && kept("d.svg", b"<?xml version=\"1.0\"?>\n<svg></svg>\n") && kept("e.dxf", b"0\nSECTION\n0\nEOF\n")); for (p, b) in [("a.exe", &b"MZ"[..]), ("a.png", b"MZ"), ("a", b"glTF"), ("a.mp4", b"glTF"), ("a.svg", b"MZ"), ("a.dxf", b"<svg>")] { assert!(!kept(p, b), "{p}") } }
    #[test]
    fn a_new_version_gets_a_name() {
        let t = |f: Option<&str>, n: &str| next_title(f, "HuggingFaceTB/SmolLM2-135M-Instruct", Some(n));
        assert_eq!(t(None, "notes.txt"), "notes"); assert_eq!(t(None, "X archive, 1200 posts"), "X archive, 1200 posts");
        assert_eq!(t(None, "Chat: What is 2.5% of 80?"), "My SmolLM2-135M-Instruct"); assert_eq!(t(None, PASTED), "My SmolLM2-135M-Instruct");
        assert_eq!(t(Some("notes"), "x"), "notes 2"); assert_eq!(t(Some("notes 2"), "x"), "notes 3"); assert_eq!(t(Some("Best of 2024"), "x"), "Best of 2024 2");
    }
}

fn main() {
    let b = tauri::Builder::default().plugin(tauri_plugin_dialog::init()).manage(St::default()).manage(nali::Nali::default())
        // while Nali is on the screen, closing the window leaves him there: he opens it again, or is switched off
        .on_window_event(|w, e| if let tauri::WindowEvent::CloseRequested { api, .. } = e { if w.label() == "main" && w.app_handle().get_webview_window("nali").is_some() { w.hide().ok(); api.prevent_close(); } } else if let tauri::WindowEvent::Moved(p) = e { if w.label() == "nali" { nali::moved(w.app_handle(), p.x, p.y) } });
    #[cfg(not(feature = "selftest"))]
    let b = b.invoke_handler(tauri::generate_handler![hardware, set_compute, list_models, open_model, download_model, add_data, clear_data, train, stop, generate_text, export_model, save_card, save_film, studio_open, studio_save, pc_test, post_on_x, status,
        nali::skin_get, nali::skin_set, nali::nali_get, nali::nali_set, nali::nali_size, nali::nali_open, nali::nali_copied, nali::deck, nali::deck_make, nali::deck_call,
        talk::chat, talk::chats, talk::chat_get, talk::chat_put, talk::chat_delete, talk::add_lessons, talk::rename_run,
        tokens::tokens, tokens::token_check, tokens::token_open, tokens::token_forget, tokens::token_rule, tokens::token_call, tokens::token_key]).setup(|app| { nali::start(app.handle()); Ok(()) });
    #[cfg(feature = "selftest")]
    let b = b.invoke_handler(tauri::generate_handler![hardware, set_compute, list_models, open_model, download_model, add_data, clear_data, train, stop, generate_text, export_model, save_card, save_film, studio_open, studio_save, pc_test, post_on_x, status,
        nali::skin_get, nali::skin_set, nali::nali_get, nali::nali_set, nali::nali_size, nali::nali_open, nali::nali_copied, nali::deck, nali::deck_make, nali::deck_call,
        talk::chat, talk::chats, talk::chat_get, talk::chat_put, talk::chat_delete, talk::add_lessons, talk::rename_run,
        tokens::tokens, tokens::token_check, tokens::token_open, tokens::token_forget, tokens::token_rule, tokens::token_call, tokens::token_key,
        selftest::selftest_log, selftest::selftest_eval, selftest::selftest_copy, selftest::selftest_nali, selftest::selftest_env, selftest::selftest_text, selftest::selftest_dir, selftest::selftest_shot, selftest::selftest_check, selftest::selftest_done])
        .setup(|app| { nali::start(app.handle()); selftest::start(app); Ok(()) });
    b.run(tauri::generate_context!()).expect("could not start Owlore");
}
