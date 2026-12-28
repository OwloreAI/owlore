//! The smaller commands: pull, info, eval, tokenize, predict, bench, gpu-info; and model names that are Hugging Face ids.
use crate::{has, num, opt, pos};
use owlore_core::{data, model::TARGETS, st, train::{self, Grads, Lora}, Cfg, Model, Res, Tokenizer};
use std::{fs, io::Read, path::{Path, PathBuf}, time::Instant};

/// A local folder, or a Hugging Face id like `Qwen/Qwen2.5-0.5B` (downloaded to models/ the first time).
pub fn resolve(arg: &str) -> Res<PathBuf> {
    let p = PathBuf::from(arg);
    if p.join("config.json").exists() || arg.starts_with('.') || arg.starts_with('/') || arg.contains('\\') || arg.contains(':') || arg.matches('/').count() != 1 { return Ok(p) }
    let local = Path::new("models").join(arg.replace('/', "--"));
    if !local.join("config.json").exists() { eprintln!("downloading {arg} from Hugging Face…"); pull_repo(arg, Path::new("models"))?; }
    Ok(local)
}

const WANT: [&str; 7] = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "model.safetensors.index.json"];

/// Download what a model folder needs (config, tokenizer, safetensors) into `base/org--name`.
/// Small models come in 4 bits when a light file is known (OWLORE_FULL=1 takes the full weights).
/// `HF_ENDPOINT` picks another server, `HF_TOKEN` opens gated models.
pub fn pull_repo(repo: &str, base: &Path) -> Res<PathBuf> {
    if repo.split('/').any(|s| s.is_empty() || s == "..") { return Err(format!("{repo}: expected an id like org/name")) }
    let ep = std::env::var("HF_ENDPOINT").unwrap_or("https://huggingface.co".into());
    let req = |url: &str| { let r = ureq::get(url); match std::env::var("HF_TOKEN") { Ok(t) => r.set("Authorization", &format!("Bearer {t}")), _ => r } };
    let fail = |e: ureq::Error| match e { ureq::Error::Status(401 | 403, _) => format!("{repo}: access refused; for a gated model accept its license on the Hub and set HF_TOKEN"), ureq::Error::Status(404, _) => format!("{repo}: not found on the Hub"), e => format!("{repo}: {e}") };
    let info: serde_json::Value = req(&format!("{ep}/api/models/{repo}")).call().map_err(fail)?.into_json().map_err(|e| e.to_string())?;
    let files: Vec<String> = info["siblings"].as_array().map(|s| s.iter().filter_map(|f| f["rfilename"].as_str().map(String::from)).collect()).unwrap_or_default();
    let out = base.join(repo.replace('/', "--"));
    let light = st::light(repo).filter(|_| !out.join("model.safetensors").exists());
    let mut get: Vec<String> = files.iter().filter(|f| WANT.contains(&f.as_str()) || (!f.contains('/') && f.ends_with(".safetensors"))).cloned().collect();
    if !get.iter().any(|f| f.ends_with(".safetensors")) { return Err(format!("{repo}: no safetensors weights in this repository")) }
    fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let fetch = |f: &str, url: &str| -> Res<()> {
        let dst = out.join(f); if dst.exists() { return Ok(()) }
        let r = req(url).call().map_err(fail)?;
        let total: u64 = r.header("Content-Length").and_then(|x| x.parse().ok()).unwrap_or(0);
        let part = out.join(format!("{f}.part")); let mut w = fs::File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
        let (mut rd, mut buf, mut got, mut last) = (r.into_reader(), vec![0u8; 1 << 20], 0u64, Instant::now());
        loop {
            let n = rd.read(&mut buf).map_err(|e| format!("{f}: {e}"))?; if n == 0 { break }
            std::io::Write::write_all(&mut w, &buf[..n]).map_err(|e| format!("{}: {e}", part.display()))?; got += n as u64;
            if last.elapsed().as_millis() > 500 { last = Instant::now(); eprint!("\r  {f}: {:.0} / {:.0} MB   ", got as f64 / 1e6, total as f64 / 1e6) }
        }
        if total > 0 && got != total { return Err(format!("{f}: download cut short ({got} of {total} bytes)")) }
        drop(w); fs::rename(&part, &dst).map_err(|e| e.to_string())?; eprintln!("\r  {f}: {:.1} MB          ", got as f64 / 1e6);
        Ok(())
    };
    if let Some(l) = light { // the light file when it arrives whole and opens, else the full weights
        let gguf = out.join("model.gguf");
        match fetch("model.gguf", &format!("{ep}/{l}")).and_then(|_| st::StFile::open(&gguf).map(|_| ())) { Ok(()) => get.retain(|f| !f.contains(".safetensors")), Err(e) => { eprintln!("  light download: {e}; getting the full weights"); fs::remove_file(&gguf).ok(); } }
    }
    for f in &get { fetch(f, &format!("{ep}/{repo}/resolve/main/{f}"))? }
    Ok(out)
}

/// Can this computer train an AI, and how large a one?
pub fn pc(a: &[String]) -> Res<()> {
    let r = owlore_gpu::pc::measure(&mut |s, _| eprint!("\r  {s}…{:20}", ""))?; eprintln!("\r{:60}", "");
    if has(a, "--json") { println!("{r}"); return Ok(()) }
    println!("{}\n", match r["most"].as_str() { Some(m) => format!("Yes. This computer has room to train a model of {m}."), None => "It can run small models, but it lacks the memory to train one.".into() });
    println!("{}\n", r["sizes"].as_array().into_iter().flatten().map(|x| format!("{} {}", if x["fits"] == true { "■" } else { "□" }, x["name"].as_str().unwrap_or(""))).collect::<Vec<_>>().join("   "));
    println!("measured   {:.0} tokens a second, training a model of 135M", r["tok_s"].as_f64().unwrap_or(0.0));
    println!("a book     {}, while learning from it", owlore_gpu::pc::time(r["book_s"].as_f64().unwrap_or(0.0)));
    if let Some(g) = r["gpu"].as_str() { println!("graphics   {g}{}", r["gpu_gb"].as_f64().map_or(String::new(), |g| format!(", {g:.0} GB"))) }
    println!("processor  {}, {} threads, {:.0} GB of memory", r["cpu"].as_str().unwrap_or("CPU"), r["threads"], r["ram_gb"].as_f64().unwrap_or(0.0)); Ok(())
}

fn human(n: usize) -> String { if n >= 1_000_000_000 { format!("{:.2}B", n as f64 / 1e9) } else if n >= 1_000_000 { format!("{:.1}M", n as f64 / 1e6) } else { format!("{:.1}K", n as f64 / 1e3) } }
fn read(p: &Path) -> Res<String> { fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display())) }
fn model_arg(a: &[String]) -> Res<PathBuf> { resolve(pos(a).first().ok_or("missing the model (a folder or a Hugging Face id)")?) }
fn tokenizer(dir: &Path) -> Res<Tokenizer> { Tokenizer::from_json(&read(&dir.join("tokenizer.json"))?) }
fn with_adapter(a: &[String], dir: &Path) -> Res<(Model, Tokenizer)> { owlore_core::load_with_adapter(dir, opt(a, "--adapter").map(Path::new)) }

pub fn pull(a: &[String]) -> Res<()> {
    let id = *pos(a).first().ok_or("usage: owlore pull <org/model> [--dir models]")?;
    println!("{}", pull_repo(id, Path::new(opt(a, "--dir").unwrap_or("models")))?.display()); Ok(())
}

pub fn info(a: &[String]) -> Res<()> {
    let dir = model_arg(a)?; let c = Cfg::from_json(&read(&dir.join("config.json"))?)?; let tok = tokenizer(&dir)?;
    let files = st::open_dir(&dir)?; let n: usize = files.iter().map(|f| f.numel()).sum();
    let tied = !files.iter().any(|f| f.has("lm_head.weight"));
    println!("{}: {} params, {} layers, dim {}, ffn {}, heads {}/{} (kv), head_dim {}, vocab {} (tokenizer {}), tied {tied}, rope θ {}{}",
        c.arch, human(n), c.layers, c.dim, c.ffn, c.heads, c.kv_heads, c.head_dim, c.vocab, tok.vocab_size(), c.theta, match c.rope_scaling["rope_type"].as_str().or(c.rope_scaling["type"].as_str()) { Some(t) if t != "default" => format!(" + {t} rope scaling"), _ => String::new() });
    println!("memory for the weights: f32 {:.0} MB · f16 {:.0} MB · q8 {:.0} MB · q4 {:.0} MB", n as f64 * 4.0 / 1e6, n as f64 * 2.0 / 1e6, n as f64 * 34.0 / 32.0 / 1e6, n as f64 * 18.0 / 32.0 / 1e6);
    Ok(())
}

pub fn eval(a: &[String]) -> Res<()> {
    let p = pos(a); let file = *p.get(1).ok_or("usage: owlore eval <model> <text file> [--adapter DIR] [--seq 128]")?;
    let dir = model_arg(a)?; let (m, tok) = with_adapter(a, &dir)?;
    let ex = data::examples(Path::new(file), &tok, None, None, false, num(a, "--seq", 128)?)?;
    // weighted by targets, so the mean is per token
    let (mut tot, mut cnt) = (0f64, 0usize);
    for (ids, mask) in &ex { let k = mask.iter().skip(1).filter(|m| **m).count(); tot += train::loss(&m, None, ids, mask, None, 1.0, false)? as f64 * k as f64; cnt += k }
    let l = tot / cnt.max(1) as f64;
    println!("{cnt} tokens · loss {l:.4} · perplexity {:.2}", l.exp()); Ok(())
}

pub fn tokenize(a: &[String]) -> Res<()> {
    let p = pos(a); let dir = model_arg(a)?; let tok = tokenizer(&dir)?;
    let txt = opt(a, "--text").or(p.get(1).copied()).unwrap_or("");
    let ids = tok.encode(txt, false)?;
    println!("{} characters -> {} tokens", txt.chars().count(), ids.len());
    for id in &ids { println!("{id:>7}  {:?}", tok.decode(&[*id])) }
    Ok(())
}

/// A conversation in the model's own format, the parts that training counts between ⟦ ⟧.
pub fn chat_text(a: &[String]) -> Res<()> {
    let dir = model_arg(a)?; let tok = tokenizer(&dir)?; let f = pos(a).get(1).copied().ok_or("usage: owlore chat-text <model> <messages.json>")?;
    let v: serde_json::Value = serde_json::from_str(&read(Path::new(f))?).map_err(|e| format!("{f}: {e}"))?; let msgs = v.get("messages").unwrap_or(&v);
    let (ids, mask) = owlore_core::chat::ChatTemplate::from_dir(&dir)?.ok_or("this model has no chat template")?.conversation(&tok, msgs, v.get("tools"))?;
    let (mut s, mut i) = (String::new(), 0);
    while i < ids.len() { let j = (i..ids.len()).find(|&j| mask[j] != mask[i]).unwrap_or(ids.len()); let t = tok.decode(&ids[i..j]); if mask[i] { s += &format!("⟦{t}⟧") } else { s += &t } i = j }
    println!("{}\n\n{} tokens, {} trained", s.trim_end(), ids.len(), mask.iter().filter(|m| **m).count()); Ok(())
}

/// The latest release, through the same script that installs it.
pub fn update() -> Res<()> {
    let repo = std::env::var("OWLORE_REPO").ok().or(option_env!("OWLORE_REPO").map(String::from)).filter(|r| !r.is_empty()).ok_or("this program was built by hand, so it does not know where releases are. Set OWLORE_REPO to a GitHub repository, such as owner/owlore")?;
    let api = std::env::var("OWLORE_API").unwrap_or("https://api.github.com".into());
    let v: serde_json::Value = match ureq::get(&format!("{api}/repos/{repo}/releases/latest")).set("User-Agent", "owlore").call() { Ok(r) => r.into_json().map_err(|e| e.to_string())?, Err(ureq::Error::Status(404, _)) => return Err(format!("{repo} has no release yet")), Err(e) => return Err(format!("GitHub does not answer: {e}")) };
    let (tag, mine) = (v["tag_name"].as_str().ok_or("no release found")?, concat!("v", env!("CARGO_PKG_VERSION")));
    if tag == mine { println!("{mine} is the latest version."); return Ok(()) } println!("{mine} here, {tag} on GitHub.");
    let exe = std::env::current_exe().map_err(|e| e.to_string())?; let bin = exe.parent().ok_or("where is this program?")?;
    let mut c = if cfg!(windows) { let mut c = std::process::Command::new("powershell"); c.args(["-NoProfile", "-Command", "iex $env:OWLORE_SCRIPT"]).env("OWLORE_SCRIPT", include_str!("../../../install.ps1")); c } else { let mut c = std::process::Command::new("sh"); c.args(["-c", include_str!("../../../install.sh")]); c };
    if c.env("OWLORE_REPO", repo).env("OWLORE_BIN", bin).env("OWLORE_UPDATE", "1").status().map_err(|e| e.to_string())?.success() { Ok(()) } else { Err("the update did not go through".into()) }
}

pub fn predict(a: &[String]) -> Res<()> {
    let dir = model_arg(a)?; let (m, tok) = with_adapter(a, &dir)?;
    let prompt = opt(a, "--prompt").unwrap_or(""); let ids = tok.encode(prompt, true)?;
    if ids.is_empty() { return Err("--prompt TEXT is required".into()) }
    let mut kv = owlore_core::model::Kv::new(&m); let mut lg = vec![]; for &t in &ids { lg = m.step(t, &mut kv) }
    let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let z: f64 = lg.iter().map(|x| ((x - mx) as f64).exp()).sum();
    println!("after {prompt:?} ({} tokens), the model expects:", ids.len());
    for (t, _) in train::likeliest(&lg, num(a, "--top", 10)?) {
        let p = ((lg[t as usize] - mx) as f64).exp() / z;
        println!("  {:>6.2}%  {:<16} {}", p * 100.0, format!("{:?}", tok.decode(&[t])), "#".repeat((p * 60.0).round() as usize))
    }
    Ok(())
}

pub fn bench(a: &[String]) -> Res<()> {
    let dir = model_arg(a)?; let mut m = if has(a, "--scratch") { Model::scratch(Cfg::from_json(&read(&dir.join("config.json"))?)?, 0) } else { owlore_core::load(&dir)?.0 };
    let (b, t, steps) = (num(a, "--batch", 4)?, num(a, "--seq", 256)?, num(a, "--steps", 5)?);
    let mut lora = (!has(a, "--full")).then(|| Lora::new(&m, num(a, "--lora", 16).unwrap_or(16), 32.0, &[true; TARGETS.len()], 0));
    let mut rng = owlore_core::generate::Rng::new(1);
    let ex: Vec<(Vec<u32>, Vec<bool>)> = (0..b).map(|_| ((0..t).map(|_| (rng.uniform() * m.vocab.min(30000) as f64) as u32).collect(), vec![true; t])).collect();
    let mut g = Grads::new(&m, lora.as_ref()); let mut opt = train::AdamW::new(0.0);
    let mut step = |m: &mut Model, lora: &mut Option<Lora>| -> Res<()> {
        for (ids, mask) in &ex { train::loss(m, lora.as_ref(), ids, mask, Some(&mut g), 1.0 / b as f32, train::activation_bytes(m, t) > 1_500_000_000)?; }
        match lora { Some(l) => opt.step(l.tensors_mut(), g.list(), 1e-5, 1.0), None => opt.step(m.tensors_mut(), g.list(), 1e-5, 1.0) } g.zero(); Ok(())
    };
    step(&mut m, &mut lora)?; let t0 = Instant::now();
    for _ in 0..steps { step(&mut m, &mut lora)? }
    let s = t0.elapsed().as_secs_f64() / steps.max(1) as f64;
    let params: usize = m.tensors().iter().map(|x| x.2.len()).sum(); let trainable: usize = lora.as_ref().map_or(params, |l| l.tensors(&m).iter().map(|x| x.2.len()).sum());
    println!("{{\"step_s\": {s:.4}, \"tok_s\": {:.1}, \"params\": {params}, \"trainable\": {trainable}}}", (b * t) as f64 / s); Ok(())
}

pub fn gpu_info() -> Res<()> {
    let g = owlore_gpu::Gpu::new()?; let l = g.device.limits();
    println!("{} · backend {:?} · {:?} · largest buffer {} MB", g.info.name, g.info.backend, g.info.device_type, l.max_storage_buffer_binding_size >> 20); Ok(())
}

