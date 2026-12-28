//! End-to-end check of the real app: the page's own `__selftest` clicks through every step, and
//! `selftest_check` reads back what it exported. Built only with `--features selftest`.
use super::*;

fn dir() -> PathBuf { std::env::var("OWLORE_SELFTEST_DIR").map(Into::into).unwrap_or_else(|_| std::env::temp_dir().join("owlore-selftest")) }
/// A line of the run, on stdout and in log.txt (a release build on Windows may have no console to print to).
#[tauri::command] pub fn selftest_log(line: String) {
    println!("[selftest] {line}");
    fs::create_dir_all(dir()).ok(); if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(dir().join("log.txt")) { writeln!(f, "[selftest] {line}").ok(); }
}
#[tauri::command] pub fn selftest_text() -> String { fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/reference.md")).unwrap_or_default() }
#[tauri::command] pub fn selftest_env(name: String) -> Option<String> { std::env::var(format!("OWLORE_SELFTEST_{name}")).ok() }
#[tauri::command] pub fn selftest_dir() -> String { let d = dir(); fs::create_dir_all(&d).ok(); d.to_string_lossy().into() }
/// A picture of the app's window, for looking at the run afterwards.
#[tauri::command] pub async fn selftest_shot(app: AppHandle, name: String, window: Option<String>) {
    std::thread::sleep(std::time::Duration::from_millis(600));
    let out = dir().join(format!("{name}.png")); fs::create_dir_all(dir()).ok();
    let Some(w) = app.get_webview_window(window.as_deref().unwrap_or("main")) else { return };
    let (Ok(p), Ok(z)) = (w.outer_position(), w.outer_size()) else { return };
    #[cfg(windows)] {
        use std::os::windows::process::CommandExt;
        let ps = format!("Add-Type -AssemblyName System.Drawing; $i=New-Object System.Drawing.Bitmap {w},{h}; $g=[System.Drawing.Graphics]::FromImage($i); $g.CopyFromScreen({x},{y},0,0,$i.Size); $i.Save('{o}')", w = z.width, h = z.height, x = p.x, y = p.y, o = out.display());
        // 0x08000000: CREATE_NO_WINDOW, so no console flashes over the app
        let _ = std::process::Command::new("powershell").args(["-NoProfile", "-Command", &ps]).creation_flags(0x0800_0000).status();
    }
    #[cfg(not(windows))] { let _ = std::process::Command::new("import").args(["-window", "root", "-crop", &format!("{}x{}+{}+{}", z.width, z.height, p.x, p.y)]).arg(&out).status(); }
}
/// Where Nali stands: his window in logical pixels, and the screen.
#[tauri::command] pub fn selftest_nali(app: AppHandle) -> Option<[f64; 6]> { let w = app.get_webview_window("nali")?; let k = w.scale_factor().ok()?; let (p, s, m) = (w.outer_position().ok()?.to_logical::<f64>(k), w.inner_size().ok()?.to_logical::<f64>(k), w.primary_monitor().ok()??.size().to_logical::<f64>(k)); w.is_visible().ok()?.then_some([p.x, p.y, s.width, s.height, m.width, m.height]) }
/// Run a line in another window of the app.
#[tauri::command] pub fn selftest_eval(app: AppHandle, window: String, js: String) -> bool { app.get_webview_window(&window).is_some_and(|w| w.eval(js).is_ok()) }
/// Copy something, the way another program would. Returns what was there, so that the run can put it back.
#[tauri::command] pub fn selftest_copy(text: String) -> Option<String> { let mut c = arboard::Clipboard::new().ok()?; let was = c.get_text().ok(); c.set_text(text).ok(); was }
#[tauri::command] pub fn selftest_done(app: AppHandle, ok: bool) { selftest_log(if ok { "PASSED" } else { "FAILED" }.into()); app.exit(if ok { 0 } else { 1 }) }

/// The header and tensor table of a GGUF file, checked against the file's length: (architecture, tensors, tensor names).
pub fn read_gguf(p: &Path) -> Res<(String, usize, Vec<String>)> {
    let b = fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?; let mut at = 0usize;
    fn take<'a>(b: &'a [u8], at: &mut usize, n: usize) -> Res<&'a [u8]> { let s = b.get(*at..*at + n).ok_or("GGUF ends early")?; *at += n; Ok(s) }
    let u32_ = |at: &mut usize| -> Res<u32> { Ok(u32::from_le_bytes(take(&b, at, 4)?.try_into().unwrap())) };
    let u64_ = |at: &mut usize| -> Res<u64> { Ok(u64::from_le_bytes(take(&b, at, 8)?.try_into().unwrap())) };
    let str_ = |at: &mut usize| -> Res<String> { let n = u64_(at)? as usize; Ok(String::from_utf8_lossy(take(&b, at, n)?).into()) };
    if take(&b, &mut at, 4)? != b"GGUF" { return Err("not a GGUF file".into()) }
    if u32_(&mut at)? != 3 { return Err("not GGUF version 3".into()) }
    let (nt, nk) = (u64_(&mut at)? as usize, u64_(&mut at)?);
    let size = |t: u32| -> Res<usize> { Ok(match t { 0 | 4 | 5 | 6 => 4, 1 | 2 | 3 => 2, 7 => 1, 10 | 11 | 12 => 8, x => return Err(format!("value type {x}")) }) };
    let (mut arch, mut align) = (String::new(), 32u64);
    for _ in 0..nk {
        let k = str_(&mut at)?; let t = u32_(&mut at)?;
        match t {
            8 => { let v = str_(&mut at)?; if k == "general.architecture" { arch = v } }
            9 => { let (it, n) = (u32_(&mut at)?, u64_(&mut at)?); for _ in 0..n { if it == 8 { str_(&mut at)?; } else { take(&b, &mut at, size(it)? )?; } } }
            t => { let s = size(t)?; let v = take(&b, &mut at, s)?; if k == "general.alignment" { align = u32::from_le_bytes(v.try_into().unwrap()) as u64 } }
        }
    }
    let mut names = vec![]; let mut ends = vec![];
    for _ in 0..nt {
        let name = str_(&mut at)?; let nd = u32_(&mut at)?; let mut n = 1u64; for _ in 0..nd { n *= u64_(&mut at)? }
        let (ty, off) = (u32_(&mut at)?, u64_(&mut at)?);
        let bytes = match ty { 0 => n * 4, 1 => n * 2, 8 => n / 32 * 34, 2 => n / 32 * 18, t => return Err(format!("{name}: tensor type {t}")) };
        names.push(name); ends.push(off + bytes);
    }
    let start = (at as u64 + align - 1) / align * align;
    if let Some(e) = ends.iter().max() { if start + e > b.len() as u64 { return Err(format!("tensor data runs past the end of the file ({} > {})", start + e, b.len())) } }
    Ok((arch, nt, names))
}

/// Read back what the page exported into `out`: the adapter, the merged model and the GGUF, against the open model.
#[tauri::command]
pub async fn selftest_check(app: AppHandle, out: String) -> Res<Value> {
    blocking(move || {
        let st = app.state::<St>(); let mut e = st.lock(); let l = e.cur.as_mut().ok_or("no model open")?; let out = PathBuf::from(out);
        let mut lines = vec![]; let mut ok = true; let mut check = |c: bool, what: String| { ok &= c; lines.push(format!("{} {what}", if c { "ok  " } else { "FAIL" })) };
        // the adapter loads against the base and holds the same numbers as the one in memory
        let a = export::load_adapter(&l.m, &out.join("adapter"));
        check(a.as_ref().map_or(false, |a| l.lora.as_ref().map_or(false, |b| a.tensors(&l.m).iter().zip(b.tensors(&l.m)).all(|(x, y)| x.2 == y.2))), format!("adapter loads and matches: {}", a.as_ref().err().cloned().unwrap_or_default()));
        // the merged model answers like the model with its adapter (bfloat16, so close, not equal)
        l.set_adapter(true);
        match owlore_core::load(&out.join("merged")) {
            Ok((mm, _)) => {
                let ids = l.tok.encode("The quick brown fox", true)?; let (mut k1, mut k2) = (Kv::new(&l.m), Kv::new(&mm));
                let (a, b) = (prefill(&l.m, &ids, &mut k1), prefill(&mm, &ids, &mut k2));
                let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max); let top = |v: &[f32]| owlore_core::generate::argmax(v);
                check(top(&a) == top(&b) && d < 0.5, format!("merged model loads: same next token, largest logit difference {d:.4}"));
            }
            Err(x) => check(false, format!("merged model: {x}")),
        }
        let g = out.join("model.gguf");
        match read_gguf(&g) {
            Ok((arch, n, names)) => check(n == l.m.tensors().len() && names.iter().any(|x| x == "token_embd.weight") && !arch.is_empty(),
                format!("GGUF reads back: {arch}, {n} tensors (model has {}), {:.1} MB", l.m.tensors().len(), fs::metadata(&g).map_or(0.0, |m| m.len() as f64 / 1e6))),
            Err(x) => check(false, format!("GGUF: {x}")),
        }
        check(fs::read_to_string(out.join("Modelfile")).map_or(false, |s| s.starts_with("FROM ./model.gguf")), "Modelfile next to it".into());
        if let Some(r) = &l.run {
            let log = read_json(&r.join("train_log.json")).unwrap_or_default();
            let keys = ["title", "base", "device", "lessons", "base_val", "best_val", "steps", "secs"].iter().all(|k| !log[k].is_null());
            let n = fs::read_to_string(r.join("lessons.jsonl")).map_or(0, |s| s.lines().filter(|x| !x.trim().is_empty()).count());
            check(keys && Path::new(log["base"].as_str().unwrap_or("")).join("config.json").exists(), format!("run {} has train_log.json with every field, {n} lessons in lessons.jsonl", r.display()));
        }
        Ok(json!({"ok": ok, "lines": lines}))
    }).await
}

pub fn start(app: &tauri::App) {
    if std::env::var("OWLORE_SELFTEST").is_err() { return }
    let w = app.get_webview_window("main").expect("main window");
    std::thread::spawn(move || { std::thread::sleep(std::time::Duration::from_secs(3)); // OWLORE_SELFTEST_JS: another script to play in the window
        let js = std::env::var("OWLORE_SELFTEST_JS").ok().and_then(|p| fs::read_to_string(p).ok()).unwrap_or_else(|| "window.__selftest()".into()); w.eval(&js).ok(); });
}
