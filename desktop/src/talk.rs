//! Conversations: answering with everything said so far, keeping chats on this computer,
//! turning corrected answers into lessons, and the list of versions trained here.
//! Nothing in this file touches the network.

use super::*;
use owlore_core::lesson::{self, Lessons, Now};

#[derive(Deserialize)]
pub struct ChatOpts { id: String, messages: Vec<Value>, #[serde(default)] system: String, max: usize, temperature: f32, top_p: f32, adapter: bool, #[serde(default)] seed: u64 }

/// The prompt for `msgs`: the model's own chat template, or plain text for a model that only continues text.
fn encode(l: &Loaded, system: &str, msgs: &[Value]) -> Res<Vec<u32>> {
    let Some(t) = &l.tpl else {
        let text: Vec<&str> = msgs.iter().filter_map(|m| m["content"].as_str()).collect(); return l.tok.encode(&text.join("\n"), true);
    };
    let mut v: Vec<Value> = msgs.iter().map(|m| json!({"role": m["role"], "content": m["content"]})).collect();
    if !system.trim().is_empty() {
        v.insert(0, json!({"role": "system", "content": system}));
        if let Ok(s) = t.render(&Value::Array(v.clone()), None, true) { return l.tok.encode(&s, false) }
        // some templates refuse a system message: say it at the top of the first question instead
        v.remove(0); if let Some(m) = v.first_mut() { m["content"] = json!(format!("{system}\n\n{}", m["content"].as_str().unwrap_or(""))) }
    }
    l.tok.encode(&t.render(&Value::Array(v), None, true)?, false)
}

/// The latest part of the conversation that fits in `ctx` tokens with room to answer.
/// Whole exchanges are left out, oldest first; the last question always stays.
fn fit(l: &Loaded, system: &str, msgs: &[Value], ctx: usize, max: usize) -> Res<(Vec<u32>, usize)> {
    let room = max.min(ctx / 4).max(16); let mut from = 0;
    loop {
        let ids = encode(l, system, &msgs[from..])?;
        if ids.len() + room < ctx { return Ok((ids, from)) }
        match (from + 1..msgs.len()).find(|&i| msgs[i]["role"] == "user") {
            Some(i) => from = i,
            None => return Err(format!("This message is too long for the model: it holds {ctx} tokens at once. Shorten it.")),
        }
    }
}

/// Answer the last message of a conversation, streaming the text as `chat` events. What the model read for
/// the turns before stays in its cache, so only the new turn is read.
#[tauri::command]
pub async fn chat(app: AppHandle, opts: ChatOpts) -> Res<Value> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; st.stop.store(false, Ordering::SeqCst);
        let mut guard = st.lock(); let e = &mut *guard; let dev = resolve(&e.compute, e.cur.as_ref().map_or(0, |l| l.params()));
        let l = e.cur.as_mut().ok_or("Open a model first.")?;
        if opts.messages.last().map_or(true, |m| m["role"] != "user" || m["content"].as_str().map_or(true, |s| s.trim().is_empty())) { return Err("Write a message first.".into()) }
        l.set_adapter(opts.adapter);
        let ctx = l.context(matches!(dev, Dev::Gpu(_)) && !l.on);
        let max = opts.max.clamp(1, ctx); let (ids, dropped) = fit(l, &opts.system, &opts.messages, ctx, max)?;
        let s = Sampler { temperature: opts.temperature.max(0.0), top_k: 50, top_p: opts.top_p.clamp(0.05, 1.0), repeat_penalty: 1.1 };
        let (stop, id) = (&st.stop, &opts.id); let t0 = Instant::now(); let mut first = None; let mut acc: Vec<u32> = vec![]; let mut last = Instant::now();
        let (out, kept) = l.answer(dev, &ids, max, &s, if opts.seed == 0 { now_ms() } else { opts.seed }, |tok, t| {
            acc.push(t); let now = Instant::now(); let start = *first.get_or_insert(now);
            // about 25 updates a second are enough to read along
            if acc.len() == 1 || now.duration_since(last).as_millis() >= 40 {
                let txt = tok.decode(&acc);
                if !txt.ends_with('\u{FFFD}') { last = now; let d = now.duration_since(start).as_secs_f64(); app.emit("chat", json!({"id": id, "text": txt, "tokens": acc.len(), "tok_s": if d > 0.0 { (acc.len() - 1) as f64 / d } else { 0.0 }})).ok(); }
            }
            !stop.load(Ordering::SeqCst)
        })?;
        let secs = first.map_or(0.0, |f| f.elapsed().as_secs_f64()); let stopped = stop.load(Ordering::SeqCst);
        Ok(json!({"text": l.tok.decode(&out), "tokens": out.len(), "tok_s": if out.len() > 1 && secs > 0.0 { (out.len() - 1) as f64 / secs } else { 0.0 },
            "wait": first.map_or(0.0, |f| f.duration_since(t0).as_secs_f64()), "prompt": ids.len(), "kept": kept, "dropped": dropped, "context": ctx,
            "end": if stopped { "stopped" } else if out.len() >= max.min(ctx - ids.len() - 1) { "length" } else { "done" }}))
    }).await
}

// ---------- chats kept on this computer: chats/<id>.json ----------

fn chats_dir() -> PathBuf { home().join("chats") }
fn chat_file(id: &str) -> Res<PathBuf> {
    if id.is_empty() || id.len() > 40 || !id.bytes().all(|c| c.is_ascii_alphanumeric()) { return Err("not a chat".into()) }
    Ok(chats_dir().join(format!("{id}.json")))
}

/// The chats kept here, the latest first, without their messages.
#[tauri::command]
pub fn chats() -> Vec<Value> {
    let mut v: Vec<Value> = fs::read_dir(chats_dir()).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "json"))
        .filter_map(|p| read_json(&p).filter(|c| c["messages"].is_array()).map(|c| {
            // a chat from the terminal has no time of its own: its file's
            let t = c["updated"].as_f64().or_else(|| fs::metadata(&p).and_then(|m| m.modified()).ok().and_then(|m| m.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_millis() as f64));
            json!({"id": p.file_stem().unwrap().to_string_lossy(), "title": c["title"], "updated": t, "model": c["model"], "by": c["by"]})
        })).collect();
    v.sort_by(|a, b| b["updated"].as_f64().unwrap_or(0.0).total_cmp(&a["updated"].as_f64().unwrap_or(0.0))); v
}
#[tauri::command]
pub fn chat_get(id: String) -> Res<Value> { read_json(&chat_file(&id)?).filter(|c| c["messages"].is_array()).ok_or_else(|| "This chat could not be read.".into()) }
#[tauri::command]
pub fn chat_put(id: String, chat: Value) -> Res<()> { write_json(&chat_file(&id)?, &chat) }
#[tauri::command]
pub fn chat_delete(id: String) -> Res<()> { fs::remove_file(chat_file(&id)?).map_err(|e| e.to_string()) }

/// Put the lessons of one chat with what will be learned, replacing what that chat gave before.
/// `messages` may carry "weight": 0 on the answers that are only context.
#[tauri::command]
pub async fn add_lessons(app: AppHandle, id: String, name: String, messages: Vec<Value>) -> Res<DataInfo> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; let mut e = st.lock();
        if e.cur.as_ref().map_or(false, |l| l.tpl.is_none()) { return Err("This model only continues text: it has no chat format to learn from. Open an Instruct model.".into()) }
        if !lesson::teaches(&messages) { return Err("Correct an answer, or keep a good one, first.".into()) }
        e.lessons.retain(|r| r["chat"] != id.as_str());
        e.lessons.push(json!({"chat": id, "name": name, "messages": messages}));
        Ok(data_info(&e))
    }).await
}

/// Learn a handful of answers, and nothing else, through owlore_core::lesson: every step pairs one of them with
/// everyday conversations on which the model must go on answering as it did. It ends as soon as every answer is
/// known. The new version keeps every lesson of the version it goes on from.
pub fn learn(app: &AppHandle, st: &St, e: &mut Engine, o: &TrainOpts) -> Res<Value> {
    let l = e.cur.as_mut().ok_or("Open a model first.")?;
    let tpl = l.tpl.take().ok_or("This model has no chat template. Pick an Instruct model.")?;
    let r = learn_with(app, st, l, &tpl, &e.lessons, o); l.tpl = Some(tpl); r
}
fn learn_with(app: &AppHandle, st: &St, l: &mut Loaded, tpl: &ChatTemplate, now: &[Value], o: &TrainOpts) -> Res<Value> {
    let t0 = Instant::now();
    let resume = o.resume && l.lora.is_some();
    let before = l.run.as_ref().filter(|_| resume).and_then(|r| fs::read_to_string(r.join("lessons.jsonl")).ok()).unwrap_or_default();
    let rows = lesson::rows(&before, now);
    let mut ls = Lessons::new(&l.tok, tpl, &rows, o.seq.clamp(64, l.m.cfg.max_pos))?;
    let title = next_title(if resume { l.title.as_deref() } else { None }, &l.name, None);
    l.set_adapter(false);
    let mut lora = match l.lora.take() { Some(x) if resume => x, _ => lesson::new_lora(&l.m) };
    l.run = None; l.title = None;
    let trainable: usize = lora.tensors(&l.m).iter().map(|t| t.2.len()).sum();
    let (steps, n) = (ls.steps(), ls.n()); let mut ema = f32::NAN;
    app.emit("train", json!({"phase": "start", "device": dev_label(Dev::Cpu), "steps": steps, "trainable": trainable, "params": l.params(), "train_tokens": 0, "held": false, "lessons": n})).ok();
    let t = lesson::teach(&l.m, &mut lora, &l.tok, tpl, &mut ls, lesson::rate(&l.m), |now, _| {
        match now {
            Now::Read(p) => { app.emit("train", json!({"phase": "read", "share": p})).ok(); }
            Now::Worst { step, loss } => { app.emit("train", json!({"phase": "eval", "step": step, "val": loss})).ok(); }
            Now::Step { step, loss, lr } => {
                ema = if ema.is_nan() { loss } else { 0.9 * ema + 0.1 * loss }; let secs = t0.elapsed().as_secs_f64();
                app.emit("train", json!({"phase": "step", "step": step, "steps": steps, "loss": loss, "ema": ema, "lr": lr, "secs": secs, "tok_s": 0})).ok();
            }
        }
        !st.stop.load(Ordering::SeqCst)
    })?;
    let out = run_dir(&l.name); let secs = t0.elapsed().as_secs_f64();
    export::save_adapter(&l.m, &lora, &out, &abs(&l.dir))?;
    fs::write(out.join("lessons.jsonl"), rows.iter().map(|r| r.to_string() + "\n").collect::<String>()).map_err(|x| x.to_string())?;
    write_json(&out.join("train_log.json"), &json!({"title": title, "base": abs(&l.dir), "device": "cpu", "lessons": n, "base_val": t.first, "best_val": t.last, "steps": t.steps, "secs": secs}))?;
    let moved = lesson::moved(&lora);
    l.lora = Some(lora); l.set_adapter(true); l.run = Some(out.clone()); l.title = Some(title.clone());
    let r = json!({"phase": "done", "base_val": t.first, "best_val": t.last, "learned": t.last < lesson::LEARNED, "steps": t.steps, "stopped": t.stopped, "held": false, "lessons": n, "title": title, "out": out, "secs": secs, "moved": moved});
    app.emit("train", r.clone()).ok(); Ok(r)
}

// ---------- versions trained here: runs/<slug>-<hex time>/ ----------

/// The folder of the model a trained version sits on. Its path can change (the app moved, or the built-in
/// model runs from a new place), so the name finds it again.
pub fn base_of(app: &AppHandle, run: &Path) -> Res<PathBuf> {
    let log = read_json(&run.join("train_log.json")).unwrap_or_default(); let cfg = read_json(&run.join("adapter_config.json")).unwrap_or_default();
    let name = cfg["base_model_name_or_path"].as_str().unwrap_or("").to_string();
    let last = Path::new(&name).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let tries = [log["base"].as_str().map(PathBuf::from), Some(PathBuf::from(&name)), if last == "base-3m" { demo_dir(app) } else { None }, Some(models_dir().join(&last)), Some(models_dir().join(name.replace('/', "--")))];
    tries.into_iter().flatten().find(|d| d.join("config.json").exists()).ok_or_else(|| format!("This version was trained on {name}, which is not on this computer anymore. Download it again and it will open."))
}
pub fn title_of(run: &Path) -> String {
    let log = read_json(&run.join("train_log.json")).unwrap_or_default();
    if let Some(t) = log["title"].as_str().filter(|t| !t.is_empty()) { return t.into() }
    let n = run.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(); n.rsplit_once('-').map_or(n.clone(), |x| x.0.into())
}
/// When it was trained, in seconds: folder names end with the time in hexadecimal (milliseconds, or seconds for older ones).
fn when_of(run: &Path) -> u64 {
    let t = run.file_name().and_then(|n| n.to_string_lossy().rsplit_once('-').and_then(|x| u64::from_str_radix(x.1, 16).ok())).unwrap_or(0);
    if t > 100_000_000_000 { t / 1000 } else { t }
}

pub fn trained() -> Vec<Entry> {
    let mut ds: Vec<PathBuf> = fs::read_dir(runs_dir()).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.join("adapter_config.json").exists()).collect();
    ds.sort_by_key(|d| std::cmp::Reverse(when_of(d)));
    ds.into_iter().map(|d| {
        let on = read_json(&d.join("adapter_config.json")).and_then(|c| c["base_model_name_or_path"].as_str().map(|b| Path::new(b).file_name().map_or(b.to_string(), |n| n.to_string_lossy().replacen("--", "/", 1))));
        Entry { name: title_of(&d), size_mb: dir_mb(&d), when: when_of(&d), base: on, dir: d.to_string_lossy().into(), source: "trained" }
    }).collect()
}

/// Give a trained version the name it will have everywhere in the app (and in the terminal).
#[tauri::command]
pub async fn rename_run(app: AppHandle, dir: String, title: String) -> Res<String> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?;
        let d = PathBuf::from(&dir); let title: String = title.trim().chars().take(60).collect();
        if d.parent() != Some(runs_dir().as_path()) || !d.join("adapter_config.json").exists() { return Err("not a version trained here".into()) }
        if title.is_empty() { return Err("Give it a name.".into()) }
        let p = d.join("train_log.json"); let mut v = read_json(&p).filter(|v| v.is_object()).unwrap_or_else(|| json!({})); v["title"] = json!(title); write_json(&p, &v)?;
        if let Some(l) = st.lock().cur.as_mut() { if l.run.as_ref() == Some(&d) { l.title = Some(title.clone()) } }
        Ok(title)
    }).await
}
