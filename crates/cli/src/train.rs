//! `owlore train <model dir> <data> [options]`: LoRA (default) or full fine-tuning on the CPU.
use owlore_core::{chat::ChatTemplate, data, export, model::TARGETS, st::Dt, train::{self, Lora, Opts}};
use std::path::{Path, PathBuf};

const HELP: &str = "owlore train <model> <data.txt|data.jsonl|x-archive.zip> [options]
  --out DIR          where the adapter (or the model, with --full) goes (default runs/<model name>)
  --lora R           LoRA rank (default 16); --alpha A (default 2R); --targets all|attn|q,k,v,o,gate,up,down
  --full             train every weight instead of LoRA
  --scratch          start from fresh weights (the model folder needs only config.json + tokenizer.json)
  --steps N | --epochs E (1)  --lr X (2e-4 LoRA, 2e-5 full)  --batch B (4)  --seq T (512)  --warmup N
  --per-line         one document per line (tweets, messages); default: blank-line separated
  data.jsonl         lines with prompt and completion (loss on completions), with a messages list (rendered with
                     the model's chat template, loss on assistant turns only), or with text
  archive.zip        the archive X gives you, or its data/tweets.js: trains on your own posts, one per document
  --val F (0.1)      held-out fraction   --eval-every N   --wd X (0)   --clip C (1)   --seed S   --memory-mb M (1500)
  --time S           stop after S seconds
  --gpu [--weights f32|f16|q8|q4]   train LoRA on the GPU, the frozen base in that format (q4 = QLoRA; default f16)
  --resume DIR       continue from a saved adapter (or, with --full, a saved checkpoint)";

pub fn main(a: &[String]) -> Result<(), String> {
    let pos = crate::pos(a);
    if pos.len() != 2 { return Err(HELP.into()) }
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map(|s| s.as_str());
    let num = |k: &str, d: f64| -> Result<f64, String> { opt(k).map_or(Ok(d), |s| s.parse().map_err(|_| format!("{k}: not a number: {s}"))) };
    let (dir, path) = (&crate::cmds::resolve(pos[0])?, Path::new(pos[1]));
    let full = a.iter().any(|x| x == "--full"); let scratch = a.iter().any(|x| x == "--scratch");
    let out = opt("--out").map(PathBuf::from).unwrap_or_else(|| Path::new("runs").join(dir.file_name().unwrap_or_default().to_string_lossy().rsplit("--").next().unwrap_or("run")));
    let resume = opt("--resume").map(Path::new);
    let (mut m, tok) = match (scratch, resume) {
        (true, _) => (owlore_core::Model::scratch(owlore_core::Cfg::from_json(&std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?)?, num("--seed", 1.0)? as u64),
                      owlore_core::Tokenizer::from_json(&std::fs::read_to_string(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?)?),
        (false, Some(r)) if full => owlore_core::load(r)?, // a full checkpoint is a model folder of its own
        _ => owlore_core::load(dir)?,
    };
    let full = full || scratch; // fresh weights have nothing for an adapter to sit on
    let gpu = crate::gpu_fmt(a)?; if gpu.is_some() && full { return Err("--gpu trains LoRA only; leave out --full/--scratch, or train on the CPU".into()) }
    let tmpl = ChatTemplate::from_dir(dir)?;
    let mut ex = data::examples(path, &tok, tmpl.as_ref(), m.cfg.eos.first().cloned(), a.iter().any(|x| x == "--per-line"), num("--seq", 512.0)? as usize)?;
    if ex.is_empty() { return Err(format!("{}: nothing to learn", path.display())) }
    let mut rng = owlore_core::generate::Rng::new(num("--seed", 1.0)? as u64);
    for i in (1..ex.len()).rev() { ex.swap(i, (rng.uniform() * (i + 1) as f64) as usize % (i + 1)) }
    let n_held = if ex.len() >= 5 { ((ex.len() as f64 * num(if opt("--val").is_some() { "--val" } else { "--held" }, 0.1)?).round() as usize).max(1) } else { 0 };
    let held = ex.split_off(ex.len() - n_held);
    let batch = num("--batch", 4.0)? as usize;
    let steps = match opt("--steps") { Some(_) => num("--steps", 0.0)? as usize, None => (num("--epochs", 1.0)? * ex.len() as f64 / batch as f64).ceil() as usize };
    let o = Opts {
        steps: steps.max(1), lr: num("--lr", if full { 2e-5 } else { 2e-4 })? as f32, batch, warmup: opt("--warmup").map_or(Ok((steps / 20).max(1) as f64), |_| num("--warmup", 0.0))? as usize,
        clip: num("--clip", 1.0)? as f32, wd: num("--wd", 0.0)? as f32, eval_every: num("--eval-every", (steps / 10).max(1) as f64)? as usize,
        seed: num("--seed", 1.0)? as u64, budget: (num("--memory-mb", 1500.0)? * 1e6) as usize,
    };
    let mut lora = if full { None } else if let Some(r) = resume { Some(export::load_adapter(&m, r)?) } else {
        let names: Vec<&str> = match opt("--targets").unwrap_or("all") { "all" => vec!["q", "k", "v", "o", "gate", "up", "down"], "attn" => vec!["q", "k", "v", "o"], t => t.split(',').collect() };
        let mut on = [false; 7];
        for n in &names { match TARGETS.iter().position(|t| t.trim_end_matches("_proj") == *n || t == n) { Some(i) => on[i] = true, None => return Err(format!("--targets: unknown {n}")) } }
        let r = num(if opt("--lora").is_some() { "--lora" } else { "--rank" }, 16.0)?;
        Some(Lora::new(&m, r as usize, num("--alpha", 2.0 * r)? as f32, &on, o.seed))
    };
    let tokens: usize = ex.iter().map(|e| e.0.len()).sum();
    eprintln!("{} examples ({tokens} tokens), {} held out; {} steps of {batch}, {} on {}",
        ex.len(), held.len(), o.steps, if full { "full fine-tune" } else { "LoRA" }, gpu.map_or(format!("{} threads", rayon_threads()), |w| format!("the GPU ({w:?} base)")));
    let mut saved = None; let limit = opt("--time").map(|_| num("--time", 0.0)).transpose()?;
    // shortcut: --time stops at the limit but keeps the step-based cosine schedule; tie the schedule to the clock if short runs end too hot
    let on = |p: &train::Progress, m: &owlore_core::Model, lora: Option<&Lora>| {
        let ev = p.eval.map_or(String::new(), |e| format!("  held-out {e:.4}"));
        eprintln!("step {:>5}/{}  loss {:.4}{ev}  lr {:.2e}  {:.0}s", p.step, o.steps, p.loss, p.lr, p.secs);
        if p.best {
            let r = match lora { Some(l) => export::save_adapter(m, l, &out, &dir.display().to_string()), None => export::save_merged(m, None, dir, &out, Dt::BF16) };
            match r { Ok(()) => saved = Some(p.eval), Err(e) => { eprintln!("could not save: {e}"); return false } }
        }
        if limit.is_some_and(|t| p.secs >= t) {
            eprintln!("time is up after {} steps", p.step);
            return false
        }
        true
    };
    // the GPU trainer reads its adapter back on `p.best` and at the end, so the saves above see current weights
    match gpu { Some(w) => owlore_gpu::train(&m, lora.as_mut().unwrap(), w, &ex, &held, &o, on)?, None => train::train(&mut m, lora.as_mut(), &ex, &held, &o, on)? }
    // stopped before any evaluation: save where it got to (the trainer has handed its weights back by now)
    if saved.is_none() { match &lora { Some(l) => export::save_adapter(&m, l, &out, &dir.display().to_string()), None => export::save_merged(&m, None, dir, &out, Dt::BF16) }?; saved = Some(None) }
    match saved {
        Some(e) => eprintln!("saved {} to {}{}", if full { "the model" } else { "the adapter" }, out.display(), e.map_or(String::new(), |e| format!(" (held-out loss {e:.4})"))),
        None => return Err("nothing was saved".into()),
    }
    Ok(())
}

fn rayon_threads() -> usize { std::thread::available_parallelism().map_or(1, |n| n.get()) }
