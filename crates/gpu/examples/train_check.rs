//! GPU LoRA training against the CPU engine on a model folder.
//! cargo run --release -p owlore-gpu --example train_check -- <model dir> curve [steps]   GPU f32 vs CPU loss curve, adapter saved and reloaded
//! cargo run --release -p owlore-gpu --example train_check -- <model dir> quant           f16/Q8/Q4 loss vs the CPU on the same dequantized weights
//! cargo run --release -p owlore-gpu --example train_check -- <model dir> run <fmt> [steps] [seq]   GPU only, with peak RAM
use owlore_core::{export, model::Model, st, train::{self, eval_loss, Ex, Lora, Opts}, Cfg};
use owlore_gpu::{pack, unpack, WFmt};
use std::{sync::{atomic::{AtomicBool, Ordering}, Arc}, time::Instant};

const TEXT: &str = "The river town woke slowly. Fishermen pulled their boats onto the gravel while the baker opened the shutters and set out loaves still warm from the oven. \
Children ran along the wall above the water, counting the gulls, and an old man mended a net with quick, patient fingers. \
By noon the market filled the square: apples and pears in wooden crates, cheese wrapped in cloth, baskets of eggs, and bright bolts of wool from the hill farms. \
Traders called out prices and argued about the weather, which everyone agreed would turn before the week was out. \
In the afternoon a cart arrived from the city with letters, newspapers and a crate of books for the schoolteacher, who carried them home two at a time. \
When the light faded the lamps were lit one by one, the boats rocked at their moorings, and the smell of supper drifted out of open windows. \
The teacher read late into the night, turning the pages carefully, and wrote down the words she wanted to explain to her pupils the next morning. \
Rain came at dawn, soft at first and then heavy, drumming on the roofs and filling the gutters, and the river rose brown and fast under the bridge.";

#[cfg(windows)]
fn mem() -> (usize, usize) {
    #[repr(C)] #[derive(Default)]
    struct Pmc { cb: u32, faults: u32, peak_ws: usize, ws: usize, qpp: usize, qp: usize, qnpp: usize, qnp: usize, pf: usize, peak_pf: usize, private: usize }
    #[link(name = "kernel32")]
    extern "system" { fn GetCurrentProcess() -> isize; fn K32GetProcessMemoryInfo(h: isize, p: *mut Pmc, cb: u32) -> i32; }
    let mut p = Pmc { cb: std::mem::size_of::<Pmc>() as u32, ..Default::default() };
    // SAFETY: p is a correctly sized PROCESS_MEMORY_COUNTERS_EX and the handle is the current-process pseudo handle.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut p, p.cb) }; (p.ws, p.private)
}
#[cfg(not(windows))]
fn mem() -> (usize, usize) { (0, 0) }
fn mb(b: usize) -> f64 { b as f64 / 1048576.0 }

/// Windows of `seq` tokens over the text, all learned; the last two held out.
fn data(dir: &std::path::Path, seq: usize) -> Result<(Vec<Ex>, Vec<Ex>), String> {
    let tok = owlore_core::Tokenizer::from_json(&std::fs::read_to_string(dir.join("tokenizer.json")).map_err(|e| e.to_string())?)?;
    let ids = tok.encode(&TEXT.repeat(4), true)?;
    let mut ex: Vec<Ex> = ids.chunks(seq).filter(|c| c.len() > 8).map(|c| (c.to_vec(), vec![true; c.len()])).collect();
    let held = ex.split_off(ex.len() - 2); Ok((ex, held))
}
fn opts(steps: usize) -> Opts { Opts { steps, lr: 1e-3, batch: 2, warmup: 2, clip: 1.0, wd: 0.0, eval_every: 5, seed: 1, budget: usize::MAX } }

/// `m` with every matrix replaced by what the GPU sees after storing it in `f`.
fn dequantized(m: &Model, dir: &std::path::Path, f: WFmt) -> Result<Model, String> {
    let ts: Vec<(String, Vec<usize>, Vec<f32>)> = m.tensors().into_iter().map(|(n, s, v)| {
        let v = if s.len() == 2 { unpack(f, &pack(f, v)) } else if m.cfg.gemma && n.ends_with("norm.weight") { v.iter().map(|x| x - 1.0).collect() } else { v.clone() };
        (n, s, v)
    }).collect();
    let refs: Vec<(String, Vec<usize>, &[f32])> = ts.iter().map(|(n, s, v)| (n.clone(), s.clone(), &v[..])).collect();
    let p = std::env::temp_dir().join("owlore_dq.safetensors"); std::fs::write(&p, st::write(&refs, st::Dt::F32)).map_err(|e| e.to_string())?; drop(ts);
    Model::load(Cfg::from_json(&std::fs::read_to_string(dir.join("config.json")).map_err(|e| e.to_string())?)?, &[st::StFile::open(&p)?])
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(a.get(1).ok_or("usage: train_check <model dir> curve|quant|run ...")?);
    let arg = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let base = mem();
    let m = owlore_core::load(&dir)?.0;
    let lora0 = Lora::new(&m, 8, 16.0, &[true; 7], 1);
    match a.get(2).map(|s| s.as_str()) {
        Some("curve") => {
            let (ex, held) = data(&dir, 64)?; let o = opts(arg(3, 20));
            println!("{} examples of <= 64 tokens, {} held out, {} steps of {}", ex.len(), held.len(), o.steps, o.batch);
            let mut cpu = vec![]; let mut lc = lora0.clone(); let t0 = Instant::now();
            train::train(&mut m.clone(), Some(&mut lc), &ex, &held, &o, |p, _, _| { eprintln!("cpu step {} {:.6}", p.step, p.loss); cpu.push((p.loss, p.eval)); true })?;
            let tc = t0.elapsed().as_secs_f32();
            let mut gpu = vec![]; let mut lg = lora0.clone(); let t0 = Instant::now();
            owlore_gpu::train(&m, &mut lg, WFmt::F32, &ex, &held, &o, |p, _, _| { eprintln!("gpu step {} {:.6}", p.step, p.loss); gpu.push((p.loss, p.eval)); true })?;
            let tg = t0.elapsed().as_secs_f32();
            let mut worst = 0f32;
            for (i, ((c, ce), (g, ge))) in cpu.iter().zip(&gpu).enumerate() {
                worst = worst.max((c - g).abs()); if let (Some(a), Some(b)) = (ce, ge) { worst = worst.max((a - b).abs()) }
                println!("step {:2}: loss cpu {c:.6} gpu {g:.6}{}", i + 1, match (ce, ge) { (Some(a), Some(b)) => format!("   held-out cpu {a:.6} gpu {b:.6}"), _ => String::new() });
            }
            let wd = lg.tensors(&m).iter().zip(lc.tensors(&m)).map(|(x, y)| x.2.iter().zip(y.2).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max)).fold(0f32, f32::max);
            println!("worst |loss difference| {worst:.2e}; worst |LoRA weight difference| after training {wd:.2e}; CPU {tc:.1}s, GPU {tg:.1}s");
            // the adapter saves and loads like the CPU's, and gives the same loss on the CPU
            let out = std::env::temp_dir().join("owlore_gpu_adapter"); export::save_adapter(&m, &lg, &out, "check")?;
            let back = export::load_adapter(&m, &out)?;
            println!("saved adapter reloaded: held-out loss on the CPU {:.6} (GPU said {:.6})", eval_loss(&m, Some(&back), &held)?, gpu.last().unwrap().1.unwrap());
        }
        Some("quant") => {
            let (ex, _) = data(&dir, 64)?; let ex = &ex[..4];
            for f in [WFmt::F16, WFmt::Q8, WFmt::Q4] {
                let lc = eval_loss(&dequantized(&m, &dir, f)?, Some(&lora0), ex)?;
                let mut g = owlore_gpu::GpuTrainer::new(&m, &lora0, f)?; let lg = g.eval_loss(ex)?;
                println!("[{}] loss on 4 examples: CPU on the dequantized weights {lc:.6}, GPU {lg:.6}, difference {:.1e}", f.name(), (lc - lg).abs());
            }
        }
        Some("run") => {
            let f = WFmt::parse(a.get(3).map_or("q4", |s| s.as_str())).ok_or("unknown format")?;
            let (ex, held) = data(&dir, arg(5, 128))?; let o = opts(arg(4, 20));
            let loaded = mem();
            let stop = Arc::new(AtomicBool::new(false)); let s = stop.clone();
            let peak = std::thread::spawn(move || { let mut m = mem(); while !s.load(Ordering::Relaxed) { let n = mem(); m = (m.0.max(n.0), m.1.max(n.1)); std::thread::sleep(std::time::Duration::from_millis(5)) } m });
            let mut lg = lora0.clone();
            owlore_gpu::train(&m, &mut lg, f, &ex, &held, &o, |p, _, _| {
                let m = mem(); println!("step {:2}: loss {:.4}{}  {:.1}s  (working set {:.0} MB, private {:.0} MB)", p.step, p.loss, p.eval.map_or(String::new(), |e| format!("  held-out {e:.4}")), p.secs, mb(m.0), mb(m.1)); true
            })?;
            stop.store(true, Ordering::Relaxed); let pk = peak.join().unwrap();
            println!("[{}] RAM: CPU f32 model loaded: working set {:.0} MB, private {:.0} MB; peak while training: working set {:.0} MB, private {:.0} MB (process start: {:.0} / {:.0} MB)",
                f.name(), mb(loaded.0), mb(loaded.1), mb(pk.0), mb(pk.1), mb(base.0), mb(base.1));
        }
        _ => return Err("second argument: curve, quant or run".into()),
    }
    Ok(())
}
