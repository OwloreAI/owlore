//! GPU vs CPU on a model folder: logit error and greedy agreement per weight format, and RAM used while loading.
//! cargo run --release -p owlore-gpu --example gpu_check -- <model dir> [f32 f16 q8 q4] [--long]
//! --long uses one ~700-token prompt instead, so Gemma's 512-token sliding window is exercised.
use owlore_core::{generate::{argmax, Sampler}, Kv};
use owlore_gpu::{GpuModel, WFmt};
use std::{sync::{atomic::{AtomicBool, Ordering}, Arc}, time::Instant};

const PROMPTS: [&str; 3] = ["The capital of France is", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n", "Once upon a time, in a small village by the sea, there lived"];
const NEW: usize = 32;

/// (working set, private bytes) of this process, in bytes.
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

/// Run `f` while a thread samples memory every 2 ms; returns f's result and the peak (working set, private).
fn peak<T>(f: impl FnOnce() -> T) -> (T, (usize, usize)) {
    let stop = Arc::new(AtomicBool::new(false)); let s = stop.clone();
    let t = std::thread::spawn(move || { let mut m = mem(); while !s.load(Ordering::Relaxed) { let n = mem(); m = (m.0.max(n.0), m.1.max(n.1)); std::thread::sleep(std::time::Duration::from_millis(2)) } m });
    let r = f(); stop.store(true, Ordering::Relaxed); let m = t.join().unwrap(); let n = mem(); (r, (m.0.max(n.0), m.1.max(n.1)))
}
fn mb(b: usize) -> f64 { b as f64 / 1048576.0 }

fn main() -> Result<(), String> {
    let mut a: Vec<String> = std::env::args().collect();
    let long = a.iter().any(|x| x == "--long"); a.retain(|x| x != "--long");
    let dir = std::path::PathBuf::from(a.get(1).ok_or("usage: gpu_check <model dir> [f32 f16 q8 q4]")?);
    let fmts: Vec<WFmt> = if a.len() > 2 { a[2..].iter().map(|s| WFmt::parse(s).ok_or(format!("unknown format {s}"))).collect::<Result<_, _>>()? } else { vec![WFmt::F32, WFmt::F16, WFmt::Q8, WFmt::Q4] };

    // CPU reference: tokens of prompt + greedy continuation, and the logits after each of them
    let mut cases = vec![];
    {
        let (m, tok) = owlore_core::load(&dir)?; let t0 = Instant::now();
        let long_prompt = PROMPTS.join(" ").repeat(14);
        let prompts: Vec<&str> = if long { vec![&long_prompt] } else { PROMPTS.to_vec() };
        for p in prompts {
            let ids = tok.encode(p, true)?; let mut kv = Kv::new(&m);
            let mut lg = vec![]; for &t in &ids { lg = m.step(t, &mut kv) }
            let (mut toks, mut logits) = (ids.clone(), vec![]);
            for _ in 0..NEW { let t = argmax(&lg) as u32; logits.push(lg); toks.push(t); lg = m.step(t, &mut kv) }
            println!("prompt of {} tokens", ids.len()); cases.push((ids.len(), toks, logits));
        }
        println!("{}: CPU reference in {:.1}s, continuation of prompt 1: {:?}", dir.display(), t0.elapsed().as_secs_f32(), tok.decode(&cases[0].1[cases[0].0..]));
    }
    let base = mem(); println!("after CPU model dropped: working set {:.0} MB, private {:.0} MB", mb(base.0), mb(base.1));
    // what the GPU driver itself takes, so the load numbers below can be read against it
    { let g = owlore_gpu::Gpu::new()?; let m = mem(); println!("GPU device alone ({}): working set +{:.0} MB, private +{:.0} MB", g.describe(), mb(m.0.saturating_sub(base.0)), mb(m.1.saturating_sub(base.1))) }

    for f in fmts {
        let (g, (ws, pr)) = peak(|| GpuModel::load(&dir, f)); let mut g = g?;
        let after = mem();
        println!("\n[{}] load peak: working set +{:.0} MB, private +{:.0} MB; once loaded: working set +{:.0} MB, private +{:.0} MB (over the baseline)", f.name(), mb(ws.saturating_sub(base.0)), mb(pr.saturating_sub(base.1)), mb(after.0.saturating_sub(base.0)), mb(after.1.saturating_sub(base.1)));
        let (mut worst, mut all_same) = (0f32, true);
        for (i, (plen, toks, cpu)) in cases.iter().enumerate() {
            // teacher-forced on the CPU's tokens: logit error at every generated position
            g.truncate(0); let mut err = 0f32; let mut lg = vec![]; let t0 = Instant::now();
            for (j, &t) in toks[..toks.len() - 1].iter().enumerate() {
                lg = g.step(t);
                if j + 1 >= *plen { let c = &cpu[j + 1 - plen]; let range = c.iter().cloned().fold(f32::MIN, f32::max) - c.iter().cloned().fold(f32::MAX, f32::min); err = err.max(lg.iter().zip(c).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / range) }
            }
            let tps = (toks.len() - 1) as f32 / t0.elapsed().as_secs_f32(); drop(lg);
            // free-running greedy generation on the GPU
            let out = g.generate(&toks[..*plen], NEW, &Sampler::greedy(), 0, &[], |_| true);
            let agree = out.iter().zip(&toks[*plen..]).take_while(|(a, b)| a == b).count();
            all_same &= agree == NEW; worst = worst.max(err);
            println!("  prompt {}: max |dlogit| / logit range = {err:.2e}, greedy tokens agreeing = {agree}/{NEW}{}, {tps:.1} tok/s", i + 1, if out[..] == toks[*plen..] { " (identical)" } else { "" });
        }
        println!("  => worst relative logit error {worst:.2e}, all greedy continuations identical: {}", if all_same { "yes" } else { "no" });
    }
    Ok(())
}
