//! Can this computer train a model, and how large a one? A real training run of a few seconds on a model of 135M,
//! and what the memory has room for. Nothing here leaves the computer.
use owlore_core::{generate::Rng, model::TARGETS, train::{loss, AdamW, Grads, Lora}, Cfg, Model, Res};
use serde_json::{json, Value};
use std::{process::Command, time::Instant};

use crate::{GpuTrainer, WFmt};

/// The sizes people know, with their weights and the part of them that is one single matrix, both in billions.
pub const SIZES: [(&str, f64, f64); 6] = [("135M", 0.135, 0.028), ("360M", 0.362, 0.047), ("0.5B", 0.494, 0.136), ("1.5B", 1.54, 0.233), ("3B", 3.21, 0.394), ("8B", 8.03, 0.525)];
/// Bytes a weight takes in 4 bits: blocks of 32 with their scale.
const Q4: f64 = 18.0 / 32.0;
/// A book of 300 pages, in tokens.
const BOOK: f64 = 120_000.0;

/// A program's answer, or nothing. On Windows, without a console flashing on the screen.
fn ask(cmd: &str, args: &[&str]) -> Option<String> {
    let mut c = Command::new(cmd); c.args(args);
    #[cfg(windows)] { use std::os::windows::process::CommandExt; c.creation_flags(0x0800_0000); }
    let o = c.output().ok()?; o.status.success().then(|| String::from_utf8_lossy(&o.stdout).into_owned())
}
/// The value in one line of `reg query`.
fn reg(s: &str, kind: &str) -> Option<String> { s.lines().find_map(|l| l.split_once(kind).map(|x| x.1.trim().to_string())).filter(|v| !v.is_empty()) }

pub fn cpu_name() -> Option<String> {
    let n = if cfg!(windows) { reg(&ask("reg", &["query", r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0", "/v", "ProcessorNameString"])?, "REG_SZ") }
        else if cfg!(target_os = "macos") { ask("sysctl", &["-n", "machdep.cpu.brand_string"]) }
        else { std::fs::read_to_string("/proc/cpuinfo").ok()?.lines().find(|l| l.starts_with("model name")).and_then(|l| l.split_once(':')).map(|x| x.1.to_string()) }?;
    // "13th Gen Intel(R) Core(TM) i7-13700K CPU @ 3.40GHz" -> "Intel Core i7-13700K"
    let n = n.replace("(R)", "").replace("(TM)", "").replace("(tm)", ""); let n = n.split(" @").next().unwrap_or("").trim();
    let mut w: Vec<&str> = n.split_whitespace().filter(|w| !matches!(*w, "CPU" | "Processor")).collect();
    if w.len() > 2 && w[1] == "Gen" { w.drain(..2); }
    if let Some(i) = w.iter().position(|x| x.ends_with("-Core")) { w.truncate(i) }
    if let Some(i) = w.iter().position(|x| *x == "with" || *x == "w/") { w.truncate(i) }
    (!w.is_empty()).then(|| w.join(" "))
}

/// Memory of the computer, in GB as people count it.
pub fn ram_gb() -> Option<f64> {
    #[cfg(windows)] {
        #[repr(C)] #[derive(Default)] struct Mem { len: u32, load: u32, total: u64, rest: [u64; 6] }
        #[link(name = "kernel32")] extern "system" { fn GlobalMemoryStatusEx(m: *mut Mem) -> i32; }
        let mut m = Mem { len: std::mem::size_of::<Mem>() as u32, ..Default::default() };
        // SAFETY: the structure is the one the call documents, and says its own size
        return (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then(|| m.total as f64 / (1u64 << 30) as f64);
    }
    #[cfg(target_os = "macos")] { return ask("sysctl", &["-n", "hw.memsize"])?.trim().parse::<f64>().ok().map(|b| b / (1u64 << 30) as f64); }
    #[cfg(not(any(windows, target_os = "macos")))]
    std::fs::read_to_string("/proc/meminfo").ok()?.lines().find(|l| l.starts_with("MemTotal")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()).map(|kb| kb / (1u64 << 20) as f64)
}

/// Memory of the graphics card called `name`, in GB. A chip without its own shares the computer's.
pub fn vram_gb(name: &str, kind: &str) -> Option<f64> {
    let gib = (1u64 << 30) as f64;
    if cfg!(target_os = "macos") { return ram_gb().map(|r| r * 0.7) }
    if kind != "discrete" { return ram_gb().map(|r| r * 0.5) }
    if cfg!(windows) {
        let mut best = None;
        for i in 0..12 {
            let k = format!(r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{{4d36e968-e325-11ce-bfc1-08002be10318}}\{i:04}");
            let Some(d) = ask("reg", &["query", &k, "/v", "DriverDesc"]).and_then(|s| reg(&s, "REG_SZ")) else { continue };
            let Some(v) = ask("reg", &["query", &k, "/v", "HardwareInformation.qwMemorySize"]).and_then(|s| reg(&s, "REG_QWORD")).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) else { continue };
            let v = v as f64 / gib; if d == name { return Some(v) } if best.map_or(true, |b| v > b) { best = Some(v) }
        }
        return best;
    }
    if let Some(s) = ask("nvidia-smi", &["--query-gpu=memory.total", "--format=csv,noheader,nounits"]) { if let Some(v) = s.lines().filter_map(|l| l.trim().parse::<f64>().ok()).reduce(f64::max) { return Some(v / 1024.0) } }
    std::fs::read_dir("/sys/class/drm").ok()?.flatten().filter_map(|e| std::fs::read_to_string(e.path().join("device/mem_info_vram_total")).ok()?.trim().parse::<f64>().ok()).reduce(f64::max).map(|b| b / gib)
}

/// What training an adapter needs on a card, in GB: the frozen model in 4 bits, the adapter with its two moments, the
/// activations of a batch, and what the screen itself keeps.
fn on_card(b: f64) -> f64 { b * Q4 + 0.19 * b + 1.15 }
/// The same on the processor, where the weights are in full.
fn in_ram(b: f64) -> f64 { b * 4.0 * 1.15 + 1.5 }

/// Which of `SIZES` this computer can train: there must be room, and a book must not take more than a night.
pub fn fits(gpu: Option<(f64, f64)>, ram: f64, tok_s: f64) -> Vec<bool> {
    SIZES.iter().map(|&(_, b, one)| {
        if tok_s * SIZES[0].1 / b < BOOK / (10.0 * 3600.0) { return false }
        gpu.map_or(false, |(gb, max_buffer_mb)| gb + 0.3 >= on_card(b) && one * 1e9 * Q4 <= max_buffer_mb * (1 << 20) as f64) || ram * 0.8 >= in_ram(b)
    }).collect()
}

/// The shape of SmolLM2 135M, with weights nobody trained: only the work counts here.
fn small() -> Res<Cfg> {
    Cfg::from_json(&json!({"model_type": "llama", "vocab_size": 49152, "hidden_size": 576, "intermediate_size": 1536, "num_hidden_layers": 30, "num_attention_heads": 9, "num_key_value_heads": 3,
        "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": 100000.0, "tie_word_embeddings": true, "hidden_act": "silu"}).to_string())
}

/// Train for a few seconds and say what this computer is worth. `on` hears each stage, from 0 to 1.
pub fn measure(on: &mut dyn FnMut(&str, f64)) -> Res<Value> {
    on("Looking at the hardware", 0.02);
    let card = crate::Gpu::new().ok().filter(|g| g.info.device_type != wgpu::DeviceType::Cpu).map(|g| (g.info.name.clone(), if g.info.device_type == wgpu::DeviceType::DiscreteGpu { "discrete" } else { "integrated" }, g.device.limits().max_storage_buffer_binding_size as f64 / (1 << 20) as f64));
    let ram = ram_gb().unwrap_or(0.0); let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    on("Making a model of 135M weights", 0.08);
    let m = Model::scratch(small()?, 1); let mut lora = Lora::new(&m, 16, 32.0, &[true; TARGETS.len()], 0); let t = 256;
    let mut run = |gpu: bool| -> Res<f64> {
        let b = if gpu { 4 } else { 1 }; let mut r = Rng::new(1); let mask = vec![true; t];
        let ex: Vec<Vec<u32>> = (0..b).map(|_| (0..t).map(|_| (r.uniform() * 30000.0) as u32).collect()).collect();
        let mut g = if gpu { on("Moving it to the graphics card", 0.2); Some(GpuTrainer::new(&m, &lora, WFmt::F16)?) } else { None };
        let (mut gr, mut opt) = (Grads::new(&m, Some(&lora)), AdamW::new(0.0));
        let mut step = || -> Res<()> {
            for x in &ex { match g.as_mut() { Some(g) => { g.loss(x, &mask, 1.0 / b as f32, true)?; } None => { loss(&m, Some(&lora), x, &mask, Some(&mut gr), 1.0 / b as f32, false)?; } } }
            match g.as_mut() { Some(g) => { g.update(1e-5, 1.0, 0.0); } None => { opt.step(lora.tensors_mut(), gr.list(), 1e-5, 1.0); gr.zero() } } Ok(())
        };
        on("Training", 0.3); step()?; // the first one prepares everything
        let t0 = Instant::now(); let mut n = 0; let secs = || t0.elapsed().as_secs_f64();
        while n < 3 || (secs() < 6.0 && n < 400) { step()?; n += 1; on("Training", 0.3 + 0.7 * (secs() / 6.0).min(1.0)); if n >= 2 && secs() > 20.0 { break } }
        Ok((n * b * t) as f64 / secs())
    };
    let on_gpu = card.is_some().then(|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(true)))).and_then(|r| r.ok()).and_then(|r| r.ok());
    let tok_s = match on_gpu { Some(v) => v, None => run(false)? };
    let vram = card.as_ref().filter(|_| on_gpu.is_some()).and_then(|c| vram_gb(&c.0, c.1).map(|v| (v, c.2)));
    let ok = fits(vram, ram, tok_s); let most = ok.iter().rposition(|&x| x);
    Ok(json!({"cpu": cpu_name(), "threads": threads, "ram_gb": ram.round(), "gpu": card.as_ref().map(|c| &c.0), "gpu_kind": card.as_ref().map(|c| c.1), "gpu_gb": vram.map(|v| v.0.round()), "used": if on_gpu.is_some() { "gpu" } else { "cpu" }, "os": std::env::consts::OS,
        "tok_s": tok_s, "book_s": BOOK / tok_s, "sizes": SIZES.iter().zip(&ok).map(|(s, &f)| json!({"name": s.0, "b": s.1, "fits": f})).collect::<Vec<_>>(), "most": most.map(|i| SIZES[i].0)}))
}

/// Seconds as people say them.
pub fn time(s: f64) -> String { if s < 90.0 { format!("{} seconds", s.round().max(1.0)) } else if s < 5400.0 { format!("{} minutes", (s / 60.0).round()) } else { format!("{} hours", (s / 3600.0).round()) } }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn what_fits() {
        let most = |gpu, ram, v| fits(gpu, ram, v).iter().rposition(|&x| x).map(|i| SIZES[i].0);
        assert_eq!(most(Some((8.0, 2048.0)), 16.0, 3000.0), Some("8B")); // an RTX 5060
        assert_eq!(most(Some((4.0, 2048.0)), 8.0, 1500.0), Some("3B"));
        assert_eq!(most(Some((8.0, 128.0)), 8.0, 3000.0), Some("1.5B")); // small buffers only
        assert_eq!(most(None, 8.0, 250.0), Some("0.5B"));
        assert_eq!(most(None, 32.0, 20.0), Some("0.5B")); // room for more, but not the time
        assert_eq!(most(None, 1.0, 250.0), None);
        assert_eq!(time(40.4), "40 seconds"); assert_eq!(time(471.0), "8 minutes"); assert_eq!(time(9600.0), "3 hours");
    }
}
