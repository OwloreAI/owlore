//! GPU kernels against plain CPU references.
use owlore_gpu::{pack, unpack, AdamW, Gpu, WFmt};

/// One device for all tests: creating two at once from parallel test threads crashes the AMD Vulkan driver.
fn gpu() -> &'static Gpu { static G: std::sync::OnceLock<Gpu> = std::sync::OnceLock::new(); G.get_or_init(|| { let g = Gpu::new().unwrap(); eprintln!("adapter: {}", g.describe()); g }) }

fn data(n: usize, seed: u32) -> Vec<f32> { (0..n as u32).map(|i| ((i.wrapping_mul(2654435761) ^ seed) % 2001) as f32 / 1000.0 - 1.0).collect() }

#[test]
fn adamw_matches_cpu() {
    let gpu = gpu();
    let n = 70_000; let h = AdamW { lr: 0.01, b1: 0.9, b2: 0.99, eps: 1e-8, wd: 0.1 };
    let (mut w, mut m, mut v) = (data(n, 1), vec![0f32; n], vec![0f32; n]);
    let (wb, mb, vb) = (gpu.upload(&w), gpu.upload(&m), gpu.upload(&v));
    for t in 1..=5 {
        let g = data(n, t as u32 * 77); let gb = gpu.upload(&g); let g: Vec<f32> = g.iter().map(|x| x * 0.5).collect();
        gpu.adamw(&wb, &gb, &mb, &vb, n, h, t, 0.5);
        // reference: PyTorch AdamW (decay, then the bias-corrected Adam step)
        let (bc1, bc2) = (1.0 - h.b1.powi(t), 1.0 - h.b2.powi(t));
        for i in 0..n {
            m[i] = h.b1 * m[i] + (1.0 - h.b1) * g[i]; v[i] = h.b2 * v[i] + (1.0 - h.b2) * g[i] * g[i];
            w[i] = w[i] * (1.0 - h.lr * h.wd) - h.lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + h.eps);
        }
    }
    for (name, b, r) in [("w", &wb, &w), ("m", &mb, &m), ("v", &vb, &v)] {
        let got = gpu.read(b, n);
        let err = got.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-5, "{name}: max error {err}");
    }
}

#[test]
fn matvec_dequantizes_like_unpack() {
    let gpu = gpu();
    let (rows, cols) = (300, 640); let w = data(rows * cols, 5); let x = data(cols, 9);
    let (xb, yb) = (gpu.upload(&x), gpu.zeros(rows));
    for f in [WFmt::F32, WFmt::F16, WFmt::Q8, WFmt::Q4] {
        let words = pack(f, &w); let wq = unpack(f, &words);
        gpu.run(&[&gpu.op(&format!("mv_{}", f.name()), [rows as u32, cols as u32, 0, 0, 0, 0, 0, 0], &[(2, &gpu.upload(&words)), (3, &xb), (4, &yb)], (rows.div_ceil(8) as u32, 1))]);
        let y = gpu.read(&yb, rows);
        for r in 0..rows {
            let want: f32 = wq[r * cols..(r + 1) * cols].iter().zip(&x).map(|(a, b)| a * b).sum();
            assert!((y[r] - want).abs() < 1e-3, "{f:?} row {r}: {} vs {want}", y[r]);
        }
    }
}
