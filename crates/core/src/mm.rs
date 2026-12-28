//! Matrix products for training, on the `gemm` crate. Every matrix is a slice that starts at its
//! (0, 0) element plus a row stride and a column stride, so transposes and column blocks cost nothing.
use gemm::Parallelism;

pub struct M<'a> { pub d: &'a [f32], pub rs: usize, pub cs: usize }
/// Row-major r x c starting at `d`, or its transpose with `t`.
pub fn mat(d: &[f32], cols: usize) -> M<'_> { M { d, rs: cols, cs: 1 } }
pub fn tr(d: &[f32], cols: usize) -> M<'_> { M { d, rs: 1, cs: cols } }

/// C (m x n, row stride `crs`) = A (m x k) B (k x n), plus the old C when `acc`.
pub fn gemm(m: usize, n: usize, k: usize, a: M, b: M, c: &mut [f32], crs: usize, acc: bool, par: bool) {
    if m == 0 || n == 0 { return }
    assert!((m - 1) * crs + n <= c.len(), "gemm: C out of bounds");
    if k == 0 { if !acc { for i in 0..m { c[i * crs..i * crs + n].fill(0.0) } } return }
    assert!((m - 1) * a.rs + (k - 1) * a.cs < a.d.len() && (k - 1) * b.rs + (n - 1) * b.cs < b.d.len(), "gemm: A or B out of bounds");
    let p = if par && m * n * k > 1 << 15 { Parallelism::Rayon(rayon::current_num_threads()) } else { Parallelism::None };
    // SAFETY: the asserts above keep every element the strides reach inside the slices.
    unsafe {
        gemm::gemm(m, n, k, c.as_mut_ptr(), 1, crs as isize, acc, a.d.as_ptr(), a.cs as isize, a.rs as isize, b.d.as_ptr(), b.cs as isize, b.rs as isize, 1.0, 1.0, false, false, false, p)
    }
}

/// y (t x out) = x (t x inp) W^T, W row-major out x inp.
pub fn xwt(x: &[f32], t: usize, w: &[f32], out: usize, inp: usize) -> Vec<f32> { let mut y = vec![0.0; t * out]; gemm(t, out, inp, mat(x, inp), tr(w, inp), &mut y, out, false, true); y }
/// dx (t x inp) (+)= dy (t x out) W.
pub fn dyw(dy: &[f32], t: usize, w: &[f32], out: usize, inp: usize, dx: &mut [f32], acc: bool) { gemm(t, inp, out, mat(dy, out), mat(w, inp), dx, inp, acc, true) }
/// dW (out x inp) += dy^T x.
pub fn dw(dy: &[f32], x: &[f32], t: usize, out: usize, inp: usize, g: &mut [f32]) { gemm(out, inp, t, tr(dy, out), mat(x, inp), g, inp, true, true) }

#[test]
fn matches_naive_products() {
    let (t, o, i) = (5, 7, 9);
    let r = |n: usize, s: u32| (0..n).map(|j| ((j as u32 * 2654435761u32 ^ s) % 1000) as f32 / 500.0 - 1.0).collect::<Vec<f32>>();
    let (x, w, dy) = (r(t * i, 1), r(o * i, 2), r(t * o, 3));
    let y = xwt(&x, t, &w, o, i);
    for a in 0..t { for b in 0..o { let e: f32 = (0..i).map(|j| x[a * i + j] * w[b * i + j]).sum(); assert!((y[a * o + b] - e).abs() < 1e-5) } }
    let mut dx = vec![1.0; t * i]; dyw(&dy, t, &w, o, i, &mut dx, true);
    for a in 0..t { for j in 0..i { let e: f32 = 1.0 + (0..o).map(|b| dy[a * o + b] * w[b * i + j]).sum::<f32>(); assert!((dx[a * i + j] - e).abs() < 1e-5) } }
    let mut g = vec![0.0; o * i]; dw(&dy, &x, t, o, i, &mut g);
    for b in 0..o { for j in 0..i { let e: f32 = (0..t).map(|a| dy[a * o + b] * x[a * i + j]).sum(); assert!((g[b * i + j] - e).abs() < 1e-5) } }
}
