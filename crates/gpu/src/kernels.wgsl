// Compute kernels. Each "// ---- name" section becomes its own module: "common" is put in front of every
// kernel, and a matvec/embed kernel is one fmt_* section (how to read a weight) followed by its body.
// Binding 0 is the kernel's own parameters, 1 the per-step state, 2.. storage buffers.

// ---- common
struct State { pos: u32, tok: u32, _a: u32, _b: u32 }
fn flat(wg: vec3<u32>, nw: vec3<u32>, li: u32) -> u32 { return (wg.y * nw.x + wg.x) * 256u + li; }

// ---- fmt_f32
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
fn block_dot(r: u32, b: u32) -> f32 {
    let base = r * p.cols + b * 32u; var s = 0.0;
    for (var i = 0u; i < 32u; i++) { s += bitcast<f32>(w[base + i]) * x[b * 32u + i]; }
    return s;
}
fn val(r: u32, c: u32) -> f32 { return bitcast<f32>(w[r * p.cols + c]); }

// ---- fmt_f16
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
fn block_dot(r: u32, b: u32) -> f32 {
    let base = r * p.cols / 2u + b * 16u; var s = 0.0;
    for (var i = 0u; i < 16u; i++) { let v = unpack2x16float(w[base + i]); s += v.x * x[b * 32u + 2u * i] + v.y * x[b * 32u + 2u * i + 1u]; }
    return s;
}
fn val(r: u32, c: u32) -> f32 { let v = unpack2x16float(w[(r * p.cols + c) / 2u]); return select(v.x, v.y, c % 2u == 1u); }

// ---- fmt_q8
// a block: one word with the f16 scale in its low half, then 8 words of four signed bytes
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
fn block_dot(r: u32, b: u32) -> f32 {
    let base = (r * p.cols / 32u + b) * 9u; var s = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let q = bitcast<i32>(w[base + 1u + i]);
        for (var j = 0u; j < 4u; j++) { s += f32(extractBits(q, 8u * j, 8u)) * x[b * 32u + 4u * i + j]; }
    }
    return s * unpack2x16float(w[base]).x;
}
fn val(r: u32, c: u32) -> f32 {
    let e = r * p.cols + c; let base = (e / 32u) * 9u; let i = e % 32u;
    return f32(extractBits(bitcast<i32>(w[base + 1u + i / 4u]), 8u * (i % 4u), 8u)) * unpack2x16float(w[base]).x;
}

// ---- fmt_q4
// a block: one word with the f16 scale, then 4 words of eight 4-bit values stored as q + 8
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
fn block_dot(r: u32, b: u32) -> f32 {
    let base = (r * p.cols / 32u + b) * 5u; var s = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let q = w[base + 1u + i];
        for (var j = 0u; j < 8u; j++) { s += (f32(extractBits(q, 4u * j, 4u)) - 8.0) * x[b * 32u + 8u * i + j]; }
    }
    return s * unpack2x16float(w[base]).x;
}
fn val(r: u32, c: u32) -> f32 {
    let e = r * p.cols + c; let base = (e / 32u) * 5u; let i = e % 32u;
    return (f32(extractBits(w[base + 1u + i / 8u], 4u * (i % 8u), 4u)) - 8.0) * unpack2x16float(w[base]).x;
}

// ---- mv
// y[row0 + r] = W[r] . x, eight rows per workgroup, 32 threads per row each taking every 32nd block
struct P { rows: u32, cols: u32, row0: u32, _a: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r = wg.x * 8u + li / 32u; let lane = li % 32u; var s = 0.0;
    if (r < p.rows) { for (var b = lane; b < p.cols / 32u; b += 32u) { s += block_dot(r, b); } }
    part[li] = s; workgroupBarrier();
    for (var k = 16u; k > 0u; k >>= 1u) { if (lane < k) { part[li] += part[li + k]; } workgroupBarrier(); }
    if (lane == 0u && r < p.rows) { y[p.row0 + r] = part[li]; }
}

// ---- embed
// y = row (tok - row0) of this part of the embedding matrix, times scale
struct P { rows: u32, cols: u32, row0: u32, scale: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> st: State;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < p.cols) { y[id.x] = val(st.tok - p.row0, id.x) * p.scale; }
}

// ---- rms
// y = x / rms(x) * w for each of the dispatched groups of n values (one group: whole vector; heads: QK norm)
struct P { n: u32, eps: f32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> wt: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let o = wg.x * p.n; var s = 0.0;
    for (var i = li; i < p.n; i += 256u) { s += x[o + i] * x[o + i]; }
    part[li] = s; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (li < k) { part[li] += part[li + k]; } workgroupBarrier(); }
    let r = 1.0 / sqrt(part[0] / f32(p.n) + p.eps);
    for (var i = li; i < p.n; i += 256u) { y[o + i] = x[o + i] * r * wt[i]; }
}

// ---- add
// a += b (residual adds and biases)
struct P { n: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> a: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = flat(wg, nw, li); if (i < p.n) { a[i] += b[i]; }
}

// ---- rope
// rotate_half rope at position st.pos; cs holds (cos, sin) per position and frequency, made on the CPU
struct P { heads: u32, hd: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> st: State;
@group(0) @binding(2) var<storage, read> cs: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let half = p.hd / 2u; if (id.x >= p.heads * half) { return; }
    let h = id.x / half; let i = id.x % half; let t = cs[st.pos * half + i];
    let ia = h * p.hd + i; let ib = ia + half; let a = x[ia]; let b = x[ib];
    x[ia] = a * t.x - b * t.y; x[ib] = b * t.x + a * t.y;
}

// ---- attn
// one workgroup per query head: scores over the cached keys, softmax, weighted sum of values
struct P { heads: u32, kvh: u32, hd: u32, scale: f32, window: u32, ctx: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> st: State;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kc: array<f32>;
@group(0) @binding(5) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<storage, read_write> sc: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x; let g = h / (p.heads / p.kvh); let kw = p.kvh * p.hd; let pos = st.pos; let o = h * p.ctx;
    var start = 0u; if (p.window > 0u && pos + 1u > p.window) { start = pos + 1u - p.window; }
    var mx = -3.4e38;
    for (var j = start + li; j <= pos; j += 256u) {
        var s = 0.0; for (var d = 0u; d < p.hd; d++) { s += q[h * p.hd + d] * kc[j * kw + g * p.hd + d]; }
        s *= p.scale; sc[o + j] = s; mx = max(mx, s);
    }
    red[li] = mx; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (li < k) { red[li] = max(red[li], red[li + k]); } workgroupBarrier(); }
    mx = red[0]; workgroupBarrier();
    var z = 0.0;
    for (var j = start + li; j <= pos; j += 256u) { let e = exp(sc[o + j] - mx); sc[o + j] = e; z += e; }
    red[li] = z; storageBarrier(); workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (li < k) { red[li] += red[li + k]; } workgroupBarrier(); }
    z = red[0];
    for (var d = li; d < p.hd; d += 256u) {
        var acc = 0.0; for (var j = start; j <= pos; j++) { acc += sc[o + j] / z * vc[j * kw + g * p.hd + d]; }
        out[h * p.hd + d] = acc;
    }
}

// ---- gate
// g = act(g) * u, act = GELU-tanh (Gemma) or SiLU
struct P { n: u32, gelu: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> u: array<f32>;
@group(0) @binding(4) var<storage, read_write> g: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = flat(wg, nw, li); if (i >= p.n) { return; }
    let x = g[i]; var a: f32;
    // clamp so backends that build tanh from exp do not overflow to NaN
    if (p.gelu == 1u) { a = 0.5 * x * (1.0 + tanh(clamp(0.7978846 * (x + 0.044715 * x * x * x), -15.0, 15.0))); }
    else { a = x / (1.0 + exp(-x)); }
    g[i] = a * u[i];
}

// ---- adamw
// decoupled weight decay, then Adam with bias corrections bc1 = 1 - b1^t, bc2 = 1 - b2^t, on gradients times gs
struct P { n: u32, lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, bc1: f32, bc2: f32, gs: f32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> gr: array<f32>;
@group(0) @binding(4) var<storage, read_write> w: array<f32>;
@group(0) @binding(5) var<storage, read_write> m: array<f32>;
@group(0) @binding(6) var<storage, read_write> v: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = flat(wg, nw, li); if (i >= p.n) { return; }
    let g = gr[i] * p.gs;
    m[i] = p.b1 * m[i] + (1.0 - p.b1) * g;
    v[i] = p.b2 * v[i] + (1.0 - p.b2) * g * g;
    w[i] = w[i] * (1.0 - p.lr * p.wd) - p.lr * (m[i] / p.bc1) / (sqrt(v[i] / p.bc2) + p.eps);
}

// ---- mm
// C = [C +] alpha A B for training: A f32 (binding 3), B a weight in any format or f32 (binding 2), C binding 4.
// Element (i, k) of A is at aoff + i ars + k acs, (k, j) of B at boff + k brs + j bcs; batch z = wg.y / tiles
// moves A by z asb, B by (z / rep) bsb (grouped-query heads) and C by z csb. 64x64 tiles, 4x4 per thread.
struct P { m: u32, n: u32, k: u32, acc: u32, ars: u32, acs: u32, brs: u32, bcs: u32, ldc: u32, aoff: u32, boff: u32, coff: u32,
           asb: u32, bsb: u32, csb: u32, rep: u32, alpha: f32, tiles: u32, cols: u32, _a: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 1024>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let z = wg.y / p.tiles; let row0 = (wg.y % p.tiles) * 64u; let col0 = wg.x * 64u; let tid = lid.y * 16u + lid.x;
    let ao = p.aoff + z * p.asb; let bo = p.boff + (z / p.rep) * p.bsb; let co = p.coff + z * p.csb;
    // four rows of four outputs in registers (an indexed array spilled to scratch memory on AMD)
    var c0 = vec4<f32>(); var c1 = vec4<f32>(); var c2 = vec4<f32>(); var c3 = vec4<f32>();
    for (var k0 = 0u; k0 < p.k; k0 += 16u) {
        for (var i = 0u; i < 4u; i++) {
            // neighbouring threads take neighbouring elements of whichever direction is contiguous in memory
            let e = tid + i * 256u;
            var r = e / 16u; var kk = e % 16u; if (p.acs != 1u) { r = e % 64u; kk = e / 64u; }
            var va = 0.0;
            if (row0 + r < p.m && k0 + kk < p.k) { va = x[ao + (row0 + r) * p.ars + (k0 + kk) * p.acs]; }
            As[kk * 64u + r] = va;
            var r2 = e / 64u; var c2 = e % 64u; if (p.bcs != 1u) { r2 = e % 16u; c2 = e / 16u; }
            var vb = 0.0;
            if (k0 + r2 < p.k && col0 + c2 < p.n) { vb = val(0u, bo + (k0 + r2) * p.brs + (col0 + c2) * p.bcs); }
            Bs[r2 * 64u + c2] = vb;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk++) {
            let a = kk * 64u + lid.y * 4u; let b = kk * 64u + lid.x * 4u;
            let bv = vec4<f32>(Bs[b], Bs[b + 1u], Bs[b + 2u], Bs[b + 3u]);
            c0 += As[a] * bv; c1 += As[a + 1u] * bv; c2 += As[a + 2u] * bv; c3 += As[a + 3u] * bv;
        }
        workgroupBarrier();
    }
    put(row0 + lid.y * 4u, col0 + lid.x * 4u, co, c0); put(row0 + lid.y * 4u + 1u, col0 + lid.x * 4u, co, c1);
    put(row0 + lid.y * 4u + 2u, col0 + lid.x * 4u, co, c2); put(row0 + lid.y * 4u + 3u, col0 + lid.x * 4u, co, c3);
}
fn put(r: u32, c: u32, co: u32, v: vec4<f32>) {
    if (r >= p.m) { return; }
    for (var j = 0u; j < 4u; j++) {
        if (c + j < p.n) { let o = co + r * p.ldc + c + j; let x = p.alpha * v[j]; if (p.acc == 1u) { y[o] = y[o] + x; } else { y[o] = x; } }
    }
}

// ---- gather
// y[i] = scale * row ids[i / cols] of the embedding, for the ids in this part (rows row0 .. row0 + rows)
struct P { n: u32, cols: u32, row0: u32, rows: u32, scale: f32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(5) var<storage, read> ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = flat(wg, nw, li); if (i >= p.n * p.cols) { return; }
    let id = ids[i / p.cols]; if (id >= p.row0 && id < p.row0 + p.rows) { y[i] = val(id - p.row0, i % p.cols) * p.scale; }
}

// ---- rmsr
// per row of n values: y = x r w with r = 1 / rms(x), r kept for the backward pass
struct P { rows: u32, n: u32, eps: f32, _a: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> wt: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read_write> r: array<f32>;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row = wg.y * nw.x + wg.x; if (row >= p.rows) { return; }
    let o = row * p.n; var s = 0.0;
    for (var i = li; i < p.n; i += 256u) { s += x[o + i] * x[o + i]; }
    part[li] = s; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (li < k) { part[li] += part[li + k]; } workgroupBarrier(); }
    let rr = 1.0 / sqrt(part[0] / f32(p.n) + p.eps);
    if (li == 0u) { r[row] = rr; }
    for (var i = li; i < p.n; i += 256u) { y[o + i] = x[o + i] * rr * wt[i]; }
}

// ---- rmsb
// dx += d(x r w)/dx . dy per row (norm weights are frozen)
struct P { rows: u32, n: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> wt: array<f32>;
@group(0) @binding(5) var<storage, read> r: array<f32>;
@group(0) @binding(6) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read_write> dx: array<f32>;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row = wg.y * nw.x + wg.x; if (row >= p.rows) { return; }
    let o = row * p.n; let rr = r[row]; var s = 0.0;
    for (var i = li; i < p.n; i += 256u) { s += dy[o + i] * wt[i] * x[o + i] * rr; }
    part[li] = s; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (li < k) { part[li] += part[li + k]; } workgroupBarrier(); }
    let m = part[0] / f32(p.n);
    for (var i = li; i < p.n; i += 256u) { dx[o + i] += rr * (dy[o + i] * wt[i] - x[o + i] * rr * m); }
}

// ---- ropet
// rotate_half rope on rows of `heads` heads, row i at position i; back = 1 rotates the other way (the transpose)
struct P { rows: u32, heads: u32, hd: u32, back: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> cs: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let half = p.hd / 2u; let i = flat(wg, nw, li); if (i >= p.rows * p.heads * half) { return; }
    let pos = i / (p.heads * half); let k = i % half; let t = cs[pos * half + k]; var s = t.y; if (p.back == 1u) { s = -s; }
    let ia = pos * p.heads * p.hd + ((i / half) % p.heads) * p.hd + k; let ib = ia + half; let a = x[ia]; let b = x[ib];
    x[ia] = a * t.x - b * s; x[ib] = b * t.x + a * s;
}

// ---- bias
// y[i] += b[i % n] (a bias on every row)
struct P { total: u32, n: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = flat(wg, nw, li); if (i < p.total) { y[i] += b[i % p.n]; }
}

// ---- softmax
// causal softmax in place on rows of t scores: row h t + i sees j <= i, only the last `win` of them if win > 0
struct P { rows: u32, t: u32, win: u32, _a: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(4) var<storage, read_write> s: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row = wg.y * nw.x + wg.x; if (row >= p.rows) { return; }
    let o = row * p.t; let i = row % p.t; var lo = 0u; if (p.win > 0u && i + 1u > p.win) { lo = i + 1u - p.win; }
    var mx = -3.4e38;
    for (var j = lo + li; j <= i; j += 256u) { mx = max(mx, s[o + j]); }
    red[li] = mx; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (li < k) { red[li] = max(red[li], red[li + k]); } workgroupBarrier(); }
    mx = red[0]; workgroupBarrier();
    var z = 0.0;
    for (var j = lo + li; j <= i; j += 256u) { let e = exp(s[o + j] - mx); s[o + j] = e; z += e; }
    red[li] = z; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (li < k) { red[li] += red[li + k]; } workgroupBarrier(); }
    z = red[0];
    for (var j = li; j < p.t; j += 256u) { if (j >= lo && j <= i) { s[o + j] /= z; } else { s[o + j] = 0.0; } }
}

// ---- smb
// softmax backward per row, in place: dp = pm (dp - sum_j pm dp) scale
struct P { rows: u32, t: u32, scale: f32, _a: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> pm: array<f32>;
@group(0) @binding(4) var<storage, read_write> dp: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row = wg.y * nw.x + wg.x; if (row >= p.rows) { return; }
    let o = row * p.t; var s = 0.0;
    for (var j = li; j < p.t; j += 256u) { s += dp[o + j] * pm[o + j]; }
    red[li] = s; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (li < k) { red[li] += red[li + k]; } workgroupBarrier(); }
    s = red[0];
    for (var j = li; j < p.t; j += 256u) { dp[o + j] = pm[o + j] * (dp[o + j] - s) * p.scale; }
}

// ---- glu
// a = act(g) u, act = GELU-tanh (Gemma) or SiLU
struct P { n: u32, gelu: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read> u: array<f32>;
@group(0) @binding(4) var<storage, read_write> a: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = flat(wg, nw, li); if (i >= p.n) { return; }
    let x = g[i]; var v: f32;
    if (p.gelu == 1u) { v = 0.5 * x * (1.0 + tanh(clamp(0.7978846 * (x + 0.044715 * x * x * x), -15.0, 15.0))); } else { v = x / (1.0 + exp(-x)); }
    a[i] = v * u[i];
}

// ---- glub
// dg = da u act'(g), du = da act(g)
struct P { n: u32, gelu: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read> u: array<f32>;
@group(0) @binding(5) var<storage, read> da: array<f32>;
@group(0) @binding(4) var<storage, read_write> dg: array<f32>;
@group(0) @binding(6) var<storage, read_write> du: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = flat(wg, nw, li); if (i >= p.n) { return; }
    let x = g[i]; var a: f32; var ag: f32;
    if (p.gelu == 1u) {
        let k = 0.7978846; let th = tanh(clamp(k * (x + 0.044715 * x * x * x), -15.0, 15.0));
        a = 0.5 * x * (1.0 + th); ag = 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * k * (1.0 + 3.0 * 0.044715 * x * x);
    } else { let s = 1.0 / (1.0 + exp(-x)); a = x * s; ag = s * (1.0 + x * (1.0 - s)); }
    du[i] = da[i] * a; dg[i] = da[i] * u[i] * ag;
}

// ---- ce
// cross-entropy of each logits row against tg[r0 + row] (-1: not learned); with grad the row becomes dloss/dlogits times inv
struct P { rows: u32, v: u32, r0: u32, grad: u32, inv: f32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> tg: array<i32>;
@group(0) @binding(4) var<storage, read_write> lg: array<f32>;
@group(0) @binding(5) var<storage, read_write> loss: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row = wg.y * nw.x + wg.x; if (row >= p.rows) { return; }
    let o = row * p.v; let t = tg[p.r0 + row];
    var mx = -3.4e38;
    for (var j = li; j < p.v; j += 256u) { mx = max(mx, lg[o + j]); }
    red[li] = mx; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (li < k) { red[li] = max(red[li], red[li + k]); } workgroupBarrier(); }
    mx = red[0]; workgroupBarrier();
    var z = 0.0;
    for (var j = li; j < p.v; j += 256u) { z += exp(lg[o + j] - mx); }
    red[li] = z; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (li < k) { red[li] += red[li + k]; } workgroupBarrier(); }
    z = red[0]; let tt = u32(max(t, 0)); let lt = lg[o + tt]; workgroupBarrier();
    if (li == 0u) { loss[p.r0 + row] = select(0.0, log(z) + mx - lt, t >= 0); }
    if (p.grad == 1u) {
        for (var j = li; j < p.v; j += 256u) { var d = exp(lg[o + j] - mx) / z * p.inv; if (j == tt) { d -= p.inv; } lg[o + j] = select(0.0, d, t >= 0); }
    }
}

// ---- sumsq
// o[slot] = sum of x^2, one workgroup
struct P { n: u32, slot: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
    var s = 0.0;
    for (var j = li; j < p.n; j += 256u) { s += x[j] * x[j]; }
    red[li] = s; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (li < k) { red[li] += red[li + k]; } workgroupBarrier(); }
    if (li == 0u) { o[p.slot] = red[0]; }
}

// ---- sumz
// y[off + i] += sum over z of x[z n + i] (adds up split-k partial products)
struct P { n: u32, z: u32, off: u32, _a: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = flat(wg, nw, li); if (i >= p.n) { return; }
    var s = 0.0; for (var j = 0u; j < p.z; j++) { s += x[j * p.n + i]; }
    y[p.off + i] += s;
}
