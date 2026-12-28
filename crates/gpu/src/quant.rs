//! Weight storage formats, packed into u32 words the kernels read.
//! Q8/Q4 follow GGUF's Q8_0/Q4_0: blocks of 32 values sharing an f16 scale.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WFmt { F32, F16, Q8, Q4 }

impl WFmt {
    pub fn name(self) -> &'static str { match self { WFmt::F32 => "f32", WFmt::F16 => "f16", WFmt::Q8 => "q8", WFmt::Q4 => "q4" } }
    pub fn parse(s: &str) -> Option<WFmt> { [WFmt::F32, WFmt::F16, WFmt::Q8, WFmt::Q4].into_iter().find(|f| f.name() == s.to_lowercase()) }
    /// u32 words used by `n` values (n a multiple of 32).
    pub fn words(self, n: usize) -> usize { match self { WFmt::F32 => n, WFmt::F16 => n / 2, WFmt::Q8 => n / 32 * 9, WFmt::Q4 => n / 32 * 5 } }
}

/// f32 to IEEE half bits, rounding to nearest even.
pub fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits(); let s = ((b >> 16) & 0x8000) as u16; let e = ((b >> 23) & 0xff) as i32; let m = b & 0x7f_ffff;
    if e == 255 { return s | 0x7c00 | if m != 0 { 0x200 } else { 0 } }
    let e2 = e - 112;
    if e2 >= 31 { return s | 0x7c00 }
    let (h, rem, half) = if e2 <= 0 {
        if e2 < -10 { return s }
        let (m, sh) = (m | 0x80_0000, (14 - e2) as u32); (m >> sh, m & ((1 << sh) - 1), 1 << (sh - 1))
    } else { (((e2 as u32) << 10) | (m >> 13), m & 0x1fff, 0x1000) };
    // a carry out of the mantissa correctly bumps the exponent (up to infinity)
    s | (h + (rem > half || (rem == half && h & 1 == 1)) as u32) as u16
}

pub fn f16_val(h: u16) -> f32 {
    let (s, e, m) = (if h >> 15 == 1 { -1.0 } else { 1.0 }, ((h >> 10) & 31) as i32, (h & 1023) as f32);
    match e { 0 => s * m * 2f32.powi(-24), 31 => if m == 0.0 { s * f32::INFINITY } else { f32::NAN }, _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
}

/// Pack `x` (a multiple of 32 values, so whole rows pack the same as the whole matrix).
pub fn pack(f: WFmt, x: &[f32]) -> Vec<u32> {
    assert!(x.len() % 32 == 0, "pack: {} values is not a multiple of 32", x.len());
    let mut w = Vec::with_capacity(f.words(x.len()));
    match f {
        WFmt::F32 => w.extend(x.iter().map(|v| v.to_bits())),
        WFmt::F16 => w.extend(x.chunks_exact(2).map(|c| f16_bits(c[0]) as u32 | (f16_bits(c[1]) as u32) << 16)),
        WFmt::Q8 => for b in x.chunks_exact(32) {
            let d = b.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0; let id = if d == 0.0 { 0.0 } else { 1.0 / d };
            w.push(f16_bits(d) as u32);
            w.extend(b.chunks_exact(4).map(|c| c.iter().enumerate().fold(0u32, |a, (j, v)| a | (((v * id).round() as i8 as u8 as u32) << (8 * j)))));
        },
        WFmt::Q4 => for b in x.chunks_exact(32) {
            let max = b.iter().fold(0f32, |a, &v| if v.abs() > a.abs() { v } else { a });
            let d = max / -8.0; let id = if d == 0.0 { 0.0 } else { 1.0 / d };
            w.push(f16_bits(d) as u32);
            w.extend(b.chunks_exact(8).map(|c| c.iter().enumerate().fold(0u32, |a, (j, v)| a | (((v * id + 8.5).trunc().clamp(0.0, 15.0) as u32) << (4 * j)))));
        },
    }
    w
}

/// The values the kernels see for packed words (the CPU twin of the fmt_* sections in kernels.wgsl).
pub fn unpack(f: WFmt, w: &[u32]) -> Vec<f32> {
    match f {
        WFmt::F32 => w.iter().map(|&b| f32::from_bits(b)).collect(),
        WFmt::F16 => w.iter().flat_map(|&b| [f16_val(b as u16), f16_val((b >> 16) as u16)]).collect(),
        WFmt::Q8 => w.chunks_exact(9).flat_map(|b| { let d = f16_val(b[0] as u16); b[1..].iter().flat_map(move |&q| (0..4).map(move |j| ((q >> (8 * j)) as u8 as i8) as f32 * d)) }).collect(),
        WFmt::Q4 => w.chunks_exact(5).flat_map(|b| { let d = f16_val(b[0] as u16); b[1..].iter().flat_map(move |&q| (0..8).map(move |j| (((q >> (4 * j)) & 15) as f32 - 8.0) * d)) }).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn data(n: usize) -> Vec<f32> { (0..n).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * (1.0 + (i / 32) as f32)).collect() }

    #[test]
    fn f16_round_trip() {
        for x in [0.0, 1.0, -2.0, 65504.0, 6.1e-5, 2f32.powi(-24), 0.333, -1234.5] { let y = f16_val(f16_bits(x)); assert!((x - y).abs() <= x.abs() / 1024.0 + 1e-7, "{x} -> {y}") }
        assert_eq!(f16_bits(1.0), 0x3c00); assert_eq!(f16_bits(-2.0), 0xc000); assert_eq!(f16_bits(1e6), 0x7c00);
    }

    #[test]
    fn q8_q4_round_trip() {
        let x = data(32 * 40);
        for (f, steps) in [(WFmt::Q8, 0.5f32), (WFmt::Q4, 1.0)] {
            let w = pack(f, &x); assert_eq!(w.len(), f.words(x.len()));
            let y = unpack(f, &w);
            for (b, (xs, ys)) in x.chunks(32).zip(y.chunks(32)).enumerate() {
                let amax = xs.iter().fold(0f32, |a, v| a.max(v.abs())); let d = amax / if f == WFmt::Q8 { 127.0 } else { 8.0 };
                // plus up to 127 * (f16 rounding of the scale) for Q8
                for (a, b2) in xs.iter().zip(ys) { assert!((a - b2).abs() <= d * (steps + 0.07) + 1e-6, "{f:?} block {b}: {a} vs {b2}, step {d}") }
            }
            // packing what unpack returns gives the same words back
            assert_eq!(pack(f, &y), w, "{f:?} is not stable");
        }
        // values on the grid come back exactly
        let g: Vec<f32> = (0..32).map(|i| (i % 16) as f32 * 0.25 - 2.0).collect();
        assert_eq!(unpack(WFmt::Q4, &pack(WFmt::Q4, &g)), g);
        let g: Vec<f32> = (0..32).map(|i| (i as f32 * 8.0 - 127.0) / 64.0).collect();
        assert_eq!(unpack(WFmt::Q8, &pack(WFmt::Q8, &g)), g);
    }
}
