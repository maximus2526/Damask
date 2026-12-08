//! Integration tests for IQ4 (`mk12_dot_iq4_xs_q8_K_x4`, `mk12_dot_iq4_nl_q8_0_x4`)
//! and Q8_0 (`mk12_dot_q8_0_q8_0_x4`) 4-row kernels exported by `mk12_core`.

use std::ffi::c_void;
use std::mem::size_of;

const QK8_0: usize = 32;
const QK4_NL: usize = 32;
const QK_K: usize = 256;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct BlockQ8_0 {
    d: u16,
    qs: [i8; QK8_0],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct BlockQ8K {
    d: f32,
    qs: [i8; QK_K],
    bsums: [i16; QK_K / 16],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct BlockIQ4NL {
    d: u16,
    qs: [u8; QK4_NL / 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct BlockIQ4XS {
    d: u16,
    scales_h: u16,
    scales_l: [u8; QK_K / 64],
    qs: [u8; QK_K / 2],
}

const _: () = {
    assert!(size_of::<BlockQ8_0>() == 34);
    assert!(size_of::<BlockQ8K>() == 292);
    assert!(size_of::<BlockIQ4NL>() == 18);
    assert!(size_of::<BlockIQ4XS>() == 136);
};

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact IEEE 754 binary16 -> binary32 conversion (matches hardware `vcvtph2ps`).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            // Quiet NaN payload
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Exact f32 -> IEEE 754 binary16 helper for constructing known test scales.
fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;

    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = -14 - unbiased;
        let sub = ((0x0080_0000 | mant) >> (13 + shift)) as u16;
        return sign | sub;
    }
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    let hexp = ((unbiased + 15) as u16) << 10;
    let hmant = (mant >> 13) as u16;
    sign | hexp | hmant
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 32) as u8
    }
    /// Generates values in [-127, 127] (standard symmetric Q8 quantization range).
    fn q8_i8(&mut self) -> i8 {
        let v = (self.next() % 255) as i32 - 127;
        v as i8
    }
    /// Non-subnormal FP16 scale in [-2.0, -0.03125] U [+0.03125, +2.0].
    fn f16_scale(&mut self) -> u16 {
        let sign = ((self.next() & 1) as u16) << 15;
        let exp = (10u16 + (self.next() % 6) as u16) << 10;
        let man = (self.next() & 0x3FF) as u16;
        sign | exp | man
    }
}

fn ref_dot_iq4_xs_f64(x: &[BlockIQ4XS], y: &[BlockQ8K]) -> (f64, f64) {
    assert_eq!(x.len(), y.len());
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    for (bx, by) in x.iter().zip(y.iter()) {
        let d = (by.d as f64) * (f16_to_f32(bx.d) as f64);
        let mut isumi = 0i64;
        for ib in 0..(QK_K / 32) {
            let ls = (((bx.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i64
                | ((((bx.scales_h >> (2 * ib)) & 3) << 4) as i64))
                - 32;
            let qs = &bx.qs[ib * 16..];
            let q8 = &by.qs[ib * 32..];
            let mut s = 0i64;
            for j in 0..16 {
                s += (KVALUES_IQ4NL[(qs[j] & 0xF) as usize] as i64) * (q8[j] as i64);
                s += (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as i64) * (q8[j + 16] as i64);
            }
            isumi += ls * s;
        }
        let term = d * (isumi as f64);
        sum += term;
        abs_sum += term.abs();
    }
    (sum, abs_sum)
}

fn ref_dot_iq4_nl_f64(x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> (f64, f64) {
    assert_eq!(x.len(), y.len());
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    for (bx, by) in x.iter().zip(y.iter()) {
        let d = (f16_to_f32(bx.d) as f64) * (f16_to_f32(by.d) as f64);
        let mut s = 0i64;
        for j in 0..16 {
            s += (KVALUES_IQ4NL[(bx.qs[j] & 0xF) as usize] as i64) * (by.qs[j] as i64);
            s += (KVALUES_IQ4NL[(bx.qs[j] >> 4) as usize] as i64) * (by.qs[j + 16] as i64);
        }
        let term = d * (s as f64);
        sum += term;
        abs_sum += term.abs();
    }
    (sum, abs_sum)
}

fn ref_dot_q8_0_f64(x: &[BlockQ8_0], y: &[BlockQ8_0]) -> (f64, f64) {
    assert_eq!(x.len(), y.len());
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    for (bx, by) in x.iter().zip(y.iter()) {
        let d = (f16_to_f32(bx.d) as f64) * (f16_to_f32(by.d) as f64);
        let mut s = 0i64;
        for j in 0..QK8_0 {
            s += (bx.qs[j] as i64) * (by.qs[j] as i64);
        }
        let term = d * (s as f64);
        sum += term;
        abs_sum += term.abs();
    }
    (sum, abs_sum)
}

fn assert_close_f64(got: f32, want_pair: (f64, f64), label: &str) {
    let (want_f64, abs_sum_f64) = want_pair;
    let want = want_f64 as f32;
    assert!(
        got.is_finite() && want.is_finite(),
        "{}: non-finite value got={} want={}",
        label,
        got,
        want
    );
    let tol = 1e-4f32.max((abs_sum_f64 as f32) * 1e-5);
    let diff = (got - want).abs();
    assert!(
        diff <= tol,
        "{}: got {} vs want {} (diff {}, tol {}, abs_sum {})",
        label,
        got,
        want,
        diff,
        tol,
        abs_sum_f64
    );
}

fn make_q8_0_blocks(rng: &mut Rng, nb: usize) -> Vec<BlockQ8_0> {
    (0..nb)
        .map(|_| {
            let mut qs = [0i8; QK8_0];
            for q in &mut qs {
                *q = rng.q8_i8();
            }
            BlockQ8_0 {
                d: rng.f16_scale(),
                qs,
            }
        })
        .collect()
}

fn make_q8k_blocks(rng: &mut Rng, nb: usize) -> Vec<BlockQ8K> {
    (0..nb)
        .map(|_| {
            let mut qs = [0i8; QK_K];
            let mut bsums = [0i16; QK_K / 16];
            for j in 0..QK_K {
                let q = rng.q8_i8();
                qs[j] = q;
                bsums[j / 16] += q as i16;
            }
            let d = ((rng.next() % 2000) as f32 - 1000.0) * 0.001;
            BlockQ8K { d, qs, bsums }
        })
        .collect()
}

fn make_iq4_nl_blocks(rng: &mut Rng, nb: usize) -> Vec<BlockIQ4NL> {
    (0..nb)
        .map(|_| {
            let mut qs = [0u8; QK4_NL / 2];
            for b in &mut qs {
                *b = rng.byte();
            }
            BlockIQ4NL {
                d: rng.f16_scale(),
                qs,
            }
        })
        .collect()
}

fn make_iq4_xs_blocks(rng: &mut Rng, nb: usize) -> Vec<BlockIQ4XS> {
    (0..nb)
        .map(|_| {
            let mut scales_l = [0u8; QK_K / 64];
            for b in &mut scales_l {
                *b = rng.byte();
            }
            let mut qs = [0u8; QK_K / 2];
            for b in &mut qs {
                *b = rng.byte();
            }
            BlockIQ4XS {
                d: rng.f16_scale(),
                scales_h: rng.next() as u16,
                scales_l,
                qs,
            }
        })
        .collect()
}

/// Packs 4 rows of `T` into a byte buffer with arbitrary `row_bytes` stride and `0xA5` sentinel padding.
fn pack_rows_with_stride<T: Copy>(rows: &[&[T]], row_bytes: usize) -> Vec<u8> {
    assert_eq!(rows.len(), 4);
    let data_bytes = rows[0].len() * size_of::<T>();
    assert!(row_bytes >= data_bytes);
    let mut buf = vec![0xA5u8; 4 * row_bytes];
    for (r, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), rows[0].len());
        let src = unsafe {
            std::slice::from_raw_parts(row.as_ptr() as *const u8, data_bytes)
        };
        let dst = &mut buf[r * row_bytes..r * row_bytes + data_bytes];
        dst.copy_from_slice(src);
    }
    buf
}

#[test]
fn test_f16_to_f32_helper_sanity() {
    assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    assert_eq!(f16_to_f32(0x3C00), 1.0f32);
    assert_eq!(f16_to_f32(0xBC00), -1.0f32);
    assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
    assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2.0f32.powi(-24));
    assert_eq!(f16_to_f32(0x83FF), -1023.0 * 2.0f32.powi(-24));
    assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
    assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
    assert!(f16_to_f32(0x7E00).is_nan());
    assert_eq!(f32_to_f16(1.0), 0x3C00);
    assert_eq!(f32_to_f16(-0.5), 0xB800);
}

#[test]
fn test_iq4_nl_q8_0_x4_even_and_odd_block_counts() {
    let mut rng = Rng(0x1111_2222_3333_4444);
    for &n in &[0usize, 32, 64, 96, 128, 160, 224, 512, 2048] {
        let nb = n / QK4_NL;
        let y = make_q8_0_blocks(&mut rng, nb);
        let w = make_iq4_nl_blocks(&mut rng, 4 * nb);
        let mut out = [f32::NAN; 4];

        unsafe {
            mk12_core::mk12_dot_iq4_nl_q8_0_x4(
                n as i32,
                out.as_mut_ptr(),
                w.as_ptr() as *const c_void,
                nb * size_of::<BlockIQ4NL>(),
                y.as_ptr() as *const c_void,
            );
        }

        for r in 0..4 {
            let want = ref_dot_iq4_nl_f64(&w[r * nb..(r + 1) * nb], &y);
            assert_close_f64(out[r], want, &format!("IQ4_NL n={} row={}", n, r));
        }
    }
}

#[test]
fn test_q8_0_q8_0_x4_even_and_odd_block_counts() {
    let mut rng = Rng(0x5555_6666_7777_8888);
    for &n in &[0usize, 32, 64, 96, 128, 160, 224, 512, 2048] {
        let nb = n / QK8_0;
        let y = make_q8_0_blocks(&mut rng, nb);
        let w = make_q8_0_blocks(&mut rng, 4 * nb);
        let mut out = [f32::NAN; 4];

        unsafe {
            mk12_core::mk12_dot_q8_0_q8_0_x4(
                n as i32,
                out.as_mut_ptr(),
                w.as_ptr() as *const c_void,
                nb * size_of::<BlockQ8_0>(),
                y.as_ptr() as *const c_void,
            );
        }

        for r in 0..4 {
            let want = ref_dot_q8_0_f64(&w[r * nb..(r + 1) * nb], &y);
            assert_close_f64(out[r], want, &format!("Q8_0 n={} row={}", n, r));
        }
    }
}

#[test]
fn test_iq4_xs_q8_k_x4_block_counts() {
    let mut rng = Rng(0x9999_AAAA_BBBB_CCCC);
    for &n in &[0usize, 256, 512, 768, 1024, 1280, 2048] {
        let nb = n / QK_K;
        let y = make_q8k_blocks(&mut rng, nb);
        let w = make_iq4_xs_blocks(&mut rng, 4 * nb);
        let mut out = [f32::NAN; 4];

        unsafe {
            mk12_core::mk12_dot_iq4_xs_q8_K_x4(
                n as i32,
                out.as_mut_ptr(),
                w.as_ptr() as *const c_void,
                nb * size_of::<BlockIQ4XS>(),
                y.as_ptr() as *const c_void,
            );
        }

        for r in 0..4 {
            let want = ref_dot_iq4_xs_f64(&w[r * nb..(r + 1) * nb], &y);
            assert_close_f64(out[r], want, &format!("IQ4_XS n={} row={}", n, r));
        }
    }
}

#[test]
fn test_q8_0_extreme_values_and_min_i8_weight_safety() {
    // Tests:
    // - all-zero weights/activations & -0.0 scales
    // - weight = -128 (i8::MIN) with activation = +127, -127, alternating +/-127
    //   (verifies vpsignb / vpmaddubsw overflow safety when weight is -128!)
    // - weight = +127 with activation = -128 and +127
    // - negative FP16 scales and subnormal FP16 scales
    let d_pos = f32_to_f16(0.25);
    let d_neg = f32_to_f16(-0.5);
    let d_sub = 0x0001u16; // smallest positive subnormal f16 (2^-24)
    let d_sub_neg = 0x83FFu16; // negative subnormal

    for &n in &[32usize, 96, 512] {
        let nb = n / QK8_0;

        // Case 1: All-zero
        let y_zero = vec![BlockQ8_0 { d: 0x8000, qs: [0; QK8_0] }; nb];
        let w_zero = vec![BlockQ8_0 { d: 0x0000, qs: [0; QK8_0] }; 4 * nb];
        let mut out = [99.0f32; 4];
        unsafe {
            mk12_core::mk12_dot_q8_0_q8_0_x4(
                n as i32,
                out.as_mut_ptr(),
                w_zero.as_ptr() as *const c_void,
                nb * size_of::<BlockQ8_0>(),
                y_zero.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            assert_eq!(out[r], 0.0, "Q8_0 all-zero n={} row={}", n, r);
        }

        // Case 2: Weight = -128 across different rows paired with activation = +127 / -127
        let mut alt_127 = [0i8; QK8_0];
        let mut alt_w = [0i8; QK8_0];
        for j in 0..QK8_0 {
            alt_127[j] = if j % 2 == 0 { 127 } else { -127 };
            alt_w[j] = if j % 2 == 0 { -128 } else { 127 };
        }

        let y_pos127 = vec![BlockQ8_0 { d: d_pos, qs: [127; QK8_0] }; nb];
        let y_neg127 = vec![BlockQ8_0 { d: d_neg, qs: [-127; QK8_0] }; nb];
        let y_alt = vec![BlockQ8_0 { d: d_neg, qs: alt_127 }; nb];

        let mut w_extreme = Vec::with_capacity(4 * nb);
        // Row 0: all -128, negative scale
        w_extreme.extend(std::iter::repeat_n(BlockQ8_0 { d: d_neg, qs: [-128; QK8_0] }, nb));
        // Row 1: all -128, positive scale
        w_extreme.extend(std::iter::repeat_n(BlockQ8_0 { d: d_pos, qs: [-128; QK8_0] }, nb));
        // Row 2: all +127, negative scale
        w_extreme.extend(std::iter::repeat_n(BlockQ8_0 { d: d_neg, qs: [127; QK8_0] }, nb));
        // Row 3: alternating -128/+127, subnormal scale
        w_extreme.extend(std::iter::repeat_n(BlockQ8_0 { d: d_sub_neg, qs: alt_w }, nb));

        for (tag, y) in [("y=+127", &y_pos127), ("y=-127", &y_neg127), ("y=alt127", &y_alt)] {
            unsafe {
                mk12_core::mk12_dot_q8_0_q8_0_x4(
                    n as i32,
                    out.as_mut_ptr(),
                    w_extreme.as_ptr() as *const c_void,
                    nb * size_of::<BlockQ8_0>(),
                    y.as_ptr() as *const c_void,
                );
            }
            for r in 0..4 {
                let want = ref_dot_q8_0_f64(&w_extreme[r * nb..(r + 1) * nb], y);
                assert_close_f64(out[r], want, &format!("Q8_0 extreme {} n={} row={}", tag, n, r));
            }
        }

        // Case 3: Activation = -128 with positive weights (+127, +1, 0) and subnormal scales
        let y_min128 = vec![BlockQ8_0 { d: d_sub, qs: [-128; QK8_0] }; nb];
        let mut w_nonneg = Vec::with_capacity(4 * nb);
        w_nonneg.extend(std::iter::repeat_n(BlockQ8_0 { d: d_pos, qs: [127; QK8_0] }, nb));
        w_nonneg.extend(std::iter::repeat_n(BlockQ8_0 { d: d_neg, qs: [127; QK8_0] }, nb));
        w_nonneg.extend(std::iter::repeat_n(BlockQ8_0 { d: d_sub_neg, qs: [1; QK8_0] }, nb));
        w_nonneg.extend(std::iter::repeat_n(BlockQ8_0 { d: d_pos, qs: [0; QK8_0] }, nb));

        unsafe {
            mk12_core::mk12_dot_q8_0_q8_0_x4(
                n as i32,
                out.as_mut_ptr(),
                w_nonneg.as_ptr() as *const c_void,
                nb * size_of::<BlockQ8_0>(),
                y_min128.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            let want = ref_dot_q8_0_f64(&w_nonneg[r * nb..(r + 1) * nb], &y_min128);
            assert_close_f64(out[r], want, &format!("Q8_0 y=-128 nonneg_w n={} row={}", n, r));
        }
    }
}

#[test]
fn test_iq4_nl_all_16_nibble_indices_and_extremes() {
    let d_pos = f32_to_f16(0.5);
    let d_neg = f32_to_f16(-0.75);
    let d_sub = 0x8001u16; // negative smallest subnormal

    // Test both pure odd-tail (n=32), pure SIMD pair (n=64), and combined (n=96)
    for &n in &[32usize, 64, 96] {
        let nb = n / QK4_NL;

        // All-zero check
        let y_zero = vec![BlockQ8_0 { d: d_neg, qs: [0; QK8_0] }; nb];
        let w_zero = vec![BlockIQ4NL { d: 0x0000, qs: [0; QK4_NL / 2] }; 4 * nb];
        let mut out = [1.0f32; 4];
        unsafe {
            mk12_core::mk12_dot_iq4_nl_q8_0_x4(
                n as i32,
                out.as_mut_ptr(),
                w_zero.as_ptr() as *const c_void,
                nb * size_of::<BlockIQ4NL>(),
                y_zero.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            assert_eq!(out[r], 0.0, "IQ4_NL zero n={} row={}", n, r);
        }

        // Sweep all 16 nibble indices in both low and high nibble positions
        let mut qs_y = [0i8; QK8_0];
        for j in 0..QK8_0 {
            qs_y[j] = if j % 3 == 0 { 127 } else if j % 3 == 1 { -127 } else { (j as i8) - 16 };
        }
        let y_pos = vec![BlockQ8_0 { d: d_pos, qs: qs_y }; nb];
        let y_neg = vec![BlockQ8_0 { d: d_neg, qs: qs_y }; nb];

        for nib_lo in 0u8..16 {
            let nib_hi = 15 - nib_lo;
            let packed = (nib_hi << 4) | nib_lo;
            let mut w = Vec::with_capacity(4 * nb);
            // Row 0: packed = (nib_hi, nib_lo), positive scale
            w.extend(std::iter::repeat_n(BlockIQ4NL { d: d_pos, qs: [packed; QK4_NL / 2] }, nb));
            // Row 1: same nibble in both halves, negative scale
            w.extend(std::iter::repeat_n(BlockIQ4NL { d: d_neg, qs: [(nib_lo << 4) | nib_lo; QK4_NL / 2] }, nb));
            // Row 2: sequential nibbles 0..15 across the 16 bytes, subnormal negative scale
            let mut seq_qs = [0u8; QK4_NL / 2];
            for j in 0..16 {
                seq_qs[j] = (((((j + 1) as u8) + nib_lo) & 0xF) << 4) | (((j as u8) + nib_lo) & 0xF);
            }
            w.extend(std::iter::repeat_n(BlockIQ4NL { d: d_sub, qs: seq_qs }, nb));
            // Row 3: all index 0 (-127) vs index 15 (+113) alternating
            let alt_qs = [0xF0u8; QK4_NL / 2];
            w.extend(std::iter::repeat_n(BlockIQ4NL { d: d_neg, qs: alt_qs }, nb));

            for (tag, y) in [("dy>0", &y_pos), ("dy<0", &y_neg)] {
                unsafe {
                    mk12_core::mk12_dot_iq4_nl_q8_0_x4(
                        n as i32,
                        out.as_mut_ptr(),
                        w.as_ptr() as *const c_void,
                        nb * size_of::<BlockIQ4NL>(),
                        y.as_ptr() as *const c_void,
                    );
                }
                for r in 0..4 {
                    let want = ref_dot_iq4_nl_f64(&w[r * nb..(r + 1) * nb], y);
                    assert_close_f64(
                        out[r],
                        want,
                        &format!("IQ4_NL nib={} {} n={} row={}", nib_lo, tag, n, r),
                    );
                }
            }
        }
    }
}

#[test]
fn test_iq4_xs_all_scales_and_nibble_combinations() {
    let d_pos = f32_to_f16(0.125);
    let d_neg = f32_to_f16(-0.25);

    // Exhaustively test all 64 scale combinations (0..64 -> ls in -32..=31)
    // across all 8 sub-blocks of BlockIQ4XS (every scales_h 2-bit pair & scales_l nibble).
    let mut y_qs = [0i8; QK_K];
    let mut bsums = [0i16; QK_K / 16];
    for j in 0..QK_K {
        let q = match j % 4 {
            0 => 127,
            1 => -127,
            2 => 64,
            _ => -33,
        };
        y_qs[j] = q;
        bsums[j / 16] += q as i16;
    }

    let y_pos = [BlockQ8K { d: 0.75, qs: y_qs, bsums }];
    let y_neg = [BlockQ8K { d: -1.25, qs: y_qs, bsums }];

    // Test all 64 scale codes in batches, cycling nibbles 0..15 across sub-blocks
    for base_sc in 0u8..64 {
        let mut w = [BlockIQ4XS {
            d: d_pos,
            scales_h: 0,
            scales_l: [0; QK_K / 64],
            qs: [0; QK_K / 2],
        }; 4];

        for r in 0..4 {
            let mut sh: u16 = 0;
            let mut sl = [0u8; QK_K / 64];
            for ib in 0..8 {
                // Ensure every sub-block ib sees every 6-bit scale code 0..63
                let sc6 = (base_sc.wrapping_add((r as u8) * 13 + (ib as u8) * 7)) & 0x3F;
                let lo4 = sc6 & 0x0F;
                let hi2 = (sc6 >> 4) & 0x03;
                if ib % 2 == 0 {
                    sl[ib / 2] |= lo4;
                } else {
                    sl[ib / 2] |= lo4 << 4;
                }
                sh |= (hi2 as u16) << (2 * ib);
            }
            let mut qs = [0u8; QK_K / 2];
            for j in 0..(QK_K / 2) {
                let nib_lo = ((j + r * 3 + base_sc as usize) & 0x0F) as u8;
                let nib_hi = ((15 - nib_lo as usize + j) & 0x0F) as u8;
                qs[j] = (nib_hi << 4) | nib_lo;
            }
            w[r] = BlockIQ4XS {
                d: if r % 2 == 0 { d_pos } else { d_neg },
                scales_h: sh,
                scales_l: sl,
                qs,
            };
        }

        let mut out = [f32::NAN; 4];
        for (tag, y) in [("yd>0", &y_pos), ("yd<0", &y_neg)] {
            unsafe {
                mk12_core::mk12_dot_iq4_xs_q8_K_x4(
                    QK_K as i32,
                    out.as_mut_ptr(),
                    w.as_ptr() as *const c_void,
                    size_of::<BlockIQ4XS>(),
                    y.as_ptr() as *const c_void,
                );
            }
            for r in 0..4 {
                let want = ref_dot_iq4_xs_f64(&w[r..r + 1], y);
                assert_close_f64(
                    out[r],
                    want,
                    &format!("IQ4_XS base_sc={} {} row={}", base_sc, tag, r),
                );
            }
        }
    }

    // All-zero BlockIQ4XS
    let w_zero = [BlockIQ4XS {
        d: 0x8000,
        scales_h: 0,
        scales_l: [0; QK_K / 64],
        qs: [0; QK_K / 2],
    }; 4];
    let mut out = [123.0f32; 4];
    unsafe {
        mk12_core::mk12_dot_iq4_xs_q8_K_x4(
            QK_K as i32,
            out.as_mut_ptr(),
            w_zero.as_ptr() as *const c_void,
            size_of::<BlockIQ4XS>(),
            y_neg.as_ptr() as *const c_void,
        );
    }
    for r in 0..4 {
        assert_eq!(out[r], 0.0, "IQ4_XS all-zero row={}", r);
    }
}

#[test]
fn test_non_contiguous_row_bytes_stride() {
    let mut rng = Rng(0xABCD_EF01_2345_6789);

    // 1. IQ4_XS with odd and aligned extra row padding
    for &extra in &[17usize, 64, 131] {
        let n = 512usize;
        let nb = n / QK_K;
        let y = make_q8k_blocks(&mut rng, nb);
        let rows_vec: Vec<Vec<BlockIQ4XS>> = (0..4).map(|_| make_iq4_xs_blocks(&mut rng, nb)).collect();
        let row_refs: Vec<&[BlockIQ4XS]> = rows_vec.iter().map(|v| v.as_slice()).collect();
        let row_bytes = nb * size_of::<BlockIQ4XS>() + extra;
        let packed = pack_rows_with_stride(&row_refs, row_bytes);

        let mut out = [0.0f32; 4];
        unsafe {
            mk12_core::mk12_dot_iq4_xs_q8_K_x4(
                n as i32,
                out.as_mut_ptr(),
                packed.as_ptr() as *const c_void,
                row_bytes,
                y.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            assert_close_f64(
                out[r],
                ref_dot_iq4_xs_f64(row_refs[r], &y),
                &format!("IQ4_XS stride extra={} row={}", extra, r),
            );
        }
    }

    // 2. IQ4_NL (including odd tail n=96 and even n=128) with extra row padding
    for &(n, extra) in &[(96usize, 19usize), (128, 64), (512, 137)] {
        let nb = n / QK4_NL;
        let y = make_q8_0_blocks(&mut rng, nb);
        let rows_vec: Vec<Vec<BlockIQ4NL>> = (0..4).map(|_| make_iq4_nl_blocks(&mut rng, nb)).collect();
        let row_refs: Vec<&[BlockIQ4NL]> = rows_vec.iter().map(|v| v.as_slice()).collect();
        let row_bytes = nb * size_of::<BlockIQ4NL>() + extra;
        let packed = pack_rows_with_stride(&row_refs, row_bytes);

        let mut out = [0.0f32; 4];
        unsafe {
            mk12_core::mk12_dot_iq4_nl_q8_0_x4(
                n as i32,
                out.as_mut_ptr(),
                packed.as_ptr() as *const c_void,
                row_bytes,
                y.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            assert_close_f64(
                out[r],
                ref_dot_iq4_nl_f64(row_refs[r], &y),
                &format!("IQ4_NL stride n={} extra={} row={}", n, extra, r),
            );
        }
    }

    // 3. Q8_0 with extra row padding
    for &(n, extra) in &[(96usize, 23usize), (128, 64), (512, 145)] {
        let nb = n / QK8_0;
        let y = make_q8_0_blocks(&mut rng, nb);
        let rows_vec: Vec<Vec<BlockQ8_0>> = (0..4).map(|_| make_q8_0_blocks(&mut rng, nb)).collect();
        let row_refs: Vec<&[BlockQ8_0]> = rows_vec.iter().map(|v| v.as_slice()).collect();
        let row_bytes = nb * size_of::<BlockQ8_0>() + extra;
        let packed = pack_rows_with_stride(&row_refs, row_bytes);

        let mut out = [0.0f32; 4];
        unsafe {
            mk12_core::mk12_dot_q8_0_q8_0_x4(
                n as i32,
                out.as_mut_ptr(),
                packed.as_ptr() as *const c_void,
                row_bytes,
                y.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            assert_close_f64(
                out[r],
                ref_dot_q8_0_f64(row_refs[r], &y),
                &format!("Q8_0 stride n={} extra={} row={}", n, extra, r),
            );
        }
    }
}

#[test]
fn test_row_isolation_bit_identical() {
    let mut rng = Rng(0xCAFE_BABE_1357_2468);

    // 1. IQ4_XS row isolation (n = 512)
    {
        let n = 512usize;
        let nb = n / QK_K;
        let y = make_q8k_blocks(&mut rng, nb);
        let base_w = make_iq4_xs_blocks(&mut rng, 4 * nb);
        let row_bytes = nb * size_of::<BlockIQ4XS>();
        let mut base_out = [0.0f32; 4];
        unsafe {
            mk12_core::mk12_dot_iq4_xs_q8_K_x4(
                n as i32,
                base_out.as_mut_ptr(),
                base_w.as_ptr() as *const c_void,
                row_bytes,
                y.as_ptr() as *const c_void,
            );
        }

        for target in 0..4 {
            let mut w = base_w.clone();
            for b in &mut w[target * nb..(target + 1) * nb] {
                b.d ^= 0x8421;
                b.scales_h ^= 0x5555;
                b.scales_l[0] ^= 0xFF;
                b.qs[0] ^= 0xA5;
                b.qs[QK_K / 2 - 1] ^= 0x5A;
            }
            let mut out = [f32::NAN; 4];
            unsafe {
                mk12_core::mk12_dot_iq4_xs_q8_K_x4(
                    n as i32,
                    out.as_mut_ptr(),
                    w.as_ptr() as *const c_void,
                    row_bytes,
                    y.as_ptr() as *const c_void,
                );
            }
            assert_ne!(out[target].to_bits(), base_out[target].to_bits(), "IQ4_XS target row {} unchanged", target);
            assert_close_f64(out[target], ref_dot_iq4_xs_f64(&w[target * nb..(target + 1) * nb], &y), "IQ4_XS mutated");
            for r in 0..4 {
                if r != target {
                    assert_eq!(
                        out[r].to_bits(),
                        base_out[r].to_bits(),
                        "IQ4_XS mutating row {} altered row {}",
                        target,
                        r
                    );
                }
            }
        }
    }

    // 2. IQ4_NL row isolation (odd block count n = 96, exercising both SIMD and scalar tail)
    {
        let n = 96usize;
        let nb = n / QK4_NL;
        let y = make_q8_0_blocks(&mut rng, nb);
        let base_w = make_iq4_nl_blocks(&mut rng, 4 * nb);
        let row_bytes = nb * size_of::<BlockIQ4NL>();
        let mut base_out = [0.0f32; 4];
        unsafe {
            mk12_core::mk12_dot_iq4_nl_q8_0_x4(
                n as i32,
                base_out.as_mut_ptr(),
                base_w.as_ptr() as *const c_void,
                row_bytes,
                y.as_ptr() as *const c_void,
            );
        }

        for target in 0..4 {
            let mut w = base_w.clone();
            // Mutate both SIMD block (0) and odd-tail block (nb - 1)
            w[target * nb].d ^= 0x8421;
            w[target * nb].qs[0] ^= 0xFF;
            w[target * nb + nb - 1].d ^= 0x8000;
            w[target * nb + nb - 1].qs[QK4_NL / 2 - 1] ^= 0xFF;

            let mut out = [f32::NAN; 4];
            unsafe {
                mk12_core::mk12_dot_iq4_nl_q8_0_x4(
                    n as i32,
                    out.as_mut_ptr(),
                    w.as_ptr() as *const c_void,
                    row_bytes,
                    y.as_ptr() as *const c_void,
                );
            }
            assert_ne!(out[target].to_bits(), base_out[target].to_bits(), "IQ4_NL target row {} unchanged", target);
            assert_close_f64(out[target], ref_dot_iq4_nl_f64(&w[target * nb..(target + 1) * nb], &y), "IQ4_NL mutated");
            for r in 0..4 {
                if r != target {
                    assert_eq!(
                        out[r].to_bits(),
                        base_out[r].to_bits(),
                        "IQ4_NL mutating row {} altered row {}",
                        target,
                        r
                    );
                }
            }
        }
    }

    // 3. Q8_0 row isolation (n = 160)
    {
        let n = 160usize;
        let nb = n / QK8_0;
        let y = make_q8_0_blocks(&mut rng, nb);
        let base_w = make_q8_0_blocks(&mut rng, 4 * nb);
        let row_bytes = nb * size_of::<BlockQ8_0>();
        let mut base_out = [0.0f32; 4];
        unsafe {
            mk12_core::mk12_dot_q8_0_q8_0_x4(
                n as i32,
                base_out.as_mut_ptr(),
                base_w.as_ptr() as *const c_void,
                row_bytes,
                y.as_ptr() as *const c_void,
            );
        }

        for target in 0..4 {
            let mut w = base_w.clone();
            w[target * nb].d ^= 0x8421;
            w[target * nb].qs[0] = w[target * nb].qs[0].wrapping_neg().wrapping_add(17);
            w[target * nb + nb - 1].qs[QK8_0 - 1] = -128;

            let mut out = [f32::NAN; 4];
            unsafe {
                mk12_core::mk12_dot_q8_0_q8_0_x4(
                    n as i32,
                    out.as_mut_ptr(),
                    w.as_ptr() as *const c_void,
                    row_bytes,
                    y.as_ptr() as *const c_void,
                );
            }
            assert_ne!(out[target].to_bits(), base_out[target].to_bits(), "Q8_0 target row {} unchanged", target);
            assert_close_f64(out[target], ref_dot_q8_0_f64(&w[target * nb..(target + 1) * nb], &y), "Q8_0 mutated");
            for r in 0..4 {
                if r != target {
                    assert_eq!(
                        out[r].to_bits(),
                        base_out[r].to_bits(),
                        "Q8_0 mutating row {} altered row {}",
                        target,
                        r
                    );
                }
            }
        }
    }
}

#[test]
fn test_out4_overwrite_and_guard_sentinels() {
    let mut rng = Rng(0x0F0E_0D0C_0B0A_0908);
    let guard_lo = (-42.25f32).to_bits();
    let guard_hi = 777.125f32.to_bits();

    // Verify all 3 kernels completely overwrite out4 (ignoring initial NaN/Inf/garbage)
    // and never touch surrounding guard slots.
    let n_k = 256usize;
    let y_k = make_q8k_blocks(&mut rng, 1);
    let w_xs = make_iq4_xs_blocks(&mut rng, 4);
    let mut buf = [
        f32::from_bits(guard_lo),
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        9999.5,
        f32::from_bits(guard_hi),
    ];
    unsafe {
        mk12_core::mk12_dot_iq4_xs_q8_K_x4(
            n_k as i32,
            buf[1..5].as_mut_ptr(),
            w_xs.as_ptr() as *const c_void,
            size_of::<BlockIQ4XS>(),
            y_k.as_ptr() as *const c_void,
        );
    }
    assert_eq!(buf[0].to_bits(), guard_lo);
    assert_eq!(buf[5].to_bits(), guard_hi);
    for r in 0..4 {
        assert_close_f64(buf[1 + r], ref_dot_iq4_xs_f64(&w_xs[r..r + 1], &y_k), "IQ4_XS guard");
    }

    let n_32 = 96usize;
    let nb_32 = n_32 / QK8_0;
    let y_32 = make_q8_0_blocks(&mut rng, nb_32);
    let w_nl = make_iq4_nl_blocks(&mut rng, 4 * nb_32);
    buf = [
        f32::from_bits(guard_lo),
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1234.5,
        f32::from_bits(guard_hi),
    ];
    unsafe {
        mk12_core::mk12_dot_iq4_nl_q8_0_x4(
            n_32 as i32,
            buf[1..5].as_mut_ptr(),
            w_nl.as_ptr() as *const c_void,
            nb_32 * size_of::<BlockIQ4NL>(),
            y_32.as_ptr() as *const c_void,
        );
    }
    assert_eq!(buf[0].to_bits(), guard_lo);
    assert_eq!(buf[5].to_bits(), guard_hi);
    for r in 0..4 {
        assert_close_f64(
            buf[1 + r],
            ref_dot_iq4_nl_f64(&w_nl[r * nb_32..(r + 1) * nb_32], &y_32),
            "IQ4_NL guard",
        );
    }

    let w_q8 = make_q8_0_blocks(&mut rng, 4 * nb_32);
    buf = [
        f32::from_bits(guard_lo),
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1234.5,
        f32::from_bits(guard_hi),
    ];
    unsafe {
        mk12_core::mk12_dot_q8_0_q8_0_x4(
            n_32 as i32,
            buf[1..5].as_mut_ptr(),
            w_q8.as_ptr() as *const c_void,
            nb_32 * size_of::<BlockQ8_0>(),
            y_32.as_ptr() as *const c_void,
        );
    }
    assert_eq!(buf[0].to_bits(), guard_lo);
    assert_eq!(buf[5].to_bits(), guard_hi);
    for r in 0..4 {
        assert_close_f64(
            buf[1 + r],
            ref_dot_q8_0_f64(&w_q8[r * nb_32..(r + 1) * nb_32], &y_32),
            "Q8_0 guard",
        );
    }
}

#[test]
fn test_iq4_xs_x4_xm_and_gu_x4_bit_exact() {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
    for &n in &[512usize, 2048usize] {
        let nb = n / QK_K;
        let wg = make_iq4_xs_blocks(&mut rng, 4 * nb);
        let wu = make_iq4_xs_blocks(&mut rng, 4 * nb);
        let row_bytes = nb * size_of::<BlockIQ4XS>() + 64; // non-contiguous stride
        let wg_rows: Vec<&[BlockIQ4XS]> = (0..4).map(|r| &wg[r * nb..(r + 1) * nb]).collect();
        let wu_rows: Vec<&[BlockIQ4XS]> = (0..4).map(|r| &wu[r * nb..(r + 1) * nb]).collect();
        let wg_buf = pack_rows_with_stride(&wg_rows, row_bytes);
        let wu_buf = pack_rows_with_stride(&wu_rows, row_bytes);

        let y0 = make_q8k_blocks(&mut rng, nb);
        let y1 = make_q8k_blocks(&mut rng, nb);
        let y2 = make_q8k_blocks(&mut rng, nb);
        let y3 = make_q8k_blocks(&mut rng, nb);
        let ys = [&y0, &y1, &y2, &y3];

        let mut ref_g = [[0.0f32; 4]; 4];
        let mut ref_u = [0.0f32; 4];
        for (k, yk) in ys.iter().enumerate() {
            unsafe {
                mk12_core::mk12_dot_iq4_xs_q8_K_x4(
                    n as i32,
                    ref_g[k].as_mut_ptr(),
                    wg_buf.as_ptr() as *const c_void,
                    row_bytes,
                    yk.as_ptr() as *const c_void,
                );
            }
        }
        unsafe {
            mk12_core::mk12_dot_iq4_xs_q8_K_x4(
                n as i32,
                ref_u.as_mut_ptr(),
                wu_buf.as_ptr() as *const c_void,
                row_bytes,
                y0.as_ptr() as *const c_void,
            );
        }

        // Check gu_x4 0-ULP parity
        let mut gu_g = [f32::NAN; 4];
        let mut gu_u = [f32::NAN; 4];
        unsafe {
            mk12_core::mk12_dot_iq4_xs_q8_K_gu_x4(
                n as i32,
                gu_g.as_mut_ptr(),
                gu_u.as_mut_ptr(),
                wg_buf.as_ptr() as *const c_void,
                wu_buf.as_ptr() as *const c_void,
                row_bytes,
                y0.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            assert_eq!(gu_g[r].to_bits(), ref_g[0][r].to_bits(), "gu_x4 gate n={} r={}", n, r);
            assert_eq!(gu_u[r].to_bits(), ref_u[r].to_bits(), "gu_x4 up n={} r={}", n, r);
        }

        // Check x4_xm 0-ULP parity for m = 1, 2, 3, 4
        for m in 1..=4usize {
            let mut out = [f32::NAN; 16];
            unsafe {
                mk12_core::mk12_dot_iq4_xs_q8_K_x4_xm(
                    n as i32,
                    m as i32,
                    out.as_mut_ptr(),
                    wg_buf.as_ptr() as *const c_void,
                    row_bytes,
                    y0.as_ptr() as *const c_void,
                    y1.as_ptr() as *const c_void,
                    y2.as_ptr() as *const c_void,
                    y3.as_ptr() as *const c_void,
                );
            }
            for k in 0..m {
                for r in 0..4 {
                    assert_eq!(
                        out[k * 4 + r].to_bits(),
                        ref_g[k][r].to_bits(),
                        "x4_xm n={} m={} k={} r={}",
                        n,
                        m,
                        k,
                        r
                    );
                }
            }
        }
    }
}

#[test]
fn test_iq4_xs_r4_pack_unpack_and_bit_exact() {
    let mut rng = Rng(0x9001_5AFE_CAFE_F00D);
    for &n in &[256usize, 512, 2048] {
        let nb = n / QK_K;
        let row_bytes = nb * size_of::<BlockIQ4XS>();
        let nrows = 8usize;

        let wg_blocks = make_iq4_xs_blocks(&mut rng, nrows * nb);
        let wu_blocks = make_iq4_xs_blocks(&mut rng, nrows * nb);
        let src_g = unsafe {
            std::slice::from_raw_parts(wg_blocks.as_ptr() as *const u8, nrows * row_bytes)
        };
        let src_u = unsafe {
            std::slice::from_raw_parts(wu_blocks.as_ptr() as *const u8, nrows * row_bytes)
        };

        let mut packed_g = vec![0u8; nrows * row_bytes];
        let mut packed_u = vec![0u8; nrows * row_bytes];
        let mut unpacked_g = vec![0u8; nrows * row_bytes];
        unsafe {
            mk12_core::mk12_pack_iq4_xs_r4(
                packed_g.as_mut_ptr() as *mut c_void,
                src_g.as_ptr() as *const c_void,
                nrows as i32,
                row_bytes,
            );
            mk12_core::mk12_pack_iq4_xs_r4(
                packed_u.as_mut_ptr() as *mut c_void,
                src_u.as_ptr() as *const c_void,
                nrows as i32,
                row_bytes,
            );
            mk12_core::mk12_unpack_iq4_xs_r4(
                unpacked_g.as_mut_ptr() as *mut c_void,
                packed_g.as_ptr() as *const c_void,
                nrows as i32,
                row_bytes,
            );
        }
        assert_eq!(src_g, unpacked_g.as_slice(), "r4 pack/unpack roundtrip mismatch n={}", n);

        let y0 = make_q8k_blocks(&mut rng, nb);
        let y1 = make_q8k_blocks(&mut rng, nb);
        let y2 = make_q8k_blocks(&mut rng, nb);
        let y3 = make_q8k_blocks(&mut rng, nb);

        for g in 0..(nrows / 4) {
            let g_src_ptr = unsafe { src_g.as_ptr().add(g * 4 * row_bytes) as *const c_void };
            let u_src_ptr = unsafe { src_u.as_ptr().add(g * 4 * row_bytes) as *const c_void };
            let g_r4_ptr = unsafe { packed_g.as_ptr().add(g * 4 * row_bytes) as *const c_void };
            let u_r4_ptr = unsafe { packed_u.as_ptr().add(g * 4 * row_bytes) as *const c_void };

            // 1. x4 0-ULP parity
            let mut ref_out = [f32::NAN; 4];
            let mut r4_out = [f32::NAN; 4];
            unsafe {
                mk12_core::mk12_dot_iq4_xs_q8_K_x4(
                    n as i32,
                    ref_out.as_mut_ptr(),
                    g_src_ptr,
                    row_bytes,
                    y0.as_ptr() as *const c_void,
                );
                mk12_core::mk12_dot_iq4_xs_r4_q8_K_x4(
                    n as i32,
                    r4_out.as_mut_ptr(),
                    g_r4_ptr,
                    y0.as_ptr() as *const c_void,
                );
            }
            for r in 0..4 {
                assert_eq!(
                    r4_out[r].to_bits(),
                    ref_out[r].to_bits(),
                    "r4 x4 mismatch n={} g={} r={}",
                    n,
                    g,
                    r
                );
            }

            // 2. x4_xm 0-ULP parity for m = 1..=4
            for m in 1..=4usize {
                let mut ref_xm = [f32::NAN; 16];
                let mut r4_xm = [f32::NAN; 16];
                unsafe {
                    mk12_core::mk12_dot_iq4_xs_q8_K_x4_xm(
                        n as i32,
                        m as i32,
                        ref_xm.as_mut_ptr(),
                        g_src_ptr,
                        row_bytes,
                        y0.as_ptr() as *const c_void,
                        y1.as_ptr() as *const c_void,
                        y2.as_ptr() as *const c_void,
                        y3.as_ptr() as *const c_void,
                    );
                    mk12_core::mk12_dot_iq4_xs_r4_q8_K_x4_xm(
                        n as i32,
                        m as i32,
                        r4_xm.as_mut_ptr(),
                        g_r4_ptr,
                        y0.as_ptr() as *const c_void,
                        y1.as_ptr() as *const c_void,
                        y2.as_ptr() as *const c_void,
                        y3.as_ptr() as *const c_void,
                    );
                }
                for k in 0..m {
                    for r in 0..4 {
                        assert_eq!(
                            r4_xm[k * 4 + r].to_bits(),
                            ref_xm[k * 4 + r].to_bits(),
                            "r4 x4_xm mismatch n={} g={} m={} k={} r={}",
                            n,
                            g,
                            m,
                            k,
                            r
                        );
                    }
                }
            }

            // 3. gu_x4 0-ULP parity
            let mut ref_g = [f32::NAN; 4];
            let mut ref_u = [f32::NAN; 4];
            let mut r4_g = [f32::NAN; 4];
            let mut r4_u = [f32::NAN; 4];
            unsafe {
                mk12_core::mk12_dot_iq4_xs_q8_K_gu_x4(
                    n as i32,
                    ref_g.as_mut_ptr(),
                    ref_u.as_mut_ptr(),
                    g_src_ptr,
                    u_src_ptr,
                    row_bytes,
                    y0.as_ptr() as *const c_void,
                );
                mk12_core::mk12_dot_iq4_xs_r4_q8_K_gu_x4(
                    n as i32,
                    r4_g.as_mut_ptr(),
                    r4_u.as_mut_ptr(),
                    g_r4_ptr,
                    u_r4_ptr,
                    y0.as_ptr() as *const c_void,
                );
            }
            for r in 0..4 {
                assert_eq!(
                    r4_g[r].to_bits(),
                    ref_g[r].to_bits(),
                    "r4 gu_x4 gate mismatch n={} g={} r={}",
                    n,
                    g,
                    r
                );
                assert_eq!(
                    r4_u[r].to_bits(),
                    ref_u[r].to_bits(),
                    "r4 gu_x4 up mismatch n={} g={} r={}",
                    n,
                    g,
                    r
                );
            }
        }
    }
}
