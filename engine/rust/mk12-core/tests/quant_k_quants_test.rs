//! Integration tests for the three K-quant 4-row shared-activation kernels:
//!   - `mk12_dot_q4_K_q8_K_x4`
//!   - `mk12_dot_q5_K_q8_K_x4`
//!   - `mk12_dot_q6_K_q8_K_x4`

use std::ffi::c_void;
use std::mem::size_of;

use mk12_core::{mk12_dot_q4_K_q8_K_x4, mk12_dot_q5_K_q8_K_x4, mk12_dot_q6_K_q8_K_x4};

const QK_K: usize = 256;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct BlockQ8K {
    d: f32,
    qs: [i8; QK_K],
    bsums: [i16; QK_K / 16],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct BlockQ4K {
    d: u16,
    dmin: u16,
    scales: [u8; 12],
    qs: [u8; QK_K / 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct BlockQ5K {
    d: u16,
    dmin: u16,
    scales: [u8; 12],
    qh: [u8; QK_K / 8],
    qs: [u8; QK_K / 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct BlockQ6K {
    ql: [u8; QK_K / 2],
    qh: [u8; QK_K / 4],
    scales: [i8; QK_K / 16],
    d: u16,
}

const _: () = {
    assert!(size_of::<BlockQ8K>() == 292);
    assert!(size_of::<BlockQ4K>() == 144);
    assert!(size_of::<BlockQ5K>() == 176);
    assert!(size_of::<BlockQ6K>() == 210);
};

/// Pure-Rust IEEE-754 binary16 -> binary32 conversion (handles normals, subnormals, +/-0, +/-Inf, NaN).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: u32 = 127 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        sign | (((exp as u32) + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Deterministic xorshift64* PRNG for reproducible tests.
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

    fn i8(&mut self) -> i8 {
        self.byte() as i8
    }

    /// Finite non-subnormal FP16 value with random sign in roughly [-2.0, -0.03125] U [0.03125, 2.0].
    fn f16_scale(&mut self) -> u16 {
        let sign = ((self.next() & 1) as u16) << 15;
        let exp = (10u16 + (self.next() % 6) as u16) << 10;
        let man = (self.next() & 0x3FF) as u16;
        sign | exp | man
    }

    /// Encode a small integer magnitude as a finite FP16 value with controllable sign.
    fn f16_from_small(val: f32) -> u16 {
        if val == 0.0 {
            return if val.is_sign_negative() { 0x8000 } else { 0x0000 };
        }
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = ((bits >> 13) & 0x03FF) as u16;
        assert!(exp > 0 && exp < 31, "f16_from_small out of normal range");
        sign | ((exp as u16) << 10) | mant
    }
}

fn compute_bsums(qs: &[i8; QK_K]) -> [i16; QK_K / 16] {
    let mut bsums = [0i16; QK_K / 16];
    for (j, &q) in qs.iter().enumerate() {
        bsums[j / 16] += q as i16;
    }
    bsums
}

fn make_q8k_random(rng: &mut Rng, nb: usize) -> Vec<BlockQ8K> {
    (0..nb)
        .map(|_| {
            let mut qs = [0i8; QK_K];
            for q in &mut qs {
                *q = rng.i8();
            }
            let bsums = compute_bsums(&qs);
            let d = ((rng.next() % 2000) as f32 - 1000.0) * 0.0005;
            BlockQ8K { d, qs, bsums }
        })
        .collect()
}

fn make_q4k_random(rng: &mut Rng, nb: usize) -> Vec<BlockQ4K> {
    (0..nb)
        .map(|_| {
            let mut scales = [0u8; 12];
            for b in &mut scales {
                *b = rng.byte();
            }
            let mut qs = [0u8; QK_K / 2];
            for b in &mut qs {
                *b = rng.byte();
            }
            BlockQ4K {
                d: rng.f16_scale(),
                dmin: rng.f16_scale(),
                scales,
                qs,
            }
        })
        .collect()
}

fn make_q5k_random(rng: &mut Rng, nb: usize) -> Vec<BlockQ5K> {
    (0..nb)
        .map(|_| {
            let mut scales = [0u8; 12];
            for b in &mut scales {
                *b = rng.byte();
            }
            let mut qh = [0u8; QK_K / 8];
            for b in &mut qh {
                *b = rng.byte();
            }
            let mut qs = [0u8; QK_K / 2];
            for b in &mut qs {
                *b = rng.byte();
            }
            BlockQ5K {
                d: rng.f16_scale(),
                dmin: rng.f16_scale(),
                scales,
                qh,
                qs,
            }
        })
        .collect()
}

fn make_q6k_random(rng: &mut Rng, nb: usize) -> Vec<BlockQ6K> {
    (0..nb)
        .map(|_| {
            let mut ql = [0u8; QK_K / 2];
            for b in &mut ql {
                *b = rng.byte();
            }
            let mut qh = [0u8; QK_K / 4];
            for b in &mut qh {
                *b = rng.byte();
            }
            let mut scales = [0i8; QK_K / 16];
            for b in &mut scales {
                *b = rng.i8();
            }
            BlockQ6K {
                ql,
                qh,
                scales,
                d: rng.f16_scale(),
            }
        })
        .collect()
}

fn get_scale_min_k4_ref(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Exact element-wise f64 reference dot product for Q4_K x Q8_K.
fn ref_dot_q4_k_f64(x: &[BlockQ4K], y: &[BlockQ8K]) -> f64 {
    assert_eq!(x.len(), y.len());
    let mut sum = 0.0f64;
    for (bx, by) in x.iter().zip(y.iter()) {
        let d = f16_to_f32(bx.d) as f64;
        let dmin = f16_to_f32(bx.dmin) as f64;
        let yd = by.d as f64;
        for j in 0..4 {
            let (sc0, m0) = get_scale_min_k4_ref(2 * j, &bx.scales);
            let (sc1, m1) = get_scale_min_k4_ref(2 * j + 1, &bx.scales);
            for l in 0..32 {
                let byte = bx.qs[j * 32 + l];
                let q0 = (byte & 0x0F) as f64;
                let q1 = (byte >> 4) as f64;
                let w0 = d * (sc0 as f64) * q0 - dmin * (m0 as f64);
                let w1 = d * (sc1 as f64) * q1 - dmin * (m1 as f64);
                let y0 = yd * (by.qs[j * 64 + l] as f64);
                let y1 = yd * (by.qs[j * 64 + 32 + l] as f64);
                sum += w0 * y0 + w1 * y1;
            }
        }
    }
    sum
}

/// Exact element-wise f64 reference dot product for Q5_K x Q8_K.
fn ref_dot_q5_k_f64(x: &[BlockQ5K], y: &[BlockQ8K]) -> f64 {
    assert_eq!(x.len(), y.len());
    let mut sum = 0.0f64;
    for (bx, by) in x.iter().zip(y.iter()) {
        let d = f16_to_f32(bx.d) as f64;
        let dmin = f16_to_f32(bx.dmin) as f64;
        let yd = by.d as f64;
        for j in 0..4 {
            let (sc0, m0) = get_scale_min_k4_ref(2 * j, &bx.scales);
            let (sc1, m1) = get_scale_min_k4_ref(2 * j + 1, &bx.scales);
            let u1 = 1u8 << (2 * j);
            let u2 = 1u8 << (2 * j + 1);
            for l in 0..32 {
                let byte = bx.qs[j * 32 + l];
                let h = bx.qh[l];
                let q0 = ((byte & 0x0F) + if (h & u1) != 0 { 16 } else { 0 }) as f64;
                let q1 = ((byte >> 4) + if (h & u2) != 0 { 16 } else { 0 }) as f64;
                let w0 = d * (sc0 as f64) * q0 - dmin * (m0 as f64);
                let w1 = d * (sc1 as f64) * q1 - dmin * (m1 as f64);
                let y0 = yd * (by.qs[j * 64 + l] as f64);
                let y1 = yd * (by.qs[j * 64 + 32 + l] as f64);
                sum += w0 * y0 + w1 * y1;
            }
        }
    }
    sum
}

/// Exact element-wise f64 reference dot product for Q6_K x Q8_K.
fn ref_dot_q6_k_f64(x: &[BlockQ6K], y: &[BlockQ8K]) -> f64 {
    assert_eq!(x.len(), y.len());
    let mut sum = 0.0f64;
    for (bx, by) in x.iter().zip(y.iter()) {
        let d = f16_to_f32(bx.d) as f64;
        let yd = by.d as f64;
        for half in 0..2 {
            let ql = &bx.ql[half * 64..];
            let qh = &bx.qh[half * 32..];
            let sc = &bx.scales[half * 8..];
            let q8 = &by.qs[half * 128..];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32) as f64;
                let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as f64;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as f64;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as f64;
                let w1 = d * (sc[is + 0] as f64) * q1;
                let w2 = d * (sc[is + 2] as f64) * q2;
                let w3 = d * (sc[is + 4] as f64) * q3;
                let w4 = d * (sc[is + 6] as f64) * q4;
                sum += w1 * yd * (q8[l + 0] as f64);
                sum += w2 * yd * (q8[l + 32] as f64);
                sum += w3 * yd * (q8[l + 64] as f64);
                sum += w4 * yd * (q8[l + 96] as f64);
            }
        }
    }
    sum
}

fn assert_close_f64(got: f32, want: f64, ctx: &str) {
    assert!(got.is_finite(), "{}: got non-finite {}", ctx, got);
    let diff = ((got as f64) - want).abs();
    let tol = 1e-4f64.max(want.abs() * 1e-4);
    assert!(
        diff <= tol,
        "{}: got {} vs want {} (diff {:.6e}, tol {:.6e})",
        ctx,
        got,
        want,
        diff,
        tol
    );
}

/// Packs 4 rows of `T` into a flat byte buffer with arbitrary `row_bytes >= nb * size_of::<T>()`,
/// filling any padding bytes between rows with `poison`.
unsafe fn pack_strided_rows<T: Copy>(rows: [&[T]; 4], row_bytes: usize, poison: u8) -> Vec<u8> {
    let nb = rows[0].len();
    let active_bytes = nb * size_of::<T>();
    assert!(row_bytes >= active_bytes);
    let mut buf = vec![poison; 4 * row_bytes];
    for (r, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), nb);
        std::ptr::copy_nonoverlapping(
            row.as_ptr() as *const u8,
            buf.as_mut_ptr().add(r * row_bytes),
            active_bytes,
        );
    }
    buf
}

#[test]
fn test_struct_layouts_and_f16_conversion() {
    assert_eq!(size_of::<BlockQ8K>(), 292);
    assert_eq!(size_of::<BlockQ4K>(), 144);
    assert_eq!(size_of::<BlockQ5K>(), 176);
    assert_eq!(size_of::<BlockQ6K>(), 210);

    assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    assert_eq!(f16_to_f32(0x3C00), 1.0f32);
    assert_eq!(f16_to_f32(0xBC00), -1.0f32);
    assert_eq!(f16_to_f32(0x7BFF), 65504.0f32);
    assert_eq!(f16_to_f32(0xFBFF), -65504.0f32);
    // Smallest positive subnormal: 2^-24
    assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
    assert_eq!(f16_to_f32(0x8001), -(2.0f32.powi(-24)));
    assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
    assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
    assert!(f16_to_f32(0x7E00).is_nan());
}

#[test]
fn test_q4k_qwen4_shapes() {
    let mut rng = Rng(0xA1B2_C3D4_E5F6_0718);
    for &n in &[256usize, 512, 768, 1024, 2048] {
        let nb = n / QK_K;
        let y = make_q8k_random(&mut rng, nb);
        let rows_vec: Vec<Vec<BlockQ4K>> = (0..4).map(|_| make_q4k_random(&mut rng, nb)).collect();
        let row_bytes = nb * size_of::<BlockQ4K>();
        let w_buf = unsafe {
            pack_strided_rows(
                [&rows_vec[0], &rows_vec[1], &rows_vec[2], &rows_vec[3]],
                row_bytes,
                0xAA,
            )
        };

        let mut out = [f32::NAN; 4];
        unsafe {
            mk12_dot_q4_K_q8_K_x4(
                n as i32,
                out.as_mut_ptr(),
                w_buf.as_ptr() as *const c_void,
                row_bytes,
                y.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            let want = ref_dot_q4_k_f64(&rows_vec[r], &y);
            assert_close_f64(out[r], want, &format!("Q4_K n={} row={}", n, r));
        }
    }
}

#[test]
fn test_q5k_qwen4_shapes() {
    let mut rng = Rng(0xB2C3_D4E5_F607_1829);
    for &n in &[256usize, 512, 768, 1024, 2048] {
        let nb = n / QK_K;
        let y = make_q8k_random(&mut rng, nb);
        let rows_vec: Vec<Vec<BlockQ5K>> = (0..4).map(|_| make_q5k_random(&mut rng, nb)).collect();
        let row_bytes = nb * size_of::<BlockQ5K>();
        let w_buf = unsafe {
            pack_strided_rows(
                [&rows_vec[0], &rows_vec[1], &rows_vec[2], &rows_vec[3]],
                row_bytes,
                0xAA,
            )
        };

        let mut out = [f32::NAN; 4];
        unsafe {
            mk12_dot_q5_K_q8_K_x4(
                n as i32,
                out.as_mut_ptr(),
                w_buf.as_ptr() as *const c_void,
                row_bytes,
                y.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            let want = ref_dot_q5_k_f64(&rows_vec[r], &y);
            assert_close_f64(out[r], want, &format!("Q5_K n={} row={}", n, r));
        }
    }
}

#[test]
fn test_q6k_qwen4_shapes() {
    let mut rng = Rng(0xC3D4_E5F6_0718_293A);
    for &n in &[256usize, 512, 768, 1024, 2048] {
        let nb = n / QK_K;
        let y = make_q8k_random(&mut rng, nb);
        let rows_vec: Vec<Vec<BlockQ6K>> = (0..4).map(|_| make_q6k_random(&mut rng, nb)).collect();
        let row_bytes = nb * size_of::<BlockQ6K>();
        let w_buf = unsafe {
            pack_strided_rows(
                [&rows_vec[0], &rows_vec[1], &rows_vec[2], &rows_vec[3]],
                row_bytes,
                0xAA,
            )
        };

        let mut out = [f32::NAN; 4];
        unsafe {
            mk12_dot_q6_K_q8_K_x4(
                n as i32,
                out.as_mut_ptr(),
                w_buf.as_ptr() as *const c_void,
                row_bytes,
                y.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            let want = ref_dot_q6_k_f64(&rows_vec[r], &y);
            assert_close_f64(out[r], want, &format!("Q6_K n={} row={}", n, r));
        }
    }
}

#[test]
fn test_zero_n_and_all_zero_inputs() {
    let mut rng = Rng(0x0011_2233_4455_6677);
    const NB: usize = 2;
    const N: i32 = (NB * QK_K) as i32;

    let y_rand = make_q8k_random(&mut rng, NB);
    let y_zero = vec![
        BlockQ8K {
            d: 1.75,
            qs: [0i8; QK_K],
            bsums: [0i16; QK_K / 16],
        };
        NB
    ];
    let y_zero_d = vec![
        BlockQ8K {
            d: 0.0,
            qs: [127i8; QK_K],
            bsums: [16 * 127; QK_K / 16],
        };
        NB
    ];

    // n = 0 must write exact 0.0 to all 4 outputs without dereferencing w_base/vy.
    for &(name, f) in &[
        ("Q4_K", mk12_dot_q4_K_q8_K_x4 as unsafe extern "C" fn(i32, *mut f32, *const c_void, usize, *const c_void)),
        ("Q5_K", mk12_dot_q5_K_q8_K_x4),
        ("Q6_K", mk12_dot_q6_K_q8_K_x4),
    ] {
        let mut out = [123.0f32; 4];
        unsafe { f(0, out.as_mut_ptr(), std::ptr::null(), 0, std::ptr::null()) };
        for r in 0..4 {
            assert_eq!(out[r], 0.0, "{} n=0 row {} expected 0.0", name, r);
        }
    }

    // Q4_K zero weights & zero activations
    {
        let w_zero = vec![
            BlockQ4K {
                d: 0,
                dmin: 0,
                scales: [0; 12],
                qs: [0; QK_K / 2],
            };
            4 * NB
        ];
        let w_rand = make_q4k_random(&mut rng, 4 * NB);
        let rb = NB * size_of::<BlockQ4K>();
        let mut out = [99.0f32; 4];

        unsafe {
            mk12_dot_q4_K_q8_K_x4(N, out.as_mut_ptr(), w_zero.as_ptr() as *const c_void, rb, y_rand.as_ptr() as *const c_void);
            assert_eq!(out, [0.0; 4]);

            mk12_dot_q4_K_q8_K_x4(N, out.as_mut_ptr(), w_rand.as_ptr() as *const c_void, rb, y_zero.as_ptr() as *const c_void);
            assert_eq!(out, [0.0; 4]);

            mk12_dot_q4_K_q8_K_x4(N, out.as_mut_ptr(), w_rand.as_ptr() as *const c_void, rb, y_zero_d.as_ptr() as *const c_void);
            assert_eq!(out, [0.0; 4]);
        }
    }

    // Q5_K zero weights & zero activations
    {
        let w_zero = vec![
            BlockQ5K {
                d: 0,
                dmin: 0,
                scales: [0; 12],
                qh: [0; QK_K / 8],
                qs: [0; QK_K / 2],
            };
            4 * NB
        ];
        let w_rand = make_q5k_random(&mut rng, 4 * NB);
        let rb = NB * size_of::<BlockQ5K>();
        let mut out = [99.0f32; 4];

        unsafe {
            mk12_dot_q5_K_q8_K_x4(N, out.as_mut_ptr(), w_zero.as_ptr() as *const c_void, rb, y_rand.as_ptr() as *const c_void);
            assert_eq!(out, [0.0; 4]);

            mk12_dot_q5_K_q8_K_x4(N, out.as_mut_ptr(), w_rand.as_ptr() as *const c_void, rb, y_zero.as_ptr() as *const c_void);
            assert_eq!(out, [0.0; 4]);

            mk12_dot_q5_K_q8_K_x4(N, out.as_mut_ptr(), w_rand.as_ptr() as *const c_void, rb, y_zero_d.as_ptr() as *const c_void);
            assert_eq!(out, [0.0; 4]);
        }
    }

    // Q6_K zero weights & zero activations
    {
        let w_zero = vec![
            BlockQ6K {
                ql: [0; QK_K / 2],
                qh: [0; QK_K / 4],
                scales: [0; QK_K / 16],
                d: 0,
            };
            4 * NB
        ];
        let w_rand = make_q6k_random(&mut rng, 4 * NB);
        let rb = NB * size_of::<BlockQ6K>();
        let mut out = [99.0f32; 4];

        unsafe {
            mk12_dot_q6_K_q8_K_x4(N, out.as_mut_ptr(), w_zero.as_ptr() as *const c_void, rb, y_rand.as_ptr() as *const c_void);
            assert_eq!(out, [0.0; 4]);

            mk12_dot_q6_K_q8_K_x4(N, out.as_mut_ptr(), w_rand.as_ptr() as *const c_void, rb, y_zero.as_ptr() as *const c_void);
            assert_eq!(out, [0.0; 4]);

            mk12_dot_q6_K_q8_K_x4(N, out.as_mut_ptr(), w_rand.as_ptr() as *const c_void, rb, y_zero_d.as_ptr() as *const c_void);
            assert_eq!(out, [0.0; 4]);
        }
    }
}

fn make_extreme_q8k_cases() -> Vec<(&'static str, Vec<BlockQ8K>)> {
    let mut alt_qs = [0i8; QK_K];
    let mut split_qs = [0i8; QK_K];
    for i in 0..QK_K {
        alt_qs[i] = if i % 2 == 0 { 127 } else { -127 };
        split_qs[i] = if (i / 16) % 2 == 0 { 127 } else { -127 };
    }
    let pos127 = [127i8; QK_K];
    let neg127 = [-127i8; QK_K];
    let min128 = [-128i8; QK_K];

    vec![
        (
            "q8k_pos127_posd",
            vec![
                BlockQ8K {
                    d: 0.015625,
                    qs: pos127,
                    bsums: compute_bsums(&pos127),
                };
                2
            ],
        ),
        (
            "q8k_neg127_negd",
            vec![
                BlockQ8K {
                    d: -0.03125,
                    qs: neg127,
                    bsums: compute_bsums(&neg127),
                };
                2
            ],
        ),
        (
            "q8k_alt_pm127",
            vec![
                BlockQ8K {
                    d: 0.0625,
                    qs: alt_qs,
                    bsums: compute_bsums(&alt_qs),
                };
                2
            ],
        ),
        (
            "q8k_split16_pm127",
            vec![
                BlockQ8K {
                    d: -0.025,
                    qs: split_qs,
                    bsums: compute_bsums(&split_qs),
                };
                2
            ],
        ),
        (
            "q8k_min_i8_neg128",
            vec![
                BlockQ8K {
                    d: 0.01,
                    qs: min128,
                    bsums: compute_bsums(&min128),
                };
                2
            ],
        ),
    ]
}

#[test]
fn test_extreme_codes_negative_scales_and_saturating_q8k() {
    let d_neg = Rng::f16_from_small(-0.75);
    let dmin_neg = Rng::f16_from_small(-0.375);
    let d_pos = Rng::f16_from_small(0.5);
    let dmin_pos = Rng::f16_from_small(0.25);

    let patterns: [(&str, u8, u8, u16, u16); 4] = [
        ("all_00_neg_scales", 0x00, 0x00, d_neg, dmin_neg),
        ("all_FF_neg_scales", 0xFF, 0xFF, d_neg, dmin_neg),
        ("alt_55_mixed_scales", 0x55, 0x55, d_neg, dmin_pos),
        ("alt_AA_mixed_scales", 0xAA, 0xAA, d_pos, dmin_neg),
    ];

    for (y_name, y) in make_extreme_q8k_cases() {
        let nb = y.len();
        let n = (nb * QK_K) as i32;

        // 1. Q4_K (4 rows correspond to the 4 extreme patterns)
        {
            let rows: Vec<Vec<BlockQ4K>> = patterns
                .iter()
                .map(|&(_, sc_pat, q_pat, d, dmin)| {
                    vec![
                        BlockQ4K {
                            d,
                            dmin,
                            scales: [sc_pat; 12],
                            qs: [q_pat; QK_K / 2],
                        };
                        nb
                    ]
                })
                .collect();
            let rb = nb * size_of::<BlockQ4K>();
            let w = unsafe { pack_strided_rows([&rows[0], &rows[1], &rows[2], &rows[3]], rb, 0xCC) };
            let mut out = [f32::NAN; 4];
            unsafe {
                mk12_dot_q4_K_q8_K_x4(n, out.as_mut_ptr(), w.as_ptr() as *const c_void, rb, y.as_ptr() as *const c_void);
            }
            for r in 0..4 {
                let want = ref_dot_q4_k_f64(&rows[r], &y);
                assert_close_f64(out[r], want, &format!("Q4_K extreme {} {}", patterns[r].0, y_name));
            }
        }

        // 2. Q5_K
        {
            let rows: Vec<Vec<BlockQ5K>> = patterns
                .iter()
                .map(|&(_, sc_pat, q_pat, d, dmin)| {
                    vec![
                        BlockQ5K {
                            d,
                            dmin,
                            scales: [sc_pat; 12],
                            qh: [q_pat; QK_K / 8],
                            qs: [q_pat; QK_K / 2],
                        };
                        nb
                    ]
                })
                .collect();
            let rb = nb * size_of::<BlockQ5K>();
            let w = unsafe { pack_strided_rows([&rows[0], &rows[1], &rows[2], &rows[3]], rb, 0xCC) };
            let mut out = [f32::NAN; 4];
            unsafe {
                mk12_dot_q5_K_q8_K_x4(n, out.as_mut_ptr(), w.as_ptr() as *const c_void, rb, y.as_ptr() as *const c_void);
            }
            for r in 0..4 {
                let want = ref_dot_q5_k_f64(&rows[r], &y);
                assert_close_f64(out[r], want, &format!("Q5_K extreme {} {}", patterns[r].0, y_name));
            }
        }

        // 3. Q6_K (including scales = -128, +127, -1, 0x55)
        {
            let q6_scales: [i8; 4] = [-128, -1, 0x55, 127];
            let rows: Vec<Vec<BlockQ6K>> = patterns
                .iter()
                .enumerate()
                .map(|(r, &(_, _, q_pat, d, _))| {
                    vec![
                        BlockQ6K {
                            ql: [q_pat; QK_K / 2],
                            qh: [q_pat; QK_K / 4],
                            scales: [q6_scales[r]; QK_K / 16],
                            d,
                        };
                        nb
                    ]
                })
                .collect();
            let rb = nb * size_of::<BlockQ6K>();
            let w = unsafe { pack_strided_rows([&rows[0], &rows[1], &rows[2], &rows[3]], rb, 0xCC) };
            let mut out = [f32::NAN; 4];
            unsafe {
                mk12_dot_q6_K_q8_K_x4(n, out.as_mut_ptr(), w.as_ptr() as *const c_void, rb, y.as_ptr() as *const c_void);
            }
            for r in 0..4 {
                let want = ref_dot_q6_k_f64(&rows[r], &y);
                assert_close_f64(out[r], want, &format!("Q6_K extreme {} {}", patterns[r].0, y_name));
            }
        }
    }
}

#[test]
fn test_non_contiguous_row_bytes_stride() {
    let mut rng = Rng(0xDEAD_1234_5678_9ABC);
    // Test multiple padding amounts including odd byte padding (not multiples of block size or 32)
    let paddings = [19usize, 64, 256];

    for &n in &[256usize, 1024] {
        let nb = n / QK_K;
        let y = make_q8k_random(&mut rng, nb);

        // Q4_K
        {
            let rows: Vec<Vec<BlockQ4K>> = (0..4).map(|_| make_q4k_random(&mut rng, nb)).collect();
            let base_rb = nb * size_of::<BlockQ4K>();
            let w_contig = unsafe { pack_strided_rows([&rows[0], &rows[1], &rows[2], &rows[3]], base_rb, 0x00) };
            let mut out_contig = [0.0f32; 4];
            unsafe {
                mk12_dot_q4_K_q8_K_x4(n as i32, out_contig.as_mut_ptr(), w_contig.as_ptr() as *const c_void, base_rb, y.as_ptr() as *const c_void);
            }
            for &pad in &paddings {
                let rb = base_rb + pad;
                let w = unsafe { pack_strided_rows([&rows[0], &rows[1], &rows[2], &rows[3]], rb, 0xFF) };
                let mut out = [0.0f32; 4];
                unsafe {
                    mk12_dot_q4_K_q8_K_x4(n as i32, out.as_mut_ptr(), w.as_ptr() as *const c_void, rb, y.as_ptr() as *const c_void);
                }
                for r in 0..4 {
                    assert_eq!(out[r].to_bits(), out_contig[r].to_bits(), "Q4_K stride pad={} n={} r={} bit mismatch vs contiguous", pad, n, r);
                    assert_close_f64(out[r], ref_dot_q4_k_f64(&rows[r], &y), &format!("Q4_K stride pad={} n={} r={}", pad, n, r));
                }
            }
        }

        // Q5_K
        {
            let rows: Vec<Vec<BlockQ5K>> = (0..4).map(|_| make_q5k_random(&mut rng, nb)).collect();
            let base_rb = nb * size_of::<BlockQ5K>();
            let w_contig = unsafe { pack_strided_rows([&rows[0], &rows[1], &rows[2], &rows[3]], base_rb, 0x00) };
            let mut out_contig = [0.0f32; 4];
            unsafe {
                mk12_dot_q5_K_q8_K_x4(n as i32, out_contig.as_mut_ptr(), w_contig.as_ptr() as *const c_void, base_rb, y.as_ptr() as *const c_void);
            }
            for &pad in &paddings {
                let rb = base_rb + pad;
                let w = unsafe { pack_strided_rows([&rows[0], &rows[1], &rows[2], &rows[3]], rb, 0xFF) };
                let mut out = [0.0f32; 4];
                unsafe {
                    mk12_dot_q5_K_q8_K_x4(n as i32, out.as_mut_ptr(), w.as_ptr() as *const c_void, rb, y.as_ptr() as *const c_void);
                }
                for r in 0..4 {
                    assert_eq!(out[r].to_bits(), out_contig[r].to_bits(), "Q5_K stride pad={} n={} r={} bit mismatch vs contiguous", pad, n, r);
                    assert_close_f64(out[r], ref_dot_q5_k_f64(&rows[r], &y), &format!("Q5_K stride pad={} n={} r={}", pad, n, r));
                }
            }
        }

        // Q6_K
        {
            let rows: Vec<Vec<BlockQ6K>> = (0..4).map(|_| make_q6k_random(&mut rng, nb)).collect();
            let base_rb = nb * size_of::<BlockQ6K>();
            let w_contig = unsafe { pack_strided_rows([&rows[0], &rows[1], &rows[2], &rows[3]], base_rb, 0x00) };
            let mut out_contig = [0.0f32; 4];
            unsafe {
                mk12_dot_q6_K_q8_K_x4(n as i32, out_contig.as_mut_ptr(), w_contig.as_ptr() as *const c_void, base_rb, y.as_ptr() as *const c_void);
            }
            for &pad in &paddings {
                let rb = base_rb + pad;
                let w = unsafe { pack_strided_rows([&rows[0], &rows[1], &rows[2], &rows[3]], rb, 0xFF) };
                let mut out = [0.0f32; 4];
                unsafe {
                    mk12_dot_q6_K_q8_K_x4(n as i32, out.as_mut_ptr(), w.as_ptr() as *const c_void, rb, y.as_ptr() as *const c_void);
                }
                for r in 0..4 {
                    assert_eq!(out[r].to_bits(), out_contig[r].to_bits(), "Q6_K stride pad={} n={} r={} bit mismatch vs contiguous", pad, n, r);
                    assert_close_f64(out[r], ref_dot_q6_k_f64(&rows[r], &y), &format!("Q6_K stride pad={} n={} r={}", pad, n, r));
                }
            }
        }
    }
}

#[test]
fn test_row_isolation_and_output_bounds() {
    let mut rng = Rng(0xCAFE_BABE_1357_2468);
    const SENTINEL_PRE: u32 = 0xDEAD_C0DE;
    const SENTINEL_POST: u32 = 0xBEEF_F00D;

    for &(n, pad) in &[(256usize, 0usize), (1024usize, 73usize)] {
        let nb = n / QK_K;
        let y = make_q8k_random(&mut rng, nb);

        // Q4_K row isolation
        {
            let base_rows: Vec<Vec<BlockQ4K>> = (0..4).map(|_| make_q4k_random(&mut rng, nb)).collect();
            let mut_row_data = make_q4k_random(&mut rng, nb);
            let rb = nb * size_of::<BlockQ4K>() + pad;
            let w_base = unsafe {
                pack_strided_rows([&base_rows[0], &base_rows[1], &base_rows[2], &base_rows[3]], rb, 0xA5)
            };
            let mut base_out = [f32::from_bits(SENTINEL_PRE), 0.0, 0.0, 0.0, 0.0, f32::from_bits(SENTINEL_POST)];
            unsafe {
                mk12_dot_q4_K_q8_K_x4(
                    n as i32,
                    base_out[1..5].as_mut_ptr(),
                    w_base.as_ptr() as *const c_void,
                    rb,
                    y.as_ptr() as *const c_void,
                );
            }
            assert_eq!(base_out[0].to_bits(), SENTINEL_PRE);
            assert_eq!(base_out[5].to_bits(), SENTINEL_POST);

            for target_r in 0..4 {
                let mut mod_rows = base_rows.clone();
                mod_rows[target_r] = mut_row_data.clone();
                let w_mod = unsafe {
                    pack_strided_rows([&mod_rows[0], &mod_rows[1], &mod_rows[2], &mod_rows[3]], rb, 0x5A)
                };
                let mut mod_out = [f32::from_bits(SENTINEL_PRE), 0.0, 0.0, 0.0, 0.0, f32::from_bits(SENTINEL_POST)];
                unsafe {
                    mk12_dot_q4_K_q8_K_x4(
                        n as i32,
                        mod_out[1..5].as_mut_ptr(),
                        w_mod.as_ptr() as *const c_void,
                        rb,
                        y.as_ptr() as *const c_void,
                    );
                }
                assert_eq!(mod_out[0].to_bits(), SENTINEL_PRE);
                assert_eq!(mod_out[5].to_bits(), SENTINEL_POST);
                for r in 0..4 {
                    if r == target_r {
                        assert_ne!(
                            mod_out[1 + r].to_bits(),
                            base_out[1 + r].to_bits(),
                            "Q4_K mutated row {} did not change output",
                            r
                        );
                        assert_close_f64(mod_out[1 + r], ref_dot_q4_k_f64(&mod_rows[r], &y), "Q4_K isolation mutated");
                    } else {
                        assert_eq!(
                            mod_out[1 + r].to_bits(),
                            base_out[1 + r].to_bits(),
                            "Q4_K row {} leaked into row {} (n={}, pad={})",
                            target_r,
                            r,
                            n,
                            pad
                        );
                    }
                }
            }
        }

        // Q5_K row isolation
        {
            let base_rows: Vec<Vec<BlockQ5K>> = (0..4).map(|_| make_q5k_random(&mut rng, nb)).collect();
            let mut_row_data = make_q5k_random(&mut rng, nb);
            let rb = nb * size_of::<BlockQ5K>() + pad;
            let w_base = unsafe {
                pack_strided_rows([&base_rows[0], &base_rows[1], &base_rows[2], &base_rows[3]], rb, 0xA5)
            };
            let mut base_out = [f32::from_bits(SENTINEL_PRE), 0.0, 0.0, 0.0, 0.0, f32::from_bits(SENTINEL_POST)];
            unsafe {
                mk12_dot_q5_K_q8_K_x4(
                    n as i32,
                    base_out[1..5].as_mut_ptr(),
                    w_base.as_ptr() as *const c_void,
                    rb,
                    y.as_ptr() as *const c_void,
                );
            }
            assert_eq!(base_out[0].to_bits(), SENTINEL_PRE);
            assert_eq!(base_out[5].to_bits(), SENTINEL_POST);

            for target_r in 0..4 {
                let mut mod_rows = base_rows.clone();
                mod_rows[target_r] = mut_row_data.clone();
                let w_mod = unsafe {
                    pack_strided_rows([&mod_rows[0], &mod_rows[1], &mod_rows[2], &mod_rows[3]], rb, 0x5A)
                };
                let mut mod_out = [f32::from_bits(SENTINEL_PRE), 0.0, 0.0, 0.0, 0.0, f32::from_bits(SENTINEL_POST)];
                unsafe {
                    mk12_dot_q5_K_q8_K_x4(
                        n as i32,
                        mod_out[1..5].as_mut_ptr(),
                        w_mod.as_ptr() as *const c_void,
                        rb,
                        y.as_ptr() as *const c_void,
                    );
                }
                assert_eq!(mod_out[0].to_bits(), SENTINEL_PRE);
                assert_eq!(mod_out[5].to_bits(), SENTINEL_POST);
                for r in 0..4 {
                    if r == target_r {
                        assert_ne!(
                            mod_out[1 + r].to_bits(),
                            base_out[1 + r].to_bits(),
                            "Q5_K mutated row {} did not change output",
                            r
                        );
                        assert_close_f64(mod_out[1 + r], ref_dot_q5_k_f64(&mod_rows[r], &y), "Q5_K isolation mutated");
                    } else {
                        assert_eq!(
                            mod_out[1 + r].to_bits(),
                            base_out[1 + r].to_bits(),
                            "Q5_K row {} leaked into row {} (n={}, pad={})",
                            target_r,
                            r,
                            n,
                            pad
                        );
                    }
                }
            }
        }

        // Q6_K row isolation
        {
            let base_rows: Vec<Vec<BlockQ6K>> = (0..4).map(|_| make_q6k_random(&mut rng, nb)).collect();
            let mut_row_data = make_q6k_random(&mut rng, nb);
            let rb = nb * size_of::<BlockQ6K>() + pad;
            let w_base = unsafe {
                pack_strided_rows([&base_rows[0], &base_rows[1], &base_rows[2], &base_rows[3]], rb, 0xA5)
            };
            let mut base_out = [f32::from_bits(SENTINEL_PRE), 0.0, 0.0, 0.0, 0.0, f32::from_bits(SENTINEL_POST)];
            unsafe {
                mk12_dot_q6_K_q8_K_x4(
                    n as i32,
                    base_out[1..5].as_mut_ptr(),
                    w_base.as_ptr() as *const c_void,
                    rb,
                    y.as_ptr() as *const c_void,
                );
            }
            assert_eq!(base_out[0].to_bits(), SENTINEL_PRE);
            assert_eq!(base_out[5].to_bits(), SENTINEL_POST);

            for target_r in 0..4 {
                let mut mod_rows = base_rows.clone();
                mod_rows[target_r] = mut_row_data.clone();
                let w_mod = unsafe {
                    pack_strided_rows([&mod_rows[0], &mod_rows[1], &mod_rows[2], &mod_rows[3]], rb, 0x5A)
                };
                let mut mod_out = [f32::from_bits(SENTINEL_PRE), 0.0, 0.0, 0.0, 0.0, f32::from_bits(SENTINEL_POST)];
                unsafe {
                    mk12_dot_q6_K_q8_K_x4(
                        n as i32,
                        mod_out[1..5].as_mut_ptr(),
                        w_mod.as_ptr() as *const c_void,
                        rb,
                        y.as_ptr() as *const c_void,
                    );
                }
                assert_eq!(mod_out[0].to_bits(), SENTINEL_PRE);
                assert_eq!(mod_out[5].to_bits(), SENTINEL_POST);
                for r in 0..4 {
                    if r == target_r {
                        assert_ne!(
                            mod_out[1 + r].to_bits(),
                            base_out[1 + r].to_bits(),
                            "Q6_K mutated row {} did not change output",
                            r
                        );
                        assert_close_f64(mod_out[1 + r], ref_dot_q6_k_f64(&mod_rows[r], &y), "Q6_K isolation mutated");
                    } else {
                        assert_eq!(
                            mod_out[1 + r].to_bits(),
                            base_out[1 + r].to_bits(),
                            "Q6_K row {} leaked into row {} (n={}, pad={})",
                            target_r,
                            r,
                            n,
                            pad
                        );
                    }
                }
            }
        }
    }
}
