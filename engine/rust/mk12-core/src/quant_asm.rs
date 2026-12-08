//! Zen 3 (AMD Ryzen 9 5900X) AVX2 + FMA3 + F16C + Inline x86-64 ASM 4-row quant kernels.
//!
//! Specifically targets Qwen4-35B-A3B 4-bit tiers (UD-Q4_K_XL and UD-IQ4_XS):
//!   - Q4_K  x Q8_K (4-row shared activation)
//!   - Q5_K  x Q8_K (NEW 4-row shared activation; upstream fell back to 1-row)
//!   - Q6_K  x Q8_K (NEW 4-row shared activation; upstream fell back to 1-row)
//!   - IQ4_XS x Q8_K (4-row shared activation, unsigned |LUT| + sign trick)
//!   - IQ4_NL x Q8_0 (NEW 4-row shared activation; upstream fell back to 1-row)
//!   - Q8_0  x Q8_0 (4-row shared activation with inline x86-64 AVX2/FMA3 ASM core)
//!   - Vectorized 8-wide AVX2/FMA3 SwiGLU + clamp (replaces scalar libm expf in CPU MoE)

#![allow(clippy::too_many_arguments)]

use core::arch::asm;
use core::arch::x86_64::*;

pub const QK8_0: usize = 32;
pub const QK4_NL: usize = 32;
pub const QK_K: usize = 256;

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; QK8_0],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockQ4K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qs: [u8; QK_K / 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockQ5K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qh: [u8; QK_K / 8],
    pub qs: [u8; QK_K / 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockQ6K {
    pub ql: [u8; QK_K / 2],
    pub qh: [u8; QK_K / 4],
    pub scales: [i8; QK_K / 16],
    pub d: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockIQ4NL {
    pub d: u16,
    pub qs: [u8; QK4_NL / 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockIQ4XS {
    pub d: u16,
    pub scales_h: u16,
    pub scales_l: [u8; QK_K / 64],
    pub qs: [u8; QK_K / 2],
}

const _: () = {
    assert!(core::mem::size_of::<BlockQ8_0>() == 34);
    assert!(core::mem::size_of::<BlockQ8K>() == 292);
    assert!(core::mem::size_of::<BlockQ4K>() == 144);
    assert!(core::mem::size_of::<BlockQ5K>() == 176);
    assert!(core::mem::size_of::<BlockQ6K>() == 210);
    assert!(core::mem::size_of::<BlockIQ4NL>() == 18);
    assert!(core::mem::size_of::<BlockIQ4XS>() == 136);
};

/// Signed kvalues_iq4nl codebook (exact match to strata-quant-common.h).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Unsigned |kvalues_iq4nl[k]| LUT: bit 3 == 0 means negative (indices 0..7), bit 3 == 1 means positive (indices 8..15).
const KABS_IQ4NL: [u8; 16] = [
    127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[repr(align(32))]
struct Align32<const N: usize>([u8; N]);

static K_SHUFFLE_K4: Align32<256> = Align32([
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
    4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
    6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
    8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
    12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
    14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
]);

static K_SHUFFLE_Q6K: Align32<128> = Align32([
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
    8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
    10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
    12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
    14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
]);

/// Direct x86-64 `prefetcht0` into L1 cache.
#[inline(always)]
pub unsafe fn asm_prefetch_t0(ptr: *const u8) {
    asm!(
        "prefetcht0 [{p}]",
        p = in(reg) ptr,
        options(nostack, preserves_flags, readonly)
    );
}

/// Hardware F16C `vcvtph2ps` conversion from IEEE 754 binary16 bits to f32 (single Zen 3 micro-op).
#[inline(always)]
pub unsafe fn asm_f16_to_f32(h: u16) -> f32 {
    let out: f32;
    asm!(
        "vmovd {tmp:x}, {h:e}",
        "vcvtph2ps {out:x}, {tmp:x}",
        h = in(reg) (h as u32),
        tmp = out(xmm_reg) _,
        out = out(xmm_reg) out,
        options(pure, nomem, nostack, preserves_flags)
    );
    out
}

/// Inline x86-64 AVX2/FMA3 assembly kernel for a single 32-byte signed int8 dot-product block:
/// `acc += scale * cvtepi32_ps(madd_epi16(ones, maddubs_epi16(|qx|, sign(qy, qx))))`
/// Keeps `qy` and `ones` resident in YMM registers across all 4 rows with zero spills.
#[inline(always)]
unsafe fn asm_q8_0_block_accum(
    qx_ptr: *const i8,
    qy: __m256i,
    ones: __m256i,
    scale: f32,
    mut acc: __m256,
) -> __m256 {
    asm!(
        "vmovdqu {qx}, [{qx_ptr}]",
        "vpsignb {ax}, {qx}, {qx}",
        "vpsignb {sy}, {qy}, {qx}",
        "vpmaddubsw {p16}, {ax}, {sy}",
        "vpmaddwd {p32}, {p16}, {ones}",
        "vcvtdq2ps {pf}, {p32}",
        "vbroadcastss {sc}, {scale}",
        "vfmadd231ps {acc}, {sc}, {pf}",
        qx_ptr = in(reg) qx_ptr,
        qy = in(ymm_reg) qy,
        ones = in(ymm_reg) ones,
        scale = in(xmm_reg) scale,
        qx = out(ymm_reg) _,
        ax = out(ymm_reg) _,
        sy = out(ymm_reg) _,
        p16 = out(ymm_reg) _,
        p32 = out(ymm_reg) _,
        pf = out(ymm_reg) _,
        sc = out(ymm_reg) _,
        acc = inout(ymm_reg) acc,
        options(nostack, preserves_flags, readonly)
    );
    acc
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps_8(x: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(x, 1);
    let lo = _mm256_castps256_ps128(x);
    let r = _mm_add_ps(hi, lo);
    let r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    let r = _mm_add_ss(r, _mm_movehdup_ps(r));
    _mm_cvtss_f32(r)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps_4(x: __m128) -> f32 {
    let r = _mm_add_ps(x, _mm_movehl_ps(x, x));
    let r = _mm_add_ss(r, _mm_movehdup_ps(r));
    _mm_cvtss_f32(r)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mm256_set_m128i(hi: __m128i, lo: __m128i) -> __m256i {
    _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn scale_shuffle_k4(i: usize) -> __m256i {
    _mm256_load_si256((K_SHUFFLE_K4.0.as_ptr() as *const __m256i).add(i))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn scale_shuffle_q6k(i: usize) -> __m128i {
    _mm_load_si128((K_SHUFFLE_Q6K.0.as_ptr() as *const __m128i).add(i))
}

#[inline(always)]
fn unpack_k4_scales(scales: &[u8; 12]) -> [u32; 4] {
    const KMASK1: u32 = 0x3f3f_3f3f;
    const KMASK2: u32 = 0x0f0f_0f0f;
    const KMASK3: u32 = 0x0303_0303;
    let w0 = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
    let w1 = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
    let w2 = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);
    let u3 = ((w2 >> 4) & KMASK2) | (((w1 >> 6) & KMASK3) << 4);
    let u2 = w1 & KMASK1;
    let u1 = (w2 & KMASK2) | (((w0 >> 6) & KMASK3) << 4);
    let u0 = w0 & KMASK1;
    [u0, u1, u2, u3]
}

// ============================================================================
// 1. Q4_K x Q8_K (4-row shared activation, Zen 3 AVX2/FMA3/F16C)
// ============================================================================
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q4_k_q8_k_x4(
    n: i32,
    out: *mut f32,
    w_base: *const u8,
    row_bytes: usize,
    vy: *const u8,
) {
    let nb = (n.max(0) as usize) / QK_K;
    let rows = [
        w_base as *const BlockQ4K,
        w_base.add(row_bytes) as *const BlockQ4K,
        w_base.add(2 * row_bytes) as *const BlockQ4K,
        w_base.add(3 * row_bytes) as *const BlockQ4K,
    ];
    let y = vy as *const BlockQ8K;

    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut acc_m = [_mm_setzero_ps(); 4];

    for i in 0..nb {
        if i + 2 < nb {
            for r in 0..4 {
                let p = rows[r].add(i + 2) as *const u8;
                asm_prefetch_t0(p);
                asm_prefetch_t0(p.add(64));
            }
        }
        let by = &*y.add(i);
        let yd = by.d;
        let q8sums = _mm256_loadu_si256(core::ptr::addr_of!(by.bsums) as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8sums, 0),
            _mm256_extracti128_si256(q8sums, 1),
        );
        let q8p = by.qs.as_ptr() as *const __m256i;
        let q8v = [
            _mm256_loadu_si256(q8p.add(0)),
            _mm256_loadu_si256(q8p.add(1)),
            _mm256_loadu_si256(q8p.add(2)),
            _mm256_loadu_si256(q8p.add(3)),
            _mm256_loadu_si256(q8p.add(4)),
            _mm256_loadu_si256(q8p.add(5)),
            _mm256_loadu_si256(q8p.add(6)),
            _mm256_loadu_si256(q8p.add(7)),
        ];

        for r in 0..4 {
            let bx = &*rows[r].add(i);
            let d = yd * asm_f16_to_f32(bx.d);
            let dmin = -yd * asm_f16_to_f32(bx.dmin);
            let u = unpack_k4_scales(&bx.scales);

            let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
                u[3] as i32,
                u[2] as i32,
                u[1] as i32,
                u[0] as i32,
            ));
            let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
            acc_m[r] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[r]);

            let sc128 = _mm256_castsi256_si128(mins_and_scales);
            let scales = mm256_set_m128i(sc128, sc128);
            let mut sumi0 = _mm256_setzero_si256();
            let mut sumi1 = _mm256_setzero_si256();
            let q4p = bx.qs.as_ptr() as *const __m256i;

            for j in 0..4 {
                let scale_l = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j));
                let scale_h = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 1));
                let q4bits = _mm256_loadu_si256(q4p.add(j));
                let q4l = _mm256_and_si256(q4bits, m4);
                let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
                let p0 = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8v[2 * j]));
                let p1 = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8v[2 * j + 1]));
                sumi0 = _mm256_add_epi32(sumi0, p0);
                sumi1 = _mm256_add_epi32(sumi1, p1);
            }
            acc[r] = _mm256_fmadd_ps(
                _mm256_set1_ps(d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi0, sumi1)),
                acc[r],
            );
        }
    }

    for r in 0..4 {
        *out.add(r) = hsum_ps_8(acc[r]) + hsum_ps_4(acc_m[r]);
    }
}

// ============================================================================
// 2. Q5_K x Q8_K (BRAND NEW 4-row shared activation, Zen 3 AVX2/FMA3/F16C)
// ============================================================================
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q5_k_q8_k_x4(
    n: i32,
    out: *mut f32,
    w_base: *const u8,
    row_bytes: usize,
    vy: *const u8,
) {
    let nb = (n.max(0) as usize) / QK_K;
    let rows = [
        w_base as *const BlockQ5K,
        w_base.add(row_bytes) as *const BlockQ5K,
        w_base.add(2 * row_bytes) as *const BlockQ5K,
        w_base.add(3 * row_bytes) as *const BlockQ5K,
    ];
    let y = vy as *const BlockQ8K;

    let m4 = _mm256_set1_epi8(0x0F);
    let m16 = _mm256_set1_epi8(16);
    let mzero = _mm_setzero_si128();
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut summs = [0.0f32; 4];

    for i in 0..nb {
        if i + 2 < nb {
            for r in 0..4 {
                let p = rows[r].add(i + 2) as *const u8;
                asm_prefetch_t0(p);
                asm_prefetch_t0(p.add(64));
                asm_prefetch_t0(p.add(128));
            }
        }
        let by = &*y.add(i);
        let yd = by.d;
        let q8sums = _mm256_loadu_si256(core::ptr::addr_of!(by.bsums) as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8sums, 0),
            _mm256_extracti128_si256(q8sums, 1),
        );
        let q8p = by.qs.as_ptr() as *const __m256i;
        let q8v = [
            _mm256_loadu_si256(q8p.add(0)),
            _mm256_loadu_si256(q8p.add(1)),
            _mm256_loadu_si256(q8p.add(2)),
            _mm256_loadu_si256(q8p.add(3)),
            _mm256_loadu_si256(q8p.add(4)),
            _mm256_loadu_si256(q8p.add(5)),
            _mm256_loadu_si256(q8p.add(6)),
            _mm256_loadu_si256(q8p.add(7)),
        ];

        for r in 0..4 {
            let bx = &*rows[r].add(i);
            let d = yd * asm_f16_to_f32(bx.d);
            let dmin = -yd * asm_f16_to_f32(bx.dmin);
            let u = unpack_k4_scales(&bx.scales);

            let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
                u[3] as i32,
                u[2] as i32,
                u[1] as i32,
                u[0] as i32,
            ));
            let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
            let hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[r] += dmin * (_mm_cvtsi128_si32(hsum) as f32);

            let sc128 = _mm256_castsi256_si128(mins_and_scales);
            let scales = mm256_set_m128i(sc128, sc128);
            let hbits = _mm256_loadu_si256(bx.qh.as_ptr() as *const __m256i);
            let q5p = bx.qs.as_ptr() as *const __m256i;

            let mut sumi0 = _mm256_setzero_si256();
            let mut sumi1 = _mm256_setzero_si256();

            macro_rules! q5k_step {
                ($j:expr, $qh0:expr, $qh1:expr) => {{
                    let scale_0 = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * $j));
                    let scale_1 = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * $j + 1));
                    let q5bits = _mm256_loadu_si256(q5p.add($j));
                    let q5_0 = _mm256_or_si256(_mm256_and_si256(q5bits, m4), $qh0);
                    let q5_1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4), $qh1);
                    sumi0 = _mm256_add_epi32(
                        sumi0,
                        _mm256_madd_epi16(scale_0, _mm256_maddubs_epi16(q5_0, q8v[2 * $j])),
                    );
                    sumi1 = _mm256_add_epi32(
                        sumi1,
                        _mm256_madd_epi16(scale_1, _mm256_maddubs_epi16(q5_1, q8v[2 * $j + 1])),
                    );
                }};
            }

            q5k_step!(
                0,
                _mm256_and_si256(_mm256_slli_epi16(hbits, 4), m16),
                _mm256_and_si256(_mm256_slli_epi16(hbits, 3), m16)
            );
            q5k_step!(
                1,
                _mm256_and_si256(_mm256_slli_epi16(hbits, 2), m16),
                _mm256_and_si256(_mm256_slli_epi16(hbits, 1), m16)
            );
            q5k_step!(
                2,
                _mm256_and_si256(hbits, m16),
                _mm256_and_si256(_mm256_srli_epi16(hbits, 1), m16)
            );
            q5k_step!(
                3,
                _mm256_and_si256(_mm256_srli_epi16(hbits, 2), m16),
                _mm256_and_si256(_mm256_srli_epi16(hbits, 3), m16)
            );

            acc[r] = _mm256_fmadd_ps(
                _mm256_set1_ps(d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi0, sumi1)),
                acc[r],
            );
        }
    }

    for r in 0..4 {
        *out.add(r) = hsum_ps_8(acc[r]) + summs[r];
    }
}

// ============================================================================
// 3. Q6_K x Q8_K (BRAND NEW 4-row shared activation, Zen 3 AVX2/FMA3/F16C)
// ============================================================================
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q6_k_q8_k_x4(
    n: i32,
    out: *mut f32,
    w_base: *const u8,
    row_bytes: usize,
    vy: *const u8,
) {
    let nb = (n.max(0) as usize) / QK_K;
    let rows = [
        w_base as *const BlockQ6K,
        w_base.add(row_bytes) as *const BlockQ6K,
        w_base.add(2 * row_bytes) as *const BlockQ6K,
        w_base.add(3 * row_bytes) as *const BlockQ6K,
    ];
    let y = vy as *const BlockQ8K;

    let m3 = _mm256_set1_epi8(3);
    let m12 = _mm256_set1_epi8(12);
    let m48 = _mm256_set1_epi8(48);
    let m192 = _mm256_set1_epi8(-64);
    let m15 = _mm256_set1_epi8(15);

    let mut acc = [_mm256_setzero_ps(); 4];

    for i in 0..nb {
        if i + 2 < nb {
            for r in 0..4 {
                let p = rows[r].add(i + 2) as *const u8;
                asm_prefetch_t0(p);
                asm_prefetch_t0(p.add(64));
                asm_prefetch_t0(p.add(128));
            }
        }
        let by = &*y.add(i);
        let yd = by.d;
        let q8sums = _mm256_loadu_si256(core::ptr::addr_of!(by.bsums) as *const __m256i);
        let q8p = by.qs.as_ptr() as *const __m256i;
        let q8v = [
            _mm256_loadu_si256(q8p.add(0)),
            _mm256_loadu_si256(q8p.add(1)),
            _mm256_loadu_si256(q8p.add(2)),
            _mm256_loadu_si256(q8p.add(3)),
            _mm256_loadu_si256(q8p.add(4)),
            _mm256_loadu_si256(q8p.add(5)),
            _mm256_loadu_si256(q8p.add(6)),
            _mm256_loadu_si256(q8p.add(7)),
        ];

        for r in 0..4 {
            let bx = &*rows[r].add(i);
            let d = yd * asm_f16_to_f32(bx.d);
            let scales = _mm_loadu_si128(bx.scales.as_ptr() as *const __m128i);
            let scales_16 = _mm256_cvtepi8_epi16(scales);
            let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

            let mut sumi0 = _mm256_setzero_si256();
            let mut sumi1 = _mm256_setzero_si256();
            let mut qlp = bx.ql.as_ptr() as *const __m256i;
            let mut qhp = bx.qh.as_ptr() as *const __m256i;

            for j in 0..2 {
                let q4bits1 = _mm256_loadu_si256(qlp);
                let q4bits2 = _mm256_loadu_si256(qlp.add(1));
                qlp = qlp.add(2);
                let q4bits_h = _mm256_loadu_si256(qhp);
                qhp = qhp.add(1);

                let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4);
                let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m12), 2);
                let q4h_2 = _mm256_and_si256(q4bits_h, m48);
                let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bits_h, m192), 2);

                let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
                let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
                let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
                let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

                let base = j * 4;
                let p16_0 = _mm256_maddubs_epi16(q4_0, q8v[base + 0]);
                let p16_1 = _mm256_maddubs_epi16(q4_1, q8v[base + 1]);
                let p16_2 = _mm256_maddubs_epi16(q4_2, q8v[base + 2]);
                let p16_3 = _mm256_maddubs_epi16(q4_3, q8v[base + 3]);

                let sc0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6k(base + 0)));
                let sc1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6k(base + 1)));
                let sc2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6k(base + 2)));
                let sc3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6k(base + 3)));

                sumi0 = _mm256_add_epi32(
                    sumi0,
                    _mm256_add_epi32(_mm256_madd_epi16(sc0, p16_0), _mm256_madd_epi16(sc1, p16_1)),
                );
                sumi1 = _mm256_add_epi32(
                    sumi1,
                    _mm256_add_epi32(_mm256_madd_epi16(sc2, p16_2), _mm256_madd_epi16(sc3, p16_3)),
                );
            }

            let sumi = _mm256_sub_epi32(_mm256_add_epi32(sumi0, sumi1), q8sclsub);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[r]);
        }
    }

    for r in 0..4 {
        *out.add(r) = hsum_ps_8(acc[r]);
    }
}

// ============================================================================
// 4. IQ4_XS x Q8_K (4-row shared activation, Zen 3 AVX2/FMA3/F16C)
// ============================================================================
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq4_xs_q8_k_x4(
    n: i32,
    out: *mut f32,
    w_base: *const u8,
    row_bytes: usize,
    vy: *const u8,
) {
    let nb = (n.max(0) as usize) / QK_K;
    let rows = [
        w_base as *const BlockIQ4XS,
        w_base.add(row_bytes) as *const BlockIQ4XS,
        w_base.add(2 * row_bytes) as *const BlockIQ4XS,
        w_base.add(3 * row_bytes) as *const BlockIQ4XS,
    ];
    let y = vy as *const BlockQ8K;

    let abs256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(KABS_IQ4NL.as_ptr() as *const __m128i));
    let m4b = _mm256_set1_epi8(0x0F);
    let bit3 = _mm256_set1_epi8(0x08);
    let mut accum = [_mm256_setzero_ps(); 4];

    for ibl in 0..nb {
        if ibl + 2 < nb {
            for r in 0..4 {
                let p = rows[r].add(ibl + 2) as *const u8;
                asm_prefetch_t0(p);
                asm_prefetch_t0(p.add(64));
            }
        }
        let by = &*y.add(ibl);
        let yd = by.d;
        let q8p = by.qs.as_ptr() as *const __m256i;
        let q8v = [
            _mm256_loadu_si256(q8p.add(0)),
            _mm256_loadu_si256(q8p.add(1)),
            _mm256_loadu_si256(q8p.add(2)),
            _mm256_loadu_si256(q8p.add(3)),
            _mm256_loadu_si256(q8p.add(4)),
            _mm256_loadu_si256(q8p.add(5)),
            _mm256_loadu_si256(q8p.add(6)),
            _mm256_loadu_si256(q8p.add(7)),
        ];

        for r in 0..4 {
            let bx = &*rows[r].add(ibl);
            let mut qs = bx.qs.as_ptr();
            let mut sh = bx.scales_h;
            let mut sumi1 = _mm256_setzero_si256();
            let mut sumi2 = _mm256_setzero_si256();

            for ib in (0..(QK_K / 32)).step_by(2) {
                let q4bits_1 = _mm_loadu_si128(qs as *const __m128i);
                let q4bits_2 = _mm_loadu_si128(qs.add(16) as *const __m128i);
                qs = qs.add(32);

                let nib_1 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4bits_1, 4), q4bits_1), m4b);
                let nib_2 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4bits_2, 4), q4bits_2), m4b);
                let ax_1 = _mm256_shuffle_epi8(abs256, nib_1);
                let ax_2 = _mm256_shuffle_epi8(abs256, nib_2);
                let neg_1 = _mm256_cmpgt_epi8(bit3, nib_1);
                let neg_2 = _mm256_cmpgt_epi8(bit3, nib_2);
                let sy_1 = _mm256_sub_epi8(_mm256_xor_si256(q8v[ib], neg_1), neg_1);
                let sy_2 = _mm256_sub_epi8(_mm256_xor_si256(q8v[ib + 1], neg_2), neg_2);

                let sl = bx.scales_l[ib / 2] as u16;
                let ls1 = (((sl & 0xF) | ((sh << 4) & 0x30)) as i16) - 32;
                let ls2 = (((sl >> 4) | ((sh << 2) & 0x30)) as i16) - 32;
                sh >>= 4;

                sumi1 = _mm256_add_epi32(
                    sumi1,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax_1, sy_1), _mm256_set1_epi16(ls1)),
                );
                sumi2 = _mm256_add_epi32(
                    sumi2,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax_2, sy_2), _mm256_set1_epi16(ls2)),
                );
            }
            accum[r] = _mm256_fmadd_ps(
                _mm256_set1_ps(asm_f16_to_f32(bx.d) * yd),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
                accum[r],
            );
        }
    }

    for r in 0..4 {
        *out.add(r) = hsum_ps_8(accum[r]);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_iq4_xs_q8_k_x4_xm_impl<const M: usize>(
    n: i32,
    out: *mut f32,
    w_base: *const u8,
    row_bytes: usize,
    ys: [*const BlockQ8K; 4],
) {
    let nb = (n.max(0) as usize) / QK_K;
    let rows = [
        w_base as *const BlockIQ4XS,
        w_base.add(row_bytes) as *const BlockIQ4XS,
        w_base.add(2 * row_bytes) as *const BlockIQ4XS,
        w_base.add(3 * row_bytes) as *const BlockIQ4XS,
    ];

    let abs256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(KABS_IQ4NL.as_ptr() as *const __m128i));
    let m4b = _mm256_set1_epi8(0x0F);
    let bit3 = _mm256_set1_epi8(0x08);
    let mut accum = [[_mm256_setzero_ps(); 4]; M];

    for ibl in 0..nb {
        if ibl + 2 < nb {
            for r in 0..4 {
                let p = rows[r].add(ibl + 2) as *const u8;
                asm_prefetch_t0(p);
                asm_prefetch_t0(p.add(64));
            }
        }
        let mut yd = [0.0f32; M];
        let mut q8_ptrs = [core::ptr::null::<i8>(); M];
        for k in 0..M {
            let by = &*ys[k].add(ibl);
            yd[k] = by.d;
            q8_ptrs[k] = by.qs.as_ptr();
        }

        for r in 0..4 {
            let bx = &*rows[r].add(ibl);
            let dx = asm_f16_to_f32(bx.d);
            let mut qs = bx.qs.as_ptr();
            let mut sh = bx.scales_h;
            let mut sumi = [_mm256_setzero_si256(); M];

            for ib in (0..(QK_K / 32)).step_by(2) {
                let q4bits_1 = _mm_loadu_si128(qs as *const __m128i);
                let q4bits_2 = _mm_loadu_si128(qs.add(16) as *const __m128i);
                qs = qs.add(32);

                let nib_1 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4bits_1, 4), q4bits_1), m4b);
                let nib_2 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4bits_2, 4), q4bits_2), m4b);
                let ax_1 = _mm256_shuffle_epi8(abs256, nib_1);
                let ax_2 = _mm256_shuffle_epi8(abs256, nib_2);
                let neg_1 = _mm256_cmpgt_epi8(bit3, nib_1);
                let neg_2 = _mm256_cmpgt_epi8(bit3, nib_2);

                let sl = bx.scales_l[ib / 2] as u16;
                let ls1 = _mm256_set1_epi16((((sl & 0xF) | ((sh << 4) & 0x30)) as i16) - 32);
                let ls2 = _mm256_set1_epi16((((sl >> 4) | ((sh << 2) & 0x30)) as i16) - 32);
                sh >>= 4;

                let off1 = ib * 32;
                let off2 = off1 + 32;
                for k in 0..M {
                    let q8_1 = _mm256_loadu_si256(q8_ptrs[k].add(off1) as *const __m256i);
                    let q8_2 = _mm256_loadu_si256(q8_ptrs[k].add(off2) as *const __m256i);
                    let sy_1 = _mm256_sub_epi8(_mm256_xor_si256(q8_1, neg_1), neg_1);
                    let sy_2 = _mm256_sub_epi8(_mm256_xor_si256(q8_2, neg_2), neg_2);
                    let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax_1, sy_1), ls1);
                    let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax_2, sy_2), ls2);
                    sumi[k] = _mm256_add_epi32(sumi[k], _mm256_add_epi32(p1, p2));
                }
            }

            for k in 0..M {
                accum[k][r] = _mm256_fmadd_ps(
                    _mm256_set1_ps(dx * yd[k]),
                    _mm256_cvtepi32_ps(sumi[k]),
                    accum[k][r],
                );
            }
        }
    }

    for k in 0..M {
        for r in 0..4 {
            *out.add(k * 4 + r) = hsum_ps_8(accum[k][r]);
        }
    }
}

/// Multi-activation 4-row IQ4_XS x Q8_K micro-GEMM for m = 1..4 activations sharing 4 weight rows.
/// Writes `out[k * 4 + r]` for `k in 0..m`, `r in 0..4`, 0-ULP bit-identical to `dot_iq4_xs_q8_k_x4`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq4_xs_q8_k_x4_xm(
    n: i32,
    m: i32,
    out: *mut f32,
    w_base: *const u8,
    row_bytes: usize,
    vy0: *const u8,
    vy1: *const u8,
    vy2: *const u8,
    vy3: *const u8,
) {
    let ys = [
        vy0 as *const BlockQ8K,
        vy1 as *const BlockQ8K,
        vy2 as *const BlockQ8K,
        vy3 as *const BlockQ8K,
    ];
    match m {
        ..=0 => {}
        1 => dot_iq4_xs_q8_k_x4(n, out, w_base, row_bytes, vy0),
        2 => dot_iq4_xs_q8_k_x4_xm_impl::<2>(n, out, w_base, row_bytes, ys),
        3 => dot_iq4_xs_q8_k_x4_xm_impl::<3>(n, out, w_base, row_bytes, ys),
        _ => dot_iq4_xs_q8_k_x4_xm_impl::<4>(n, out, w_base, row_bytes, ys),
    }
}

/// Fused 4-row gate + 4-row up IQ4_XS x Q8_K kernel sharing one activation load per superblock.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq4_xs_q8_k_gu_x4(
    n: i32,
    out_g: *mut f32,
    out_u: *mut f32,
    g_base: *const u8,
    u_base: *const u8,
    row_bytes: usize,
    vy: *const u8,
) {
    let nb = (n.max(0) as usize) / QK_K;
    let g_rows = [
        g_base as *const BlockIQ4XS,
        g_base.add(row_bytes) as *const BlockIQ4XS,
        g_base.add(2 * row_bytes) as *const BlockIQ4XS,
        g_base.add(3 * row_bytes) as *const BlockIQ4XS,
    ];
    let u_rows = [
        u_base as *const BlockIQ4XS,
        u_base.add(row_bytes) as *const BlockIQ4XS,
        u_base.add(2 * row_bytes) as *const BlockIQ4XS,
        u_base.add(3 * row_bytes) as *const BlockIQ4XS,
    ];
    let y = vy as *const BlockQ8K;

    let abs256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(KABS_IQ4NL.as_ptr() as *const __m128i));
    let m4b = _mm256_set1_epi8(0x0F);
    let bit3 = _mm256_set1_epi8(0x08);
    let mut acc_g = [_mm256_setzero_ps(); 4];
    let mut acc_u = [_mm256_setzero_ps(); 4];

    for ibl in 0..nb {
        if ibl + 2 < nb {
            for r in 0..4 {
                let pg = g_rows[r].add(ibl + 2) as *const u8;
                asm_prefetch_t0(pg);
                asm_prefetch_t0(pg.add(64));
                let pu = u_rows[r].add(ibl + 2) as *const u8;
                asm_prefetch_t0(pu);
                asm_prefetch_t0(pu.add(64));
            }
        }
        let by = &*y.add(ibl);
        let yd = by.d;
        let q8p = by.qs.as_ptr() as *const __m256i;
        let q8v = [
            _mm256_loadu_si256(q8p.add(0)),
            _mm256_loadu_si256(q8p.add(1)),
            _mm256_loadu_si256(q8p.add(2)),
            _mm256_loadu_si256(q8p.add(3)),
            _mm256_loadu_si256(q8p.add(4)),
            _mm256_loadu_si256(q8p.add(5)),
            _mm256_loadu_si256(q8p.add(6)),
            _mm256_loadu_si256(q8p.add(7)),
        ];

        for r in 0..4 {
            let bx = &*g_rows[r].add(ibl);
            let mut qs = bx.qs.as_ptr();
            let mut sh = bx.scales_h;
            let mut sumi1 = _mm256_setzero_si256();
            let mut sumi2 = _mm256_setzero_si256();

            for ib in (0..(QK_K / 32)).step_by(2) {
                let q4bits_1 = _mm_loadu_si128(qs as *const __m128i);
                let q4bits_2 = _mm_loadu_si128(qs.add(16) as *const __m128i);
                qs = qs.add(32);

                let nib_1 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4bits_1, 4), q4bits_1), m4b);
                let nib_2 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4bits_2, 4), q4bits_2), m4b);
                let ax_1 = _mm256_shuffle_epi8(abs256, nib_1);
                let ax_2 = _mm256_shuffle_epi8(abs256, nib_2);
                let neg_1 = _mm256_cmpgt_epi8(bit3, nib_1);
                let neg_2 = _mm256_cmpgt_epi8(bit3, nib_2);
                let sy_1 = _mm256_sub_epi8(_mm256_xor_si256(q8v[ib], neg_1), neg_1);
                let sy_2 = _mm256_sub_epi8(_mm256_xor_si256(q8v[ib + 1], neg_2), neg_2);

                let sl = bx.scales_l[ib / 2] as u16;
                let ls1 = (((sl & 0xF) | ((sh << 4) & 0x30)) as i16) - 32;
                let ls2 = (((sl >> 4) | ((sh << 2) & 0x30)) as i16) - 32;
                sh >>= 4;

                sumi1 = _mm256_add_epi32(
                    sumi1,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax_1, sy_1), _mm256_set1_epi16(ls1)),
                );
                sumi2 = _mm256_add_epi32(
                    sumi2,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax_2, sy_2), _mm256_set1_epi16(ls2)),
                );
            }
            acc_g[r] = _mm256_fmadd_ps(
                _mm256_set1_ps(asm_f16_to_f32(bx.d) * yd),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
                acc_g[r],
            );
        }

        for r in 0..4 {
            let bx = &*u_rows[r].add(ibl);
            let mut qs = bx.qs.as_ptr();
            let mut sh = bx.scales_h;
            let mut sumi1 = _mm256_setzero_si256();
            let mut sumi2 = _mm256_setzero_si256();

            for ib in (0..(QK_K / 32)).step_by(2) {
                let q4bits_1 = _mm_loadu_si128(qs as *const __m128i);
                let q4bits_2 = _mm_loadu_si128(qs.add(16) as *const __m128i);
                qs = qs.add(32);

                let nib_1 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4bits_1, 4), q4bits_1), m4b);
                let nib_2 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4bits_2, 4), q4bits_2), m4b);
                let ax_1 = _mm256_shuffle_epi8(abs256, nib_1);
                let ax_2 = _mm256_shuffle_epi8(abs256, nib_2);
                let neg_1 = _mm256_cmpgt_epi8(bit3, nib_1);
                let neg_2 = _mm256_cmpgt_epi8(bit3, nib_2);
                let sy_1 = _mm256_sub_epi8(_mm256_xor_si256(q8v[ib], neg_1), neg_1);
                let sy_2 = _mm256_sub_epi8(_mm256_xor_si256(q8v[ib + 1], neg_2), neg_2);

                let sl = bx.scales_l[ib / 2] as u16;
                let ls1 = (((sl & 0xF) | ((sh << 4) & 0x30)) as i16) - 32;
                let ls2 = (((sl >> 4) | ((sh << 2) & 0x30)) as i16) - 32;
                sh >>= 4;

                sumi1 = _mm256_add_epi32(
                    sumi1,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax_1, sy_1), _mm256_set1_epi16(ls1)),
                );
                sumi2 = _mm256_add_epi32(
                    sumi2,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax_2, sy_2), _mm256_set1_epi16(ls2)),
                );
            }
            acc_u[r] = _mm256_fmadd_ps(
                _mm256_set1_ps(asm_f16_to_f32(bx.d) * yd),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
                acc_u[r],
            );
        }
    }

    for r in 0..4 {
        *out_g.add(r) = hsum_ps_8(acc_g[r]);
        *out_u.add(r) = hsum_ps_8(acc_u[r]);
    }
}

// ============================================================================
// 5. IQ4_NL x Q8_0 (BRAND NEW 4-row shared activation, 2x unrolled dual-accum Zen 3)
//    Dual accumulators break the 4-cycle FMA dependency chain AND match dot_iq4_nl_q8_0 0-ULP bit-exact.
// ============================================================================
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq4_nl_q8_0_x4(
    n: i32,
    out: *mut f32,
    w_base: *const u8,
    row_bytes: usize,
    vy: *const u8,
) {
    let nb = (n.max(0) as usize) / QK4_NL;
    let rows = [
        w_base as *const BlockIQ4NL,
        w_base.add(row_bytes) as *const BlockIQ4NL,
        w_base.add(2 * row_bytes) as *const BlockIQ4NL,
        w_base.add(3 * row_bytes) as *const BlockIQ4NL,
    ];
    let y = vy as *const BlockQ8_0;

    let abs256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(KABS_IQ4NL.as_ptr() as *const __m128i));
    let m4b = _mm256_set1_epi8(0x0F);
    let bit3 = _mm256_set1_epi8(0x08);
    let ones = _mm256_set1_epi16(1);
    let mut acc1 = [_mm256_setzero_ps(); 4];
    let mut acc2 = [_mm256_setzero_ps(); 4];

    let mut ib = 0usize;
    while ib + 1 < nb {
        if ib + 6 < nb {
            for r in 0..4 {
                asm_prefetch_t0(rows[r].add(ib + 6) as *const u8);
            }
        }
        let by0 = &*y.add(ib);
        let by1 = &*y.add(ib + 1);
        let dy0 = asm_f16_to_f32(by0.d);
        let dy1 = asm_f16_to_f32(by1.d);
        let qy0 = _mm256_loadu_si256(by0.qs.as_ptr() as *const __m256i);
        let qy1 = _mm256_loadu_si256(by1.qs.as_ptr() as *const __m256i);

        for r in 0..4 {
            let bx0 = &*rows[r].add(ib);
            let bx1 = &*rows[r].add(ib + 1);

            let q4_0 = _mm_loadu_si128(bx0.qs.as_ptr() as *const __m128i);
            let q4_1 = _mm_loadu_si128(bx1.qs.as_ptr() as *const __m128i);

            let nib0 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4_0, 4), q4_0), m4b);
            let nib1 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4_1, 4), q4_1), m4b);

            let ax0 = _mm256_shuffle_epi8(abs256, nib0);
            let ax1 = _mm256_shuffle_epi8(abs256, nib1);
            let neg0 = _mm256_cmpgt_epi8(bit3, nib0);
            let neg1 = _mm256_cmpgt_epi8(bit3, nib1);
            let sy0 = _mm256_sub_epi8(_mm256_xor_si256(qy0, neg0), neg0);
            let sy1 = _mm256_sub_epi8(_mm256_xor_si256(qy1, neg1), neg1);

            let p32_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, sy0), ones);
            let p32_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, sy1), ones);

            acc1[r] = _mm256_fmadd_ps(
                _mm256_set1_ps(dy0 * asm_f16_to_f32(bx0.d)),
                _mm256_cvtepi32_ps(p32_0),
                acc1[r],
            );
            acc2[r] = _mm256_fmadd_ps(
                _mm256_set1_ps(dy1 * asm_f16_to_f32(bx1.d)),
                _mm256_cvtepi32_ps(p32_1),
                acc2[r],
            );
        }
        ib += 2;
    }

    for r in 0..4 {
        let mut s = hsum_ps_8(_mm256_add_ps(acc1[r], acc2[r]));
        if ib < nb {
            let by = &*y.add(ib);
            let bx = &*rows[r].add(ib);
            let mut sumi = 0i32;
            for j in 0..16 {
                sumi += (KVALUES_IQ4NL[(bx.qs[j] & 0xF) as usize] as i32) * (by.qs[j] as i32);
                sumi += (KVALUES_IQ4NL[(bx.qs[j] >> 4) as usize] as i32) * (by.qs[j + 16] as i32);
            }
            s += asm_f16_to_f32(bx.d) * asm_f16_to_f32(by.d) * (sumi as f32);
        }
        *out.add(r) = s;
    }
}

// ============================================================================
// 6. Q8_0 x Q8_0 (4-row shared activation using inline x86-64 AVX2/FMA3 ASM)
// ============================================================================
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q8_0_q8_0_x4(
    n: i32,
    out: *mut f32,
    w_base: *const u8,
    row_bytes: usize,
    vy: *const u8,
) {
    let nb = (n.max(0) as usize) / QK8_0;
    let rows = [
        w_base as *const BlockQ8_0,
        w_base.add(row_bytes) as *const BlockQ8_0,
        w_base.add(2 * row_bytes) as *const BlockQ8_0,
        w_base.add(3 * row_bytes) as *const BlockQ8_0,
    ];
    let y = vy as *const BlockQ8_0;

    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); 4];

    for ib in 0..nb {
        if ib + 4 < nb {
            for r in 0..4 {
                asm_prefetch_t0(rows[r].add(ib + 4) as *const u8);
            }
        }
        let by = &*y.add(ib);
        let dy = asm_f16_to_f32(by.d);
        let qy = _mm256_loadu_si256(by.qs.as_ptr() as *const __m256i);

        for r in 0..4 {
            let bx = &*rows[r].add(ib);
            let sc = asm_f16_to_f32(bx.d) * dy;
            acc[r] = asm_q8_0_block_accum(bx.qs.as_ptr(), qy, ones, sc, acc[r]);
        }
    }

    for r in 0..4 {
        *out.add(r) = hsum_ps_8(acc[r]);
    }
}

// ============================================================================
// 7. Fast 8-wide Zen 3 AVX2/FMA3 SwiGLU + Clamp
//    dst[i] = silu(min(g[i], limit)) * clamp(u[i], -limit, limit)
//    Uses Cody-Waite range reduction + degree-5 minimax exp polynomial (< 5e-7 rel err).
// ============================================================================
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn fast_exp_ps_avx2(x: __m256) -> __m256 {
    let hi = _mm256_set1_ps(88.3762626647949);
    let lo = _mm256_set1_ps(-88.3762626647949);
    let x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);

    let log2ef = _mm256_set1_ps(1.44269504088896341);
    let ln2_hi = _mm256_set1_ps(0.693359375);
    let ln2_lo = _mm256_set1_ps(-2.12194440e-4);

    let fx = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm256_mul_ps(x, log2ef),
    );
    let r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    let r = _mm256_fnmadd_ps(fx, ln2_lo, r);

    // Minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    let c5 = _mm256_set1_ps(1.9875691500e-4);
    let c4 = _mm256_set1_ps(1.3981999507e-3);
    let c3 = _mm256_set1_ps(8.3334519073e-3);
    let c2 = _mm256_set1_ps(4.1665795894e-2);
    let c1 = _mm256_set1_ps(1.6666665459e-1);
    let c0 = _mm256_set1_ps(5.0000001201e-1);
    let one = _mm256_set1_ps(1.0);

    let r2 = _mm256_mul_ps(r, r);
    let mut p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c0);
    p = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, one));

    // Scale by 2^n via IEEE 754 exponent bits
    let n_i32 = _mm256_cvtps_epi32(fx);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n_i32, _mm256_set1_epi32(127)), 23));
    _mm256_mul_ps(p, pow2n)
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn swiglu_clamp_f32_avx2(
    gate: *const f32,
    up: *const f32,
    dst: *mut f32,
    n: i32,
    limit: f32,
) {
    let n = n.max(0) as usize;
    let v_lim = _mm256_set1_ps(limit);
    let v_nlim = _mm256_set1_ps(-limit);
    let v_one = _mm256_set1_ps(1.0);
    let v_zero = _mm256_setzero_ps();

    let mut i = 0;
    while i + 8 <= n {
        let g = _mm256_min_ps(_mm256_loadu_ps(gate.add(i)), v_lim);
        let u = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(up.add(i)), v_nlim), v_lim);
        let neg_g = _mm256_sub_ps(v_zero, g);
        let e = fast_exp_ps_avx2(neg_g);
        let denom = _mm256_add_ps(v_one, e);
        let silu = _mm256_div_ps(g, denom);
        _mm256_storeu_ps(dst.add(i), _mm256_mul_ps(silu, u));
        i += 8;
    }
    while i < n {
        let g = (*gate.add(i)).min(limit);
        let u = (*up.add(i)).clamp(-limit, limit);
        *dst.add(i) = (g / (1.0 + (-g).exp())) * u;
        i += 1;
    }
}

// ============================================================================
// Stage 3.1: _R4 (4-row interleaved) IQ4_XS layout & dot
// ============================================================================

pub unsafe fn pack_iq4_xs_r4(dst: *mut u8, src: *const u8, nrows: usize, row_bytes: usize) {
    if nrows == 0 || row_bytes == 0 {
        return;
    }
    let blk_bytes = core::mem::size_of::<BlockIQ4XS>();
    debug_assert!(nrows % 4 == 0 && row_bytes % blk_bytes == 0);
    let nb = row_bytes / blk_bytes;
    let groups = nrows / 4;
    for g in 0..groups {
        let tile_dst = dst.add(g * 4 * row_bytes);
        let group_src = src.add(g * 4 * row_bytes);
        for ibl in 0..nb {
            for r in 0..4 {
                let s = group_src.add(r * row_bytes + ibl * blk_bytes);
                let d = tile_dst.add((ibl * 4 + r) * blk_bytes);
                core::ptr::copy_nonoverlapping(s, d, blk_bytes);
            }
        }
    }
}

pub unsafe fn unpack_iq4_xs_r4(dst: *mut u8, src: *const u8, nrows: usize, row_bytes: usize) {
    if nrows == 0 || row_bytes == 0 {
        return;
    }
    let blk_bytes = core::mem::size_of::<BlockIQ4XS>();
    debug_assert!(nrows % 4 == 0 && row_bytes % blk_bytes == 0);
    let nb = row_bytes / blk_bytes;
    let groups = nrows / 4;
    for g in 0..groups {
        let tile_src = src.add(g * 4 * row_bytes);
        let group_dst = dst.add(g * 4 * row_bytes);
        for ibl in 0..nb {
            for r in 0..4 {
                let s = tile_src.add((ibl * 4 + r) * blk_bytes);
                let d = group_dst.add(r * row_bytes + ibl * blk_bytes);
                core::ptr::copy_nonoverlapping(s, d, blk_bytes);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq4_xs_r4_block_accum(
    bx: &BlockIQ4XS,
    q8v: &[__m256i; 8],
    yd: f32,
    abs256: __m256i,
    m4b: __m256i,
    bit3: __m256i,
    acc: __m256,
) -> __m256 {
    let mut qs = bx.qs.as_ptr();
    let mut sh = bx.scales_h;
    let mut sumi1 = _mm256_setzero_si256();
    let mut sumi2 = _mm256_setzero_si256();

    for ib in (0..(QK_K / 32)).step_by(2) {
        let q4bits_1 = _mm_loadu_si128(qs as *const __m128i);
        let q4bits_2 = _mm_loadu_si128(qs.add(16) as *const __m128i);
        qs = qs.add(32);

        let nib_1 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4bits_1, 4), q4bits_1), m4b);
        let nib_2 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4bits_2, 4), q4bits_2), m4b);
        let ax_1 = _mm256_shuffle_epi8(abs256, nib_1);
        let ax_2 = _mm256_shuffle_epi8(abs256, nib_2);
        let neg_1 = _mm256_cmpgt_epi8(bit3, nib_1);
        let neg_2 = _mm256_cmpgt_epi8(bit3, nib_2);
        let sy_1 = _mm256_sub_epi8(_mm256_xor_si256(q8v[ib], neg_1), neg_1);
        let sy_2 = _mm256_sub_epi8(_mm256_xor_si256(q8v[ib + 1], neg_2), neg_2);

        let sl = bx.scales_l[ib / 2] as u16;
        let ls1 = (((sl & 0xF) | ((sh << 4) & 0x30)) as i16) - 32;
        let ls2 = (((sl >> 4) | ((sh << 2) & 0x30)) as i16) - 32;
        sh >>= 4;

        sumi1 = _mm256_add_epi32(
            sumi1,
            _mm256_madd_epi16(_mm256_maddubs_epi16(ax_1, sy_1), _mm256_set1_epi16(ls1)),
        );
        sumi2 = _mm256_add_epi32(
            sumi2,
            _mm256_madd_epi16(_mm256_maddubs_epi16(ax_2, sy_2), _mm256_set1_epi16(ls2)),
        );
    }

    _mm256_fmadd_ps(
        _mm256_set1_ps(asm_f16_to_f32(bx.d) * yd),
        _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
        acc,
    )
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq4_xs_r4_q8_k_x4(
    r4_tile: *const u8,
    vy: *const u8,
    nb: usize,
    out4: *mut f32,
) {
    let blocks = r4_tile as *const BlockIQ4XS;
    let y = vy as *const BlockQ8K;

    let abs256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(KABS_IQ4NL.as_ptr() as *const __m128i));
    let m4b = _mm256_set1_epi8(0x0F);
    let bit3 = _mm256_set1_epi8(0x08);
    let mut accum = [_mm256_setzero_ps(); 4];

    for ibl in 0..nb {
        if ibl + 2 < nb {
            let p = blocks.add((ibl + 2) * 4) as *const u8;
            for cl in 0..9 {
                asm_prefetch_t0(p.add(cl * 64));
            }
        }
        let by = &*y.add(ibl);
        let yd = by.d;
        let q8p = by.qs.as_ptr() as *const __m256i;
        let q8v = [
            _mm256_loadu_si256(q8p.add(0)),
            _mm256_loadu_si256(q8p.add(1)),
            _mm256_loadu_si256(q8p.add(2)),
            _mm256_loadu_si256(q8p.add(3)),
            _mm256_loadu_si256(q8p.add(4)),
            _mm256_loadu_si256(q8p.add(5)),
            _mm256_loadu_si256(q8p.add(6)),
            _mm256_loadu_si256(q8p.add(7)),
        ];

        for r in 0..4 {
            let bx = &*blocks.add(ibl * 4 + r);
            accum[r] = iq4_xs_r4_block_accum(bx, &q8v, yd, abs256, m4b, bit3, accum[r]);
        }
    }

    for r in 0..4 {
        *out4.add(r) = hsum_ps_8(accum[r]);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_iq4_xs_r4_q8_k_x4_xm_impl<const M: usize>(
    nb: usize,
    out4m: *mut f32,
    r4_tile: *const u8,
    vy: [*const u8; 4],
) {
    let blocks = r4_tile as *const BlockIQ4XS;
    let ys = [
        vy[0] as *const BlockQ8K,
        vy[1] as *const BlockQ8K,
        vy[2] as *const BlockQ8K,
        vy[3] as *const BlockQ8K,
    ];

    let abs256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(KABS_IQ4NL.as_ptr() as *const __m128i));
    let m4b = _mm256_set1_epi8(0x0F);
    let bit3 = _mm256_set1_epi8(0x08);
    let mut accum = [[_mm256_setzero_ps(); 4]; M];

    for ibl in 0..nb {
        if ibl + 2 < nb {
            let p = blocks.add((ibl + 2) * 4) as *const u8;
            for cl in 0..9 {
                asm_prefetch_t0(p.add(cl * 64));
            }
        }
        let mut yd = [0.0f32; M];
        let mut q8_ptrs = [core::ptr::null::<i8>(); M];
        for k in 0..M {
            let by = &*ys[k].add(ibl);
            yd[k] = by.d;
            q8_ptrs[k] = by.qs.as_ptr();
        }

        for r in 0..4 {
            let bx = &*blocks.add(ibl * 4 + r);
            let dx = asm_f16_to_f32(bx.d);
            let mut qs = bx.qs.as_ptr();
            let mut sh = bx.scales_h;
            let mut sumi1 = [_mm256_setzero_si256(); M];
            let mut sumi2 = [_mm256_setzero_si256(); M];

            for ib in (0..(QK_K / 32)).step_by(2) {
                let q4bits_1 = _mm_loadu_si128(qs as *const __m128i);
                let q4bits_2 = _mm_loadu_si128(qs.add(16) as *const __m128i);
                qs = qs.add(32);

                let nib_1 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4bits_1, 4), q4bits_1), m4b);
                let nib_2 = _mm256_and_si256(mm256_set_m128i(_mm_srli_epi16(q4bits_2, 4), q4bits_2), m4b);
                let ax_1 = _mm256_shuffle_epi8(abs256, nib_1);
                let ax_2 = _mm256_shuffle_epi8(abs256, nib_2);
                let neg_1 = _mm256_cmpgt_epi8(bit3, nib_1);
                let neg_2 = _mm256_cmpgt_epi8(bit3, nib_2);

                let sl = bx.scales_l[ib / 2] as u16;
                let ls1 = _mm256_set1_epi16((((sl & 0xF) | ((sh << 4) & 0x30)) as i16) - 32);
                let ls2 = _mm256_set1_epi16((((sl >> 4) | ((sh << 2) & 0x30)) as i16) - 32);
                sh >>= 4;

                let off1 = ib * 32;
                let off2 = off1 + 32;
                for k in 0..M {
                    let q8_1 = _mm256_loadu_si256(q8_ptrs[k].add(off1) as *const __m256i);
                    let q8_2 = _mm256_loadu_si256(q8_ptrs[k].add(off2) as *const __m256i);
                    let sy_1 = _mm256_sub_epi8(_mm256_xor_si256(q8_1, neg_1), neg_1);
                    let sy_2 = _mm256_sub_epi8(_mm256_xor_si256(q8_2, neg_2), neg_2);
                    sumi1[k] = _mm256_add_epi32(
                        sumi1[k],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ax_1, sy_1), ls1),
                    );
                    sumi2[k] = _mm256_add_epi32(
                        sumi2[k],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ax_2, sy_2), ls2),
                    );
                }
            }

            for k in 0..M {
                accum[k][r] = _mm256_fmadd_ps(
                    _mm256_set1_ps(dx * yd[k]),
                    _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1[k], sumi2[k])),
                    accum[k][r],
                );
            }
        }
    }

    for k in 0..M {
        for r in 0..4 {
            *out4m.add(k * 4 + r) = hsum_ps_8(accum[k][r]);
        }
    }
}

/// Multi-activation 4-row `_R4` IQ4_XS x Q8_K micro-GEMM for m = 1..4 activations sharing 4 weight rows.
/// Writes `out[k * 4 + r]` for `k in 0..m`, `r in 0..4`, 0-ULP bit-identical to `dot_iq4_xs_q8_k_x4`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq4_xs_r4_q8_k_x4_xm(
    n: i32,
    m: i32,
    out: *mut f32,
    r4_tile: *const u8,
    vy0: *const u8,
    vy1: *const u8,
    vy2: *const u8,
    vy3: *const u8,
) {
    if m <= 0 {
        return;
    }
    let nb = (n.max(0) as usize) / QK_K;
    let vy = [vy0, vy1, vy2, vy3];
    match m.clamp(1, 4) {
        1 => dot_iq4_xs_r4_q8_k_x4(r4_tile, vy0, nb, out),
        2 => dot_iq4_xs_r4_q8_k_x4_xm_impl::<2>(nb, out, r4_tile, vy),
        3 => dot_iq4_xs_r4_q8_k_x4_xm_impl::<3>(nb, out, r4_tile, vy),
        _ => dot_iq4_xs_r4_q8_k_x4_xm_impl::<4>(nb, out, r4_tile, vy),
    }
}

/// Fused 4-row gate + 4-row up `_R4` IQ4_XS x Q8_K kernel sharing one activation load per superblock.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq4_xs_r4_q8_k_gu_x4(
    n: i32,
    out_g: *mut f32,
    out_u: *mut f32,
    wg_r4_tile: *const u8,
    wu_r4_tile: *const u8,
    vy: *const u8,
) {
    let nb = (n.max(0) as usize) / QK_K;
    let g_blocks = wg_r4_tile as *const BlockIQ4XS;
    let u_blocks = wu_r4_tile as *const BlockIQ4XS;
    let y = vy as *const BlockQ8K;

    let abs256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(KABS_IQ4NL.as_ptr() as *const __m128i));
    let m4b = _mm256_set1_epi8(0x0F);
    let bit3 = _mm256_set1_epi8(0x08);
    let mut acc_g = [_mm256_setzero_ps(); 4];
    let mut acc_u = [_mm256_setzero_ps(); 4];

    for ibl in 0..nb {
        if ibl + 2 < nb {
            let pg = g_blocks.add((ibl + 2) * 4) as *const u8;
            let pu = u_blocks.add((ibl + 2) * 4) as *const u8;
            for cl in 0..9 {
                asm_prefetch_t0(pg.add(cl * 64));
                asm_prefetch_t0(pu.add(cl * 64));
            }
        }
        let by = &*y.add(ibl);
        let yd = by.d;
        let q8p = by.qs.as_ptr() as *const __m256i;
        let q8v = [
            _mm256_loadu_si256(q8p.add(0)),
            _mm256_loadu_si256(q8p.add(1)),
            _mm256_loadu_si256(q8p.add(2)),
            _mm256_loadu_si256(q8p.add(3)),
            _mm256_loadu_si256(q8p.add(4)),
            _mm256_loadu_si256(q8p.add(5)),
            _mm256_loadu_si256(q8p.add(6)),
            _mm256_loadu_si256(q8p.add(7)),
        ];

        for r in 0..4 {
            let bx = &*g_blocks.add(ibl * 4 + r);
            acc_g[r] = iq4_xs_r4_block_accum(bx, &q8v, yd, abs256, m4b, bit3, acc_g[r]);
        }

        for r in 0..4 {
            let bx = &*u_blocks.add(ibl * 4 + r);
            acc_u[r] = iq4_xs_r4_block_accum(bx, &q8v, yd, abs256, m4b, bit3, acc_u[r]);
        }
    }

    for r in 0..4 {
        *out_g.add(r) = hsum_ps_8(acc_g[r]);
        *out_u.add(r) = hsum_ps_8(acc_u[r]);
    }
}
