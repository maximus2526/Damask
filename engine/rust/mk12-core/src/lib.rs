//! MK-12Strata (`mk12-core`): Rust + Zen 3 AVX2/FMA3/F16C + Inline ASM hot-path static library.
//!
//! Built exclusively for:
//!   - AMD Ryzen 9 5900X (12C/24T Zen 3, 2x6-core CCDs, AVX2 + FMA3 + F16C + BMI2, 64 MB L3)
//!   - NVIDIA GeForce RTX 5070 (12 GB VRAM, Blackwell sm_120) + 32 GB RAM
//!   - Qwen4-35B-A3B (UD-Q4_K_XL and UD-IQ4_XS)

mod ple;
mod pool;
mod quant_asm;
mod route_simd;

pub use quant_asm::{dot_iq4_xs_r4_q8_k_x4, pack_iq4_xs_r4, unpack_iq4_xs_r4};

use std::ffi::c_void;
use pool::{Mk12Aside, Mk12Pool, Mk12TaskFn, Mk12VoidFn};

// ============================================================================
// C ABI Exports (must stay 100% in sync with engine/include/strata/mk12_core.h)
// ============================================================================

#[no_mangle]
pub extern "C" fn mk12_pool_create(threads: i32) -> *mut Mk12Pool {
    Box::into_raw(Box::new(Mk12Pool::new(threads)))
}

#[no_mangle]
pub unsafe extern "C" fn mk12_pool_destroy(pool: *mut Mk12Pool) {
    if !pool.is_null() {
        drop(Box::from_raw(pool));
    }
}

#[no_mangle]
pub unsafe extern "C" fn mk12_pool_threads(pool: *const Mk12Pool) -> i32 {
    if pool.is_null() {
        1
    } else {
        (*pool).threads()
    }
}

#[no_mangle]
pub unsafe extern "C" fn mk12_pool_run(
    pool: *mut Mk12Pool,
    n_tasks: i32,
    cb: Mk12TaskFn,
    ctx: *mut c_void,
) {
    if pool.is_null() {
        for i in 0..n_tasks {
            cb(i, ctx);
        }
    } else {
        (*pool).run(n_tasks, cb, ctx);
    }
}

#[no_mangle]
pub extern "C" fn mk12_aside_create() -> *mut Mk12Aside {
    Box::into_raw(Box::new(Mk12Aside::new()))
}

#[no_mangle]
pub unsafe extern "C" fn mk12_aside_destroy(aside: *mut Mk12Aside) {
    if !aside.is_null() {
        drop(Box::from_raw(aside));
    }
}

#[no_mangle]
pub unsafe extern "C" fn mk12_aside_start(aside: *mut Mk12Aside, cb: Mk12VoidFn, ctx: *mut c_void) {
    if aside.is_null() {
        cb(ctx);
    } else {
        (*aside).start(cb, ctx);
    }
}

#[no_mangle]
pub unsafe extern "C" fn mk12_aside_finish(aside: *mut Mk12Aside) {
    if !aside.is_null() {
        (*aside).finish();
    }
}

#[no_mangle]
pub unsafe extern "C" fn mk12_route_top_k_avx2(
    logits: *const f32,
    n_expert: i32,
    n_used: i32,
    ids: *mut i32,
    w: *mut f32,
    probs: *mut f32,
) {
    route_simd::route_top_k_avx2(logits, n_expert, n_used, ids, w, probs);
}

#[no_mangle]
pub unsafe extern "C" fn mk12_argmax_f32_avx2(logits: *const f32, n: i32) -> i32 {
    route_simd::argmax_f32_avx2(logits, n)
}

#[no_mangle]
pub unsafe extern "C" fn mk12_topk_f32_avx2(
    logits: *const f32,
    n: i32,
    k: i32,
    out_ids: *mut i32,
    out_logits: *mut f32,
) -> i32 {
    route_simd::topk_f32_avx2(logits, n, k, out_ids, out_logits)
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dot_q4_K_q8_K_x4(
    n: i32,
    out4: *mut f32,
    w_base: *const c_void,
    row_bytes: usize,
    vy: *const c_void,
) {
    quant_asm::dot_q4_k_q8_k_x4(n, out4, w_base as *const u8, row_bytes, vy as *const u8);
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dot_q5_K_q8_K_x4(
    n: i32,
    out4: *mut f32,
    w_base: *const c_void,
    row_bytes: usize,
    vy: *const c_void,
) {
    quant_asm::dot_q5_k_q8_k_x4(n, out4, w_base as *const u8, row_bytes, vy as *const u8);
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dot_q6_K_q8_K_x4(
    n: i32,
    out4: *mut f32,
    w_base: *const c_void,
    row_bytes: usize,
    vy: *const c_void,
) {
    quant_asm::dot_q6_k_q8_k_x4(n, out4, w_base as *const u8, row_bytes, vy as *const u8);
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dot_iq4_xs_q8_K_x4(
    n: i32,
    out4: *mut f32,
    w_base: *const c_void,
    row_bytes: usize,
    vy: *const c_void,
) {
    quant_asm::dot_iq4_xs_q8_k_x4(n, out4, w_base as *const u8, row_bytes, vy as *const u8);
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dot_iq4_xs_q8_K_x4_xm(
    n: i32,
    m: i32,
    out: *mut f32,
    w_base: *const c_void,
    row_bytes: usize,
    vy0: *const c_void,
    vy1: *const c_void,
    vy2: *const c_void,
    vy3: *const c_void,
) {
    quant_asm::dot_iq4_xs_q8_k_x4_xm(
        n,
        m,
        out,
        w_base as *const u8,
        row_bytes,
        vy0 as *const u8,
        vy1 as *const u8,
        vy2 as *const u8,
        vy3 as *const u8,
    );
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dot_iq4_xs_q8_K_gu_x4(
    n: i32,
    out_g: *mut f32,
    out_u: *mut f32,
    g_base: *const c_void,
    u_base: *const c_void,
    row_bytes: usize,
    vy: *const c_void,
) {
    quant_asm::dot_iq4_xs_q8_k_gu_x4(
        n,
        out_g,
        out_u,
        g_base as *const u8,
        u_base as *const u8,
        row_bytes,
        vy as *const u8,
    );
}

#[no_mangle]
pub unsafe extern "C" fn mk12_pack_iq4_xs_r4(
    dst: *mut c_void,
    src: *const c_void,
    nrows: i32,
    row_bytes: usize,
) {
    if nrows > 0 && row_bytes > 0 {
        quant_asm::pack_iq4_xs_r4(dst as *mut u8, src as *const u8, nrows as usize, row_bytes);
    }
}

#[no_mangle]
pub unsafe extern "C" fn mk12_unpack_iq4_xs_r4(
    dst: *mut c_void,
    src: *const c_void,
    nrows: i32,
    row_bytes: usize,
) {
    if nrows > 0 && row_bytes > 0 {
        quant_asm::unpack_iq4_xs_r4(dst as *mut u8, src as *const u8, nrows as usize, row_bytes);
    }
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dot_iq4_xs_r4_q8_K_x4(
    n: i32,
    out4: *mut f32,
    r4_tile: *const c_void,
    vy: *const c_void,
) {
    let nb = (n.max(0) as usize) / quant_asm::QK_K;
    quant_asm::dot_iq4_xs_r4_q8_k_x4(r4_tile as *const u8, vy as *const u8, nb, out4);
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dot_iq4_xs_r4_q8_K_x4_xm(
    n: i32,
    m: i32,
    out4m: *mut f32,
    r4_tile: *const c_void,
    vy0: *const c_void,
    vy1: *const c_void,
    vy2: *const c_void,
    vy3: *const c_void,
) {
    quant_asm::dot_iq4_xs_r4_q8_k_x4_xm(
        n,
        m,
        out4m,
        r4_tile as *const u8,
        vy0 as *const u8,
        vy1 as *const u8,
        vy2 as *const u8,
        vy3 as *const u8,
    );
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dot_iq4_xs_r4_q8_K_gu_x4(
    n: i32,
    out_g4: *mut f32,
    out_u4: *mut f32,
    wg_r4_tile: *const c_void,
    wu_r4_tile: *const c_void,
    vy: *const c_void,
) {
    quant_asm::dot_iq4_xs_r4_q8_k_gu_x4(
        n,
        out_g4,
        out_u4,
        wg_r4_tile as *const u8,
        wu_r4_tile as *const u8,
        vy as *const u8,
    );
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dot_iq4_nl_q8_0_x4(
    n: i32,
    out4: *mut f32,
    w_base: *const c_void,
    row_bytes: usize,
    vy: *const c_void,
) {
    quant_asm::dot_iq4_nl_q8_0_x4(n, out4, w_base as *const u8, row_bytes, vy as *const u8);
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dot_q8_0_q8_0_x4(
    n: i32,
    out4: *mut f32,
    w_base: *const c_void,
    row_bytes: usize,
    vy: *const c_void,
) {
    quant_asm::dot_q8_0_q8_0_x4(n, out4, w_base as *const u8, row_bytes, vy as *const u8);
}

#[no_mangle]
pub unsafe extern "C" fn mk12_swiglu_clamp_f32(
    gate: *const f32,
    up: *const f32,
    dst: *mut f32,
    n: i32,
    limit: f32,
) {
    quant_asm::swiglu_clamp_f32_avx2(gate, up, dst, n, limit);
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dequant_iq4_nl_avx2(src: *const c_void, dst: *mut f32, k: usize) {
    ple::dequant_iq4_nl_avx2(src as *const u8, dst, k);
}

#[no_mangle]
pub unsafe extern "C" fn mk12_dequant_q8_0_avx2(src: *const c_void, dst: *mut f32, k: usize) {
    ple::dequant_q8_0_avx2(src as *const u8, dst, k);
}

#[no_mangle]
pub unsafe extern "C" fn mk12_ple_hash_token(
    ctx: *const i64,
    ngram: usize,
    per_gram: usize,
    mult: *const u64,
    vocab_sizes: *const u64,
    offsets: *const u64,
    dst: *mut i64,
) {
    ple::ple_hash_token(ctx, ngram, per_gram, mult, vocab_sizes, offsets, dst);
}

#[no_mangle]
pub unsafe extern "C" fn mk12_ple_gather_dequant(
    ple_type: u32,
    ple_table: *const u8,
    ple_row_bytes: usize,
    indices: *const i64,
    n_heads: usize,
    head_dim: usize,
    dst: *mut f32,
) -> i32 {
    ple::ple_gather_dequant(
        ple_type,
        ple_table,
        ple_row_bytes,
        indices,
        n_heads,
        head_dim,
        dst,
    )
}

#[no_mangle]
pub unsafe extern "C" fn mk12_ple_prefetch_rows(
    ple_table: *const u8,
    ple_row_bytes: usize,
    indices: *const i64,
    n_rows: usize,
) -> usize {
    ple::ple_prefetch_rows(ple_table, ple_row_bytes, indices, n_rows)
}

// ============================================================================
// Comprehensive Parity & Ryzen 9 5900X Performance Tests
// ============================================================================
#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant_asm::{
        asm_f16_to_f32, BlockIQ4NL, BlockIQ4XS, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8K, BlockQ8_0,
        KVALUES_IQ4NL, QK4_NL, QK8_0, QK_K,
    };
    use std::sync::atomic::{AtomicI64, Ordering};
    use std::time::Instant;

    // Simple deterministic xorshift64* PRNG for reproducible tests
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
        /// Reasonable small non-subnormal FP16 scale in [-2.0, +2.0]
        fn f16_scale(&mut self) -> u16 {
            let sign = ((self.next() & 1) as u16) << 15;
            let exp = (10u16 + (self.next() % 6) as u16) << 10; // 2^-5 .. 2^0
            let man = (self.next() & 0x3FF) as u16;
            sign | exp | man
        }
    }

    fn make_q8k_vec(rng: &mut Rng, nb: usize) -> Vec<BlockQ8K> {
        let mut v = Vec::with_capacity(nb);
        for _ in 0..nb {
            let mut qs = [0i8; QK_K];
            let mut bsums = [0i16; QK_K / 16];
            for j in 0..QK_K {
                let q = (rng.i8() / 2).clamp(-64, 63);
                qs[j] = q;
                bsums[j / 16] += q as i16;
            }
            let d = ((rng.next() % 200) as f32 - 100.0) * 0.0035;
            v.push(BlockQ8K { d, qs, bsums });
        }
        v
    }

    fn make_q8_0_vec(rng: &mut Rng, nb: usize) -> Vec<BlockQ8_0> {
        let mut v = Vec::with_capacity(nb);
        for _ in 0..nb {
            let mut qs = [0i8; QK8_0];
            for q in &mut qs {
                *q = (rng.i8() / 2).clamp(-64, 63);
            }
            v.push(BlockQ8_0 {
                d: rng.f16_scale(),
                qs,
            });
        }
        v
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

    fn ref_dot_q4_k(x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
        let mut sum = 0.0f64;
        for (bx, by) in x.iter().zip(y.iter()) {
            let d = (by.d as f64) * (unsafe { asm_f16_to_f32(bx.d) } as f64);
            let dmin = (by.d as f64) * (unsafe { asm_f16_to_f32(bx.dmin) } as f64);
            let mut is = 0usize;
            for j in 0..4 {
                let (sc0, m0) = get_scale_min_k4_ref(is, &bx.scales);
                let (sc1, m1) = get_scale_min_k4_ref(is + 1, &bx.scales);
                is += 2;
                let mut s0 = 0i64;
                let mut s1 = 0i64;
                let mut b0 = 0i64;
                let mut b1 = 0i64;
                for l in 0..32 {
                    let byte = bx.qs[j * 32 + l];
                    let q0 = (byte & 0xF) as i64;
                    let q1 = (byte >> 4) as i64;
                    let y0 = by.qs[j * 64 + l] as i64;
                    let y1 = by.qs[j * 64 + 32 + l] as i64;
                    s0 += q0 * y0;
                    s1 += q1 * y1;
                    b0 += y0;
                    b1 += y1;
                }
                sum += d * ((sc0 as i64 * s0 + sc1 as i64 * s1) as f64)
                    - dmin * ((m0 as i64 * b0 + m1 as i64 * b1) as f64);
            }
        }
        sum as f32
    }

    fn ref_dot_q5_k(x: &[BlockQ5K], y: &[BlockQ8K]) -> f32 {
        let mut sum = 0.0f64;
        for (bx, by) in x.iter().zip(y.iter()) {
            let d = (by.d as f64) * (unsafe { asm_f16_to_f32(bx.d) } as f64);
            let dmin = (by.d as f64) * (unsafe { asm_f16_to_f32(bx.dmin) } as f64);
            let mut is = 0usize;
            for j in 0..4 {
                let (sc0, m0) = get_scale_min_k4_ref(is, &bx.scales);
                let (sc1, m1) = get_scale_min_k4_ref(is + 1, &bx.scales);
                let u1 = 1u8 << (2 * j);
                let u2 = 1u8 << (2 * j + 1);
                is += 2;
                let mut s0 = 0i64;
                let mut s1 = 0i64;
                let mut b0 = 0i64;
                let mut b1 = 0i64;
                for l in 0..32 {
                    let byte = bx.qs[j * 32 + l];
                    let h = bx.qh[l];
                    let q0 = ((byte & 0xF) + if (h & u1) != 0 { 16 } else { 0 }) as i64;
                    let q1 = ((byte >> 4) + if (h & u2) != 0 { 16 } else { 0 }) as i64;
                    let y0 = by.qs[j * 64 + l] as i64;
                    let y1 = by.qs[j * 64 + 32 + l] as i64;
                    s0 += q0 * y0;
                    s1 += q1 * y1;
                    b0 += y0;
                    b1 += y1;
                }
                sum += d * ((sc0 as i64 * s0 + sc1 as i64 * s1) as f64)
                    - dmin * ((m0 as i64 * b0 + m1 as i64 * b1) as f64);
            }
        }
        sum as f32
    }

    fn ref_dot_q6_k(x: &[BlockQ6K], y: &[BlockQ8K]) -> f32 {
        let mut sum = 0.0f64;
        for (bx, by) in x.iter().zip(y.iter()) {
            let d = (by.d as f64) * (unsafe { asm_f16_to_f32(bx.d) } as f64);
            let mut isumi = 0i64;
            for half in 0..2 {
                let ql = &bx.ql[half * 64..];
                let qh = &bx.qh[half * 32..];
                let sc = &bx.scales[half * 8..];
                let q8 = &by.qs[half * 128..];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = (((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i64) - 32;
                    let q2 = (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i64) - 32;
                    let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i64) - 32;
                    let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i64) - 32;
                    isumi += (sc[is + 0] as i64) * q1 * (q8[l + 0] as i64);
                    isumi += (sc[is + 2] as i64) * q2 * (q8[l + 32] as i64);
                    isumi += (sc[is + 4] as i64) * q3 * (q8[l + 64] as i64);
                    isumi += (sc[is + 6] as i64) * q4 * (q8[l + 96] as i64);
                }
            }
            sum += d * (isumi as f64);
        }
        sum as f32
    }

    fn ref_dot_iq4_xs(x: &[BlockIQ4XS], y: &[BlockQ8K]) -> f32 {
        let mut sum = 0.0f64;
        for (bx, by) in x.iter().zip(y.iter()) {
            let d = (by.d as f64) * (unsafe { asm_f16_to_f32(bx.d) } as f64);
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
            sum += d * (isumi as f64);
        }
        sum as f32
    }

    fn ref_dot_iq4_nl(x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
        let mut sum = 0.0f64;
        for (bx, by) in x.iter().zip(y.iter()) {
            let d = (unsafe { asm_f16_to_f32(bx.d) } as f64)
                * (unsafe { asm_f16_to_f32(by.d) } as f64);
            let mut s = 0i64;
            for j in 0..16 {
                s += (KVALUES_IQ4NL[(bx.qs[j] & 0xF) as usize] as i64) * (by.qs[j] as i64);
                s += (KVALUES_IQ4NL[(bx.qs[j] >> 4) as usize] as i64) * (by.qs[j + 16] as i64);
            }
            sum += d * (s as f64);
        }
        sum as f32
    }

    fn ref_dot_q8_0(x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
        let mut sum = 0.0f64;
        for (bx, by) in x.iter().zip(y.iter()) {
            let d = (unsafe { asm_f16_to_f32(bx.d) } as f64)
                * (unsafe { asm_f16_to_f32(by.d) } as f64);
            let mut s = 0i64;
            for j in 0..QK8_0 {
                s += (bx.qs[j] as i64) * (by.qs[j] as i64);
            }
            sum += d * (s as f64);
        }
        sum as f32
    }

    fn assert_close(got: f32, want: f32, name: &str) {
        let tol = 1e-4f32.max(want.abs() * 1e-5);
        assert!(
            (got - want).abs() <= tol,
            "{}: got {} vs want {} (diff {}, tol {})",
            name,
            got,
            want,
            (got - want).abs(),
            tol
        );
    }

    #[test]
    fn test_all_x4_quant_kernels_qwen4_shapes() {
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
        const N: usize = 2048; // Qwen4 n_embd = 2048
        const NB_K: usize = N / QK_K;
        const NB_32: usize = N / QK8_0;

        let y_q8k = make_q8k_vec(&mut rng, NB_K);
        let y_q80 = make_q8_0_vec(&mut rng, NB_32);

        // 1. Q4_K x4
        let mut w_q4k = Vec::with_capacity(4 * NB_K);
        for _ in 0..(4 * NB_K) {
            let mut scales = [0u8; 12];
            for b in &mut scales {
                *b = rng.byte();
            }
            let mut qs = [0u8; QK_K / 2];
            for b in &mut qs {
                *b = rng.byte();
            }
            w_q4k.push(BlockQ4K {
                d: rng.f16_scale(),
                dmin: rng.f16_scale(),
                scales,
                qs,
            });
        }
        let mut out = [0.0f32; 4];
        unsafe {
            mk12_dot_q4_K_q8_K_x4(
                N as i32,
                out.as_mut_ptr(),
                w_q4k.as_ptr() as *const c_void,
                NB_K * core::mem::size_of::<BlockQ4K>(),
                y_q8k.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            assert_close(out[r], ref_dot_q4_k(&w_q4k[r * NB_K..(r + 1) * NB_K], &y_q8k), "Q4_K_x4");
        }

        // 2. Q5_K x4
        let mut w_q5k = Vec::with_capacity(4 * NB_K);
        for _ in 0..(4 * NB_K) {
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
            w_q5k.push(BlockQ5K {
                d: rng.f16_scale(),
                dmin: rng.f16_scale(),
                scales,
                qh,
                qs,
            });
        }
        unsafe {
            mk12_dot_q5_K_q8_K_x4(
                N as i32,
                out.as_mut_ptr(),
                w_q5k.as_ptr() as *const c_void,
                NB_K * core::mem::size_of::<BlockQ5K>(),
                y_q8k.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            assert_close(out[r], ref_dot_q5_k(&w_q5k[r * NB_K..(r + 1) * NB_K], &y_q8k), "Q5_K_x4");
        }

        // 3. Q6_K x4
        let mut w_q6k = Vec::with_capacity(4 * NB_K);
        for _ in 0..(4 * NB_K) {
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
            w_q6k.push(BlockQ6K {
                ql,
                qh,
                scales,
                d: rng.f16_scale(),
            });
        }
        unsafe {
            mk12_dot_q6_K_q8_K_x4(
                N as i32,
                out.as_mut_ptr(),
                w_q6k.as_ptr() as *const c_void,
                NB_K * core::mem::size_of::<BlockQ6K>(),
                y_q8k.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            assert_close(out[r], ref_dot_q6_k(&w_q6k[r * NB_K..(r + 1) * NB_K], &y_q8k), "Q6_K_x4");
        }

        // 4. IQ4_XS x4
        let mut w_iq4xs = Vec::with_capacity(4 * NB_K);
        for _ in 0..(4 * NB_K) {
            let mut scales_l = [0u8; QK_K / 64];
            for b in &mut scales_l {
                *b = rng.byte();
            }
            let mut qs = [0u8; QK_K / 2];
            for b in &mut qs {
                *b = rng.byte();
            }
            w_iq4xs.push(BlockIQ4XS {
                d: rng.f16_scale(),
                scales_h: rng.next() as u16,
                scales_l,
                qs,
            });
        }
        unsafe {
            mk12_dot_iq4_xs_q8_K_x4(
                N as i32,
                out.as_mut_ptr(),
                w_iq4xs.as_ptr() as *const c_void,
                NB_K * core::mem::size_of::<BlockIQ4XS>(),
                y_q8k.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            assert_close(
                out[r],
                ref_dot_iq4_xs(&w_iq4xs[r * NB_K..(r + 1) * NB_K], &y_q8k),
                "IQ4_XS_x4",
            );
        }

        // 5. IQ4_NL x4
        let mut w_iq4nl = Vec::with_capacity(4 * NB_32);
        for _ in 0..(4 * NB_32) {
            let mut qs = [0u8; QK4_NL / 2];
            for b in &mut qs {
                *b = rng.byte();
            }
            w_iq4nl.push(BlockIQ4NL {
                d: rng.f16_scale(),
                qs,
            });
        }
        unsafe {
            mk12_dot_iq4_nl_q8_0_x4(
                N as i32,
                out.as_mut_ptr(),
                w_iq4nl.as_ptr() as *const c_void,
                NB_32 * core::mem::size_of::<BlockIQ4NL>(),
                y_q80.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            assert_close(
                out[r],
                ref_dot_iq4_nl(&w_iq4nl[r * NB_32..(r + 1) * NB_32], &y_q80),
                "IQ4_NL_x4",
            );
        }

        // 6. Q8_0 x4 (inline ASM core)
        let w_q80 = make_q8_0_vec(&mut rng, 4 * NB_32);
        unsafe {
            mk12_dot_q8_0_q8_0_x4(
                N as i32,
                out.as_mut_ptr(),
                w_q80.as_ptr() as *const c_void,
                NB_32 * core::mem::size_of::<BlockQ8_0>(),
                y_q80.as_ptr() as *const c_void,
            );
        }
        for r in 0..4 {
            assert_close(
                out[r],
                ref_dot_q8_0(&w_q80[r * NB_32..(r + 1) * NB_32], &y_q80),
                "Q8_0_x4_asm",
            );
        }
    }

    #[test]
    fn test_ple_dequant_bit_exact_and_gather() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF0);
        const HEAD_DIM: usize = 64; // 2 IQ4_NL blocks per head
        const N_HEADS: usize = 16;
        const TABLE_ROWS: usize = 256;
        const BLOCKS_PER_ROW: usize = HEAD_DIM / QK4_NL;

        let mut table = Vec::with_capacity(TABLE_ROWS * BLOCKS_PER_ROW);
        for _ in 0..(TABLE_ROWS * BLOCKS_PER_ROW) {
            let mut qs = [0u8; QK4_NL / 2];
            for b in &mut qs {
                *b = rng.byte();
            }
            table.push(BlockIQ4NL {
                d: rng.f16_scale(),
                qs,
            });
        }
        let indices: Vec<i64> = (0..N_HEADS).map(|h| ((h * 13 + 7) % TABLE_ROWS) as i64).collect();
        let mut got = vec![0.0f32; N_HEADS * HEAD_DIM];
        let row_bytes = BLOCKS_PER_ROW * core::mem::size_of::<BlockIQ4NL>();

        let handled = unsafe {
            mk12_ple_gather_dequant(
                20, // IQ4_NL
                table.as_ptr() as *const u8,
                row_bytes,
                indices.as_ptr(),
                N_HEADS,
                HEAD_DIM,
                got.as_mut_ptr(),
            )
        };
        assert_eq!(handled, 1);

        // Verify 0-ULP bit-for-bit parity against scalar dequant_iq4_nl
        for h in 0..N_HEADS {
            let row = &table[(indices[h] as usize) * BLOCKS_PER_ROW..];
            for b in 0..BLOCKS_PER_ROW {
                let d = unsafe { asm_f16_to_f32(row[b].d) };
                for j in 0..16 {
                    let want0 = d * (KVALUES_IQ4NL[(row[b].qs[j] & 0xF) as usize] as f32);
                    let want1 = d * (KVALUES_IQ4NL[(row[b].qs[j] >> 4) as usize] as f32);
                    let got0 = got[h * HEAD_DIM + b * 32 + j];
                    let got1 = got[h * HEAD_DIM + b * 32 + j + 16];
                    assert_eq!(got0.to_bits(), want0.to_bits(), "IQ4_NL bit mismatch lo");
                    assert_eq!(got1.to_bits(), want1.to_bits(), "IQ4_NL bit mismatch hi");
                }
            }
        }
    }

    #[test]
    fn test_swiglu_clamp_avx2_accuracy() {
        let mut rng = Rng(0xFACE_B00C_1234_5678);
        const N: usize = 512; // Qwen4 n_ff = 512
        let mut gate = vec![0.0f32; N];
        let mut up = vec![0.0f32; N];
        let mut dst = vec![0.0f32; N];
        for i in 0..N {
            gate[i] = ((rng.next() % 20000) as f32 - 10000.0) * 0.002; // [-20, 20]
            up[i] = ((rng.next() % 20000) as f32 - 10000.0) * 0.002;
        }
        let limit = 7.0f32;
        unsafe {
            mk12_swiglu_clamp_f32(gate.as_ptr(), up.as_ptr(), dst.as_mut_ptr(), N as i32, limit);
        }
        let mut max_err = 0.0f32;
        for i in 0..N {
            let g = gate[i].min(limit);
            let u = up[i].clamp(-limit, limit);
            let want = (g / (1.0 + (-g).exp())) * u;
            let err = (dst[i] - want).abs();
            if err > max_err {
                max_err = err;
            }
            assert!(
                err <= 2e-5 * want.abs().max(1.0),
                "SwiGLU mismatch at {}: got {} want {} err {}",
                i,
                dst[i],
                want,
                err
            );
        }
        eprintln!("mk12_swiglu_clamp_f32 max_abs_err = {:.2e}", max_err);
    }

    #[test]
    fn test_zen3_12core_pool_correctness_and_latency() {
        let pool = mk12_pool_create(12);
        assert_eq!(unsafe { mk12_pool_threads(pool) }, 12);

        extern "C" fn add_task(i: i32, ctx: *mut c_void) {
            let sum = unsafe { &*(ctx as *const AtomicI64) };
            sum.fetch_add((i as i64) + 1, Ordering::Relaxed);
        }

        let sum = AtomicI64::new(0);
        // Warmup + stress 200 batches of 128 tasks (typical Qwen4 MoE layer dispatch)
        let t0 = Instant::now();
        for _ in 0..200 {
            unsafe {
                mk12_pool_run(pool, 128, add_task, &sum as *const AtomicI64 as *mut c_void);
            }
        }
        let us_per_batch = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
        let expected = 200i64 * (128 * 129 / 2);
        assert_eq!(sum.load(Ordering::SeqCst), expected);
        eprintln!("Zen 3 12-core CCD-pinned pool dispatch: {:.2} us / 128-task batch", us_per_batch);

        unsafe { mk12_pool_destroy(pool) };
    }

    #[test]
    fn test_route_top8_and_argmax_248k_parity_and_speed() {
        let mut rng = Rng(0x7777_8888_9999_AAAA);

        // 1. Qwen4 MoE route: 256 experts, top-8 vs scalar reference
        const NE: usize = 256;
        const NU: usize = 8;
        let mut logits = [0.0f32; NE];
        for v in &mut logits {
            *v = ((rng.next() % 20000) as f32 - 10000.0) * 0.001;
        }
        let mut ids_simd = [0i32; NU];
        let mut w_simd = [0.0f32; NU];
        let mut probs_simd = [0.0f32; NE];
        unsafe {
            mk12_route_top_k_avx2(
                logits.as_ptr(),
                NE as i32,
                NU as i32,
                ids_simd.as_mut_ptr(),
                w_simd.as_mut_ptr(),
                probs_simd.as_mut_ptr(),
            );
        }

        // Exact scalar reference matching qwen4.cpp
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs_ref = [0.0f32; NE];
        let mut all = 0.0f64;
        for e in 0..NE {
            let p = (logits[e] - mx).exp();
            probs_ref[e] = p;
            all += p as f64;
        }
        let inv = (1.0 / all) as f32;
        let mut ids_ref = [0i32; NU];
        let mut w_ref = [0.0f32; NU];
        let mut sum = 0.0f32;
        for k in 0..NU {
            let mut best = 0usize;
            for e in 1..NE {
                if probs_ref[e] > probs_ref[best] {
                    best = e;
                }
            }
            ids_ref[k] = best as i32;
            w_ref[k] = probs_ref[best] * inv;
            sum += w_ref[k];
            probs_ref[best] = -1.0;
        }
        let denom = sum.max(6.103_515_6e-5);
        for k in 0..NU {
            w_ref[k] /= denom;
        }
        assert_eq!(ids_simd, ids_ref, "route top-8 expert IDs mismatch");
        for k in 0..NU {
            assert!(
                (w_simd[k] - w_ref[k]).abs() < 1e-6,
                "route weight {} mismatch: {} vs {}",
                k,
                w_simd[k],
                w_ref[k]
            );
        }

        // Benchmark 40 layers of route (1 full token)
        let t0 = Instant::now();
        for _ in 0..1000 {
            for _ in 0..40 {
                unsafe {
                    mk12_route_top_k_avx2(
                        logits.as_ptr(),
                        NE as i32,
                        NU as i32,
                        ids_simd.as_mut_ptr(),
                        w_simd.as_mut_ptr(),
                        probs_simd.as_mut_ptr(),
                    );
                }
            }
        }
        let route_us_per_tok = t0.elapsed().as_secs_f64() * 1e6 / 1000.0;
        eprintln!("mk12_route_top_k_avx2 (40 layers / token): {:.2} us/token", route_us_per_tok);

        // 2. Qwen4 248,320-vocab argmax parity (including tie-breaking) & latency
        const VOCAB: usize = 248_320;
        let mut vlogits = vec![-10.0f32; VOCAB];
        for v in &mut vlogits {
            *v = ((rng.next() % 10000) as f32 - 5000.0) * 0.002;
        }
        vlogits[123_456] = 42.5;
        vlogits[200_001] = 42.5; // tie: must return first occurrence 123_456!
        let got_idx = unsafe { mk12_argmax_f32_avx2(vlogits.as_ptr(), VOCAB as i32) };
        assert_eq!(got_idx, 123_456);

        let t1 = Instant::now();
        let mut sink = 0i32;
        for _ in 0..200 {
            sink ^= unsafe { mk12_argmax_f32_avx2(vlogits.as_ptr(), VOCAB as i32) };
        }
        let argmax_us = t1.elapsed().as_secs_f64() * 1e6 / 200.0;
        assert_eq!(sink, 0);
        eprintln!("mk12_argmax_f32_avx2 (248,320 vocab): {:.2} us/token", argmax_us);

        // 2b. Qwen4 248,320-vocab top-20 SIMD filter-scan parity (including ties) & latency
        const TOPK: usize = 20;
        vlogits[50_000] = 42.5; // earlier tie
        vlogits[10] = 41.0;
        vlogits[248_319] = 41.0; // tail tie
        let mut simd_ids = [0i32; TOPK];
        let mut simd_vals = [0.0f32; TOPK];
        let got_k = unsafe {
            mk12_topk_f32_avx2(
                vlogits.as_ptr(),
                VOCAB as i32,
                TOPK as i32,
                simd_ids.as_mut_ptr(),
                simd_vals.as_mut_ptr(),
            )
        };
        assert_eq!(got_k, TOPK as i32);

        let mut ref_pairs: Vec<(f32, i32)> = vlogits
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as i32))
            .collect();
        ref_pairs.sort_by(|a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });
        for j in 0..TOPK {
            assert_eq!(
                simd_ids[j], ref_pairs[j].1,
                "topk id mismatch at rank {}: got {} vs ref {}",
                j, simd_ids[j], ref_pairs[j].1
            );
            assert_eq!(
                simd_vals[j].to_bits(),
                ref_pairs[j].0.to_bits(),
                "topk logit mismatch at rank {}",
                j
            );
        }
        let t_tk = Instant::now();
        for _ in 0..200 {
            unsafe {
                mk12_topk_f32_avx2(
                    vlogits.as_ptr(),
                    VOCAB as i32,
                    TOPK as i32,
                    simd_ids.as_mut_ptr(),
                    simd_vals.as_mut_ptr(),
                );
            }
        }
        let topk_us = t_tk.elapsed().as_secs_f64() * 1e6 / 200.0;
        eprintln!("mk12_topk_f32_avx2 (248,320 vocab, top-20): {:.2} us/token", topk_us);

        // 3. Aside thread correctness & handoff latency
        let aside = mk12_aside_create();
        extern "C" fn bump(ctx: *mut c_void) {
            let a = unsafe { &*(ctx as *const AtomicI64) };
            a.fetch_add(1, Ordering::Relaxed);
        }
        let cnt = AtomicI64::new(0);
        let t2 = Instant::now();
        for _ in 0..200 {
            unsafe {
                mk12_aside_start(aside, bump, &cnt as *const AtomicI64 as *mut c_void);
                mk12_aside_finish(aside);
            }
        }
        let aside_us = t2.elapsed().as_secs_f64() * 1e6 / 200.0;
        assert_eq!(cnt.load(Ordering::SeqCst), 200);
        eprintln!("mk12_aside round-trip handoff: {:.2} us", aside_us);
        unsafe { mk12_aside_destroy(aside) };
    }
}
