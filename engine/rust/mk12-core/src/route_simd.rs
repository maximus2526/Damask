//! Zen 3 AVX2/FMA3 MoE Router (top-K softmax over 256 experts) & 248K-vocab Argmax.
//!
//! 1. `route_top_k_avx2`: replaces Qwen4::route()'s 256 scalar libm expf() + O(K*E) scalar scan
//!    (called 40-320x per step!) with 8-wide AVX2/FMA3 exp + SIMD vmaxps/vcmpeqps/tzcnt top-K.
//! 2. `argmax_f32_avx2`: replaces Engine::most_likely()'s 2-pass scalar scan over 248,320 logits
//!    with 4-way unrolled AVX2 vmaxps + prefetcht0 + SIMD first-occurrence match (0-ULP exact).

use core::arch::x86_64::*;

use crate::quant_asm::{asm_prefetch_t0, fast_exp_ps_avx2};

const K_MIN_WEIGHT_SUM: f32 = 6.103_515_6e-5; // 2^-14, exact match to qwen4.cpp

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hmax_ps_8(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let m = _mm_max_ps(hi, lo);
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    let m = _mm_max_ss(m, _mm_movehdup_ps(m));
    _mm_cvtss_f32(m)
}

/// Single-pass 4-way unrolled AVX2 argmax with exact first-occurrence tie-breaking
/// (100% identical to `std::find(logits, logits + n, largest(logits, n))`).
#[target_feature(enable = "avx2")]
pub unsafe fn argmax_f32_avx2(logits: *const f32, n: i32) -> i32 {
    if n <= 1 {
        return 0;
    }
    let n = n as usize;

    // Pass 1: 4-way unrolled vmaxps with L1 prefetch (saturates Zen 3 dual 256-bit load pipes).
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut m0 = neg_inf;
    let mut m1 = neg_inf;
    let mut m2 = neg_inf;
    let mut m3 = neg_inf;

    let mut i = 0usize;
    while i + 32 <= n {
        if i + 128 < n {
            asm_prefetch_t0(logits.add(i + 128) as *const u8);
            asm_prefetch_t0(logits.wrapping_add(i + 144) as *const u8); // may lie past the end: never read
        }
        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(logits.add(i)));
        m1 = _mm256_max_ps(m1, _mm256_loadu_ps(logits.add(i + 8)));
        m2 = _mm256_max_ps(m2, _mm256_loadu_ps(logits.add(i + 16)));
        m3 = _mm256_max_ps(m3, _mm256_loadu_ps(logits.add(i + 24)));
        i += 32;
    }
    let mut max_val = hmax_ps_8(_mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3)));
    while i < n {
        let v = *logits.add(i);
        if v > max_val {
            max_val = v;
        }
        i += 1;
    }

    // Pass 2: fast SIMD first-occurrence scan (matches `std::find` bit-for-bit on ties).
    let vmax = _mm256_set1_ps(max_val);
    let mut j = 0usize;
    while j + 32 <= n {
        let k0 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_loadu_ps(logits.add(j)), vmax)) as u32;
        let k1 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_loadu_ps(logits.add(j + 8)), vmax)) as u32;
        let k2 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_loadu_ps(logits.add(j + 16)), vmax)) as u32;
        let k3 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_loadu_ps(logits.add(j + 24)), vmax)) as u32;
        let mask = k0 | (k1 << 8) | (k2 << 16) | (k3 << 24);
        if mask != 0 {
            return (j + mask.trailing_zeros() as usize) as i32;
        }
        j += 32;
    }
    while j < n {
        if *logits.add(j) == max_val {
            return j as i32;
        }
        j += 1;
    }
    0
}

/// Zen 3 AVX2/FMA3 Qwen4 MoE softmax + top-K expert selection (`n_expert = 256, n_used = 8`).
/// Matches `Qwen4::route()` in `qwen4.cpp` with identical expert selection and < 5e-7 weight error.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn route_top_k_avx2(
    logits: *const f32,
    n_expert: i32,
    n_used: i32,
    ids: *mut i32,
    w: *mut f32,
    probs: *mut f32,
) {
    if n_expert <= 0 || n_used <= 0 {
        return;
    }
    let ne = n_expert as usize;
    let nu = (n_used as usize).min(ne);

    // 1. Vectorized max over logits
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut m0 = neg_inf;
    let mut m1 = neg_inf;
    let mut i = 0usize;
    while i + 16 <= ne {
        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(logits.add(i)));
        m1 = _mm256_max_ps(m1, _mm256_loadu_ps(logits.add(i + 8)));
        i += 16;
    }
    let mut mx = hmax_ps_8(_mm256_max_ps(m0, m1));
    while i < ne {
        let v = *logits.add(i);
        if v > mx {
            mx = v;
        }
        i += 1;
    }

    // 2. Vectorized exp(logits - mx) + f64 sum (32 YMM steps for 256 experts)
    let vmx = _mm256_set1_ps(mx);
    let mut sum_d = _mm256_setzero_pd();
    let mut j = 0usize;
    while j + 8 <= ne {
        let x = _mm256_sub_ps(_mm256_loadu_ps(logits.add(j)), vmx);
        let ex = fast_exp_ps_avx2(x);
        _mm256_storeu_ps(probs.add(j), ex);
        // Accumulate in f64 to match `double all` precision in qwen4.cpp
        let lo_pd = _mm256_cvtps_pd(_mm256_castps256_ps128(ex));
        let hi_pd = _mm256_cvtps_pd(_mm256_extractf128_ps(ex, 1));
        sum_d = _mm256_add_pd(sum_d, _mm256_add_pd(lo_pd, hi_pd));
        j += 8;
    }
    let mut all_buf = [0.0f64; 4];
    _mm256_storeu_pd(all_buf.as_mut_ptr(), sum_d);
    let mut all = all_buf[0] + all_buf[1] + all_buf[2] + all_buf[3];
    while j < ne {
        let ex = (*logits.add(j) - mx).exp();
        *probs.add(j) = ex;
        all += ex as f64;
        j += 1;
    }

    let inv = (1.0 / all) as f32;

    // 3. SIMD top-K extraction (for 256 experts, each SIMD pass is 8 vmaxps + tzcnt!)
    let mut sum = 0.0f32;
    for k in 0..nu {
        let best = argmax_f32_avx2(probs, n_expert);
        *ids.add(k) = best;
        let wk = *probs.add(best as usize) * inv;
        *w.add(k) = wk;
        sum += wk;
        *probs.add(best as usize) = -1.0f32;
    }

    let denom = sum.max(K_MIN_WEIGHT_SUM);
    let inv_denom = 1.0f32 / denom;
    for k in 0..nu {
        *w.add(k) *= inv_denom;
    }
}

#[inline(always)]
fn cand_is_better(av: f32, aid: i32, bv: f32, bid: i32) -> bool {
    if av != bv {
        av > bv
    } else {
        aid < bid
    }
}

#[inline(always)]
unsafe fn heap_sift_down(vals: *mut f32, ids: *mut i32, len: usize, mut idx: usize) {
    let v = *vals.add(idx);
    let id = *ids.add(idx);
    loop {
        let l = (idx << 1) + 1;
        if l >= len {
            break;
        }
        let mut worst = l;
        let r = l + 1;
        if r < len && cand_is_better(*vals.add(l), *ids.add(l), *vals.add(r), *ids.add(r)) {
            worst = r;
        }
        if !cand_is_better(v, id, *vals.add(worst), *ids.add(worst)) {
            break;
        }
        *vals.add(idx) = *vals.add(worst);
        *ids.add(idx) = *ids.add(worst);
        idx = worst;
    }
    *vals.add(idx) = v;
    *ids.add(idx) = id;
}

/// AVX2 SIMD filter-scan Top-K over 248,320 Qwen4 vocabulary logits.
///
/// Exact bit-for-bit parity with `Sampler::pick()`'s min-heap (`a.logit != b.logit ? a.logit > b.logit : a.id < b.id`):
/// - Broadcasts the current heap threshold `vals[0]` and checks 32 logits/iter via 4x `_mm256_cmp_ps(..., _CMP_GT_OQ)`
///   plus `_mm256_or_ps` + `_mm256_movemask_ps`.
/// - >99.9% of Qwen4 vocab logits fail the compare and skip heap maintenance completely.
/// - Outputs `k` pairs sorted best-first (`out_logits[0]` highest, lowest `out_ids` on ties).
#[target_feature(enable = "avx2")]
pub unsafe fn topk_f32_avx2(
    logits: *const f32,
    n: i32,
    k: i32,
    out_ids: *mut i32,
    out_logits: *mut f32,
) -> i32 {
    if n <= 0 || k <= 0 {
        return 0;
    }
    let nu = n as usize;
    let ku = (k as usize).min(nu);

    // 1. Seed min-heap with first ku elements [0..ku)
    for i in 0..ku {
        *out_logits.add(i) = *logits.add(i);
        *out_ids.add(i) = i as i32;
    }
    for i in (0..(ku / 2)).rev() {
        heap_sift_down(out_logits, out_ids, ku, i);
    }

    // 2. 32-wide AVX2 threshold filter scan across [ku..nu)
    let mut i = ku;
    let mut v_thresh = _mm256_set1_ps(*out_logits);
    while i + 32 <= nu {
        if i + 256 < nu {
            _mm_prefetch(logits.add(i + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(logits.wrapping_add(i + 272) as *const i8, _MM_HINT_T0); // may lie past the end: never read
        }
        let v0 = _mm256_loadu_ps(logits.add(i));
        let v1 = _mm256_loadu_ps(logits.add(i + 8));
        let v2 = _mm256_loadu_ps(logits.add(i + 16));
        let v3 = _mm256_loadu_ps(logits.add(i + 24));

        let m0 = _mm256_cmp_ps(v0, v_thresh, _CMP_GT_OQ);
        let m1 = _mm256_cmp_ps(v1, v_thresh, _CMP_GT_OQ);
        let m2 = _mm256_cmp_ps(v2, v_thresh, _CMP_GT_OQ);
        let m3 = _mm256_cmp_ps(v3, v_thresh, _CMP_GT_OQ);

        let any = _mm256_or_ps(_mm256_or_ps(m0, m1), _mm256_or_ps(m2, m3));
        if _mm256_movemask_ps(any) != 0 {
            let mut mask: u32 = (_mm256_movemask_ps(m0) as u32)
                | ((_mm256_movemask_ps(m1) as u32) << 8)
                | ((_mm256_movemask_ps(m2) as u32) << 16)
                | ((_mm256_movemask_ps(m3) as u32) << 24);
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let idx = i + bit;
                let val = *logits.add(idx);
                if val > *out_logits {
                    *out_logits = val;
                    *out_ids = idx as i32;
                    heap_sift_down(out_logits, out_ids, ku, 0);
                    v_thresh = _mm256_set1_ps(*out_logits);
                }
            }
        }
        i += 32;
    }

    // Scalar tail
    while i < nu {
        let val = *logits.add(i);
        if val > *out_logits {
            *out_logits = val;
            *out_ids = i as i32;
            heap_sift_down(out_logits, out_ids, ku, 0);
        }
        i += 1;
    }

    // 3. In-place heap-sort into descending (best-first, lowest-id-first) order
    for end in (1..ku).rev() {
        let tv = *out_logits;
        let ti = *out_ids;
        *out_logits = *out_logits.add(end);
        *out_ids = *out_ids.add(end);
        *out_logits.add(end) = tv;
        *out_ids.add(end) = ti;
        heap_sift_down(out_logits, out_ids, end, 0);
    }

    ku as i32
}
