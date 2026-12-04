//! Thorough integration tests for MK-12Strata AVX2/FMA3 routing, argmax, top-k, and SwiGLU+clamp kernels:
//! - `mk12_route_top_k_avx2`
//! - `mk12_argmax_f32_avx2`
//! - `mk12_topk_f32_avx2`
//! - `mk12_swiglu_clamp_f32`

use mk12_core::{
    mk12_argmax_f32_avx2, mk12_route_top_k_avx2, mk12_swiglu_clamp_f32, mk12_topk_f32_avx2,
};
use std::cmp::Ordering;
use std::ptr;

const K_MIN_WEIGHT_SUM: f64 = 6.103_515_6e-5; // 2^-14, matches route_simd.rs / qwen4.cpp

/// Deterministic xorshift64* PRNG for reproducible tests.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform f32 in [lo, hi).
    fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

// ============================================================================
// Scalar Reference Implementations
// ============================================================================

/// Exact f64 reference for `mk12_route_top_k_avx2`.
fn ref_route_top_k_f64(logits: &[f32], n_used: usize) -> (Vec<i32>, Vec<f32>) {
    let ne = logits.len();
    let mx = logits
        .iter()
        .map(|&v| v as f64)
        .fold(f64::NEG_INFINITY, f64::max);

    let mut probs: Vec<f64> = logits.iter().map(|&v| ((v as f64) - mx).exp()).collect();
    let all: f64 = probs.iter().sum();
    let inv = 1.0 / all;

    let mut ids = Vec::with_capacity(n_used);
    let mut w = Vec::with_capacity(n_used);
    let mut sum = 0.0f64;

    for _ in 0..n_used {
        let mut best = 0usize;
        for e in 1..ne {
            if probs[e] > probs[best] {
                best = e;
            }
        }
        ids.push(best as i32);
        let wk = probs[best] * inv;
        w.push(wk);
        sum += wk;
        probs[best] = -1.0;
    }

    let denom = sum.max(K_MIN_WEIGHT_SUM);
    let w_f32: Vec<f32> = w.into_iter().map(|v| (v / denom) as f32).collect();
    (ids, w_f32)
}

/// Exact scalar reference for `mk12_argmax_f32_avx2` (first occurrence of maximum).
fn ref_argmax(logits: &[f32]) -> i32 {
    if logits.len() <= 1 {
        return 0;
    }
    let mut best_val = f32::NEG_INFINITY;
    for &v in logits {
        if v > best_val {
            best_val = v;
        }
    }
    for (i, &v) in logits.iter().enumerate() {
        if v == best_val {
            return i as i32;
        }
    }
    0
}

#[inline]
fn cand_is_better(av: f32, aid: i32, bv: f32, bid: i32) -> bool {
    if av != bv {
        av > bv
    } else {
        aid < bid
    }
}

fn ref_heap_sift_down(heap: &mut [(f32, i32)], len: usize, mut idx: usize) {
    let item = heap[idx];
    loop {
        let l = (idx << 1) + 1;
        if l >= len {
            break;
        }
        let mut worst = l;
        let r = l + 1;
        if r < len && cand_is_better(heap[l].0, heap[l].1, heap[r].0, heap[r].1) {
            worst = r;
        }
        if !cand_is_better(item.0, item.1, heap[worst].0, heap[worst].1) {
            break;
        }
        heap[idx] = heap[worst];
        idx = worst;
    }
    heap[idx] = item;
}

/// Exact bit-for-bit scalar `Sampler::pick()` min-heap reference for `mk12_topk_f32_avx2`.
fn ref_topk_sampler_heap(logits: &[f32], k: usize) -> Vec<(i32, u32)> {
    let n = logits.len();
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let ku = k.min(n);
    let mut heap: Vec<(f32, i32)> = (0..ku).map(|i| (logits[i], i as i32)).collect();
    for i in (0..(ku / 2)).rev() {
        ref_heap_sift_down(&mut heap, ku, i);
    }
    for (idx, &val) in logits.iter().enumerate().skip(ku) {
        if val > heap[0].0 {
            heap[0] = (val, idx as i32);
            ref_heap_sift_down(&mut heap, ku, 0);
        }
    }
    for end in (1..ku).rev() {
        heap.swap(0, end);
        ref_heap_sift_down(&mut heap, end, 0);
    }
    heap.into_iter().map(|(v, id)| (id, v.to_bits())).collect()
}

/// Exact f64 reference for `silu(min(g, limit)) * clamp(u, -limit, limit)`.
fn ref_swiglu_clamp_f64(g: f32, u: f32, limit: f32) -> f64 {
    let g64 = (g as f64).min(limit as f64);
    let u64 = (u as f64).clamp(-(limit as f64), limit as f64);
    let silu = g64 / (1.0 + (-g64).exp());
    silu * u64
}

// ============================================================================
// 1. mk12_route_top_k_avx2 Tests
// ============================================================================

#[test]
fn test_route_top_k_shapes_and_parity() {
    let mut rng = Rng(0xA1B2_C3D4_E5F6_0708);
    let expert_counts = [1usize, 7, 8, 16, 64, 256, 261];
    let used_counts = [1usize, 4, 8];

    for &ne in &expert_counts {
        for &nu in &used_counts {
            if nu > ne {
                continue;
            }
            for trial in 0..5 {
                let mut logits = vec![0.0f32; ne];
                for v in &mut logits {
                    *v = rng.f32_range(-10.0, 10.0);
                }
                if trial == 0 && ne >= 3 {
                    // Force a slight spacing to avoid accidental near-ties
                    logits[ne / 2] += 1.5;
                }

                let mut ids = vec![-1i32; nu];
                let mut w = vec![0.0f32; nu];
                let mut probs = vec![0.0f32; ne];

                unsafe {
                    mk12_route_top_k_avx2(
                        logits.as_ptr(),
                        ne as i32,
                        nu as i32,
                        ids.as_mut_ptr(),
                        w.as_mut_ptr(),
                        probs.as_mut_ptr(),
                    );
                }

                let (ref_ids, ref_w) = ref_route_top_k_f64(&logits, nu);
                assert_eq!(
                    ids, ref_ids,
                    "top-K IDs mismatch for n_expert={ne}, n_used={nu}, trial={trial}"
                );

                let w_sum: f64 = w.iter().map(|&x| x as f64).sum();
                assert!(
                    (w_sum - 1.0).abs() < 1e-5,
                    "weights sum {w_sum} != 1.0 for n_expert={ne}, n_used={nu}"
                );

                for k in 0..nu {
                    assert!(w[k].is_finite(), "non-finite weight at {k}");
                    let err = (w[k] - ref_w[k]).abs();
                    assert!(
                        err < 2e-6,
                        "weight mismatch at k={k} (ne={ne}, nu={nu}): got {} vs ref {} (err {err})",
                        w[k],
                        ref_w[k]
                    );
                }
            }
        }
    }
}

#[test]
fn test_route_top_k_extreme_logits_and_ties() {
    // Case A: all equal logits (0.0, +80.0, -80.0) -> lowest IDs 0..nu, equal weights 1/nu
    for &val in &[0.0f32, 80.0, -80.0] {
        for &(ne, nu) in &[(8usize, 4usize), (256, 8), (261, 8)] {
            let logits = vec![val; ne];
            let mut ids = vec![-1i32; nu];
            let mut w = vec![0.0f32; nu];
            let mut probs = vec![0.0f32; ne];
            unsafe {
                mk12_route_top_k_avx2(
                    logits.as_ptr(),
                    ne as i32,
                    nu as i32,
                    ids.as_mut_ptr(),
                    w.as_mut_ptr(),
                    probs.as_mut_ptr(),
                );
            }
            let expected_ids: Vec<i32> = (0..nu as i32).collect();
            assert_eq!(ids, expected_ids, "all-equal tie-breaking failed for val={val}, ne={ne}, nu={nu}");
            let expected_w = 1.0f32 / (nu as f32);
            for (k, &wk) in w.iter().enumerate() {
                assert!(wk.is_finite(), "non-finite weight at {k} for val={val}");
                assert!(
                    (wk - expected_w).abs() < 1e-6,
                    "equal-logit weight[{k}]={wk} != {expected_w} (val={val}, ne={ne}, nu={nu})"
                );
            }
            let w_sum: f64 = w.iter().map(|&x| x as f64).sum();
            assert!((w_sum - 1.0).abs() < 1e-5);
        }
    }

    // Case B: single dominant expert (+80.0 vs -80.0 elsewhere)
    {
        let ne = 256usize;
        let nu = 8usize;
        let mut logits = vec![-80.0f32; ne];
        logits[137] = 80.0;
        let mut ids = vec![-1i32; nu];
        let mut w = vec![0.0f32; nu];
        let mut probs = vec![0.0f32; ne];
        unsafe {
            mk12_route_top_k_avx2(
                logits.as_ptr(),
                ne as i32,
                nu as i32,
                ids.as_mut_ptr(),
                w.as_mut_ptr(),
                probs.as_mut_ptr(),
            );
        }
        assert_eq!(ids[0], 137, "dominant expert must be rank 0");
        assert!(w.iter().all(|x| x.is_finite()), "dominant +80/-80 produced non-finite weight: {w:?}");
        assert!(
            (w[0] - 1.0).abs() < 1e-6,
            "dominant weight w[0]={} != 1.0 (all weights: {w:?})",
            w[0]
        );
        let w_sum: f64 = w.iter().map(|&x| x as f64).sum();
        assert!((w_sum - 1.0).abs() < 1e-5, "dominant weight sum {w_sum} != 1.0");
    }

    // Case C: explicit ties across SIMD lane boundaries (indices 7, 8, 255, 256, 260)
    {
        let ne = 261usize;
        let nu = 8usize;
        let mut logits = vec![-10.0f32; ne];
        // Two tied top experts, three tied second-tier experts, plus tail
        logits[256] = 12.5;
        logits[7] = 12.5;
        logits[260] = 9.0;
        logits[15] = 9.0;
        logits[8] = 9.0;
        logits[100] = 5.0;
        logits[50] = 5.0;
        logits[200] = 5.0;
        logits[255] = 5.0;

        let mut ids = vec![-1i32; nu];
        let mut w = vec![0.0f32; nu];
        let mut probs = vec![0.0f32; ne];
        unsafe {
            mk12_route_top_k_avx2(
                logits.as_ptr(),
                ne as i32,
                nu as i32,
                ids.as_mut_ptr(),
                w.as_mut_ptr(),
                probs.as_mut_ptr(),
            );
        }
        let (ref_ids, ref_w) = ref_route_top_k_f64(&logits, nu);
        assert_eq!(ids, ref_ids, "tie-breaking IDs mismatch");
        assert_eq!(ids, vec![7, 256, 8, 15, 260, 50, 100, 200]);
        for k in 0..nu {
            assert!((w[k] - ref_w[k]).abs() < 1e-6);
        }
    }
}

#[test]
fn test_route_top_k_zero_safety() {
    let logits = [1.0f32, 2.0, 3.0, 4.0];
    let mut ids = [99i32; 4];
    let mut w = [99.0f32; 4];
    let mut probs = [99.0f32; 4];

    unsafe {
        mk12_route_top_k_avx2(logits.as_ptr(), 0, 4, ids.as_mut_ptr(), w.as_mut_ptr(), probs.as_mut_ptr());
        mk12_route_top_k_avx2(logits.as_ptr(), 4, 0, ids.as_mut_ptr(), w.as_mut_ptr(), probs.as_mut_ptr());
        mk12_route_top_k_avx2(ptr::null(), 0, 0, ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
    }
    assert_eq!(ids, [99; 4]);
    assert_eq!(w, [99.0; 4]);
    assert_eq!(probs, [99.0; 4]);
}

// ============================================================================
// 2. mk12_argmax_f32_avx2 Tests
// ============================================================================

#[test]
fn test_argmax_sizes_positions_and_extremes() {
    let sizes = [0usize, 1, 7, 8, 9, 31, 32, 33, 65, 248_320];

    for &n in &sizes {
        if n == 0 {
            let idx = unsafe { mk12_argmax_f32_avx2(ptr::null(), 0) };
            assert_eq!(idx, 0);
            let idx_neg = unsafe { mk12_argmax_f32_avx2(ptr::null(), -17) };
            assert_eq!(idx_neg, 0);
            continue;
        }

        // Max at index 0
        let mut buf = vec![-5.0f32; n];
        buf[0] = 3.25;
        assert_eq!(
            unsafe { mk12_argmax_f32_avx2(buf.as_ptr(), n as i32) },
            0,
            "max at 0 failed for n={n}"
        );

        // Max at index n - 1 (tests scalar tail & last lane)
        buf.fill(-5.0);
        buf[n - 1] = 7.5;
        assert_eq!(
            unsafe { mk12_argmax_f32_avx2(buf.as_ptr(), n as i32) },
            (n - 1) as i32,
            "max at n-1 failed for n={n}"
        );

        // Max in SIMD/scalar tail when n > 32
        if n > 32 {
            let tail_start = (n / 32) * 32;
            if tail_start < n {
                buf.fill(-5.0);
                buf[tail_start] = 9.0;
                assert_eq!(
                    unsafe { mk12_argmax_f32_avx2(buf.as_ptr(), n as i32) },
                    tail_start as i32,
                    "max in tail failed for n={n}"
                );
            }
        }

        // All very negative (-1e30) with max at various positions
        buf.fill(-1e30f32);
        assert_eq!(
            unsafe { mk12_argmax_f32_avx2(buf.as_ptr(), n as i32) },
            0,
            "all -1e30 failed for n={n}"
        );
        if n > 1 {
            buf[n - 1] = -1e29f32;
            assert_eq!(
                unsafe { mk12_argmax_f32_avx2(buf.as_ptr(), n as i32) },
                (n - 1) as i32,
                "-1e29 over -1e30 failed for n={n}"
            );
        }

        // -inf mixed with finite (and all -inf)
        buf.fill(f32::NEG_INFINITY);
        assert_eq!(
            unsafe { mk12_argmax_f32_avx2(buf.as_ptr(), n as i32) },
            0,
            "all -inf failed for n={n}"
        );
        if n > 1 {
            let target = n / 2;
            buf[target] = -3.4e38f32;
            assert_eq!(
                unsafe { mk12_argmax_f32_avx2(buf.as_ptr(), n as i32) },
                target as i32,
                "finite over -inf failed for n={n}"
            );
        }
    }
}

#[test]
fn test_argmax_tie_breaking_across_chunks() {
    let mut rng = Rng(0x1122_3344_5566_7788);

    // Exact ties across 8-wide and 32-wide chunk boundaries + tail
    let n = 100usize;
    let base: Vec<f32> = (0..n).map(|_| rng.f32_range(-50.0, 10.0)).collect();

    let tie_sets: &[&[usize]] = &[
        &[0, 8, 16, 24, 32, 64, 99],
        &[7, 8, 31, 32, 63, 64, 96, 99],
        &[31, 32, 95, 96],
        &[64, 72, 80, 99],
        &[97, 98, 99],
    ];

    for &ties in tie_sets {
        let mut buf = base.clone();
        for &idx in ties {
            buf[idx] = 42.125;
        }
        let got = unsafe { mk12_argmax_f32_avx2(buf.as_ptr(), n as i32) };
        let want = ref_argmax(&buf);
        assert_eq!(got, ties[0] as i32, "lowest index tie-break failed for {ties:?}");
        assert_eq!(got, want);
    }

    // Large 248,320 tie test across distant 32-wide chunks
    let mut large = vec![-100.0f32; 248_320];
    for v in &mut large {
        *v = rng.f32_range(-20.0, 20.0);
    }
    large[12_345] = 99.5;
    large[123_456] = 99.5;
    large[248_319] = 99.5;
    assert_eq!(unsafe { mk12_argmax_f32_avx2(large.as_ptr(), large.len() as i32) }, 12_345);
}

// ============================================================================
// 3. mk12_topk_f32_avx2 Tests
// ============================================================================

#[test]
fn test_topk_grid_clamping_and_parity() {
    let mut rng = Rng(0xCAFE_BABE_1357_2468);
    let ks = [1usize, 5, 20, 40, 128];
    let ns = [1usize, 20, 31, 32, 33, 63, 64, 1000, 248_320];

    // Safety on zero / negative n or k
    unsafe {
        assert_eq!(mk12_topk_f32_avx2(ptr::null(), 0, 5, ptr::null_mut(), ptr::null_mut()), 0);
        assert_eq!(mk12_topk_f32_avx2(ptr::null(), -10, 5, ptr::null_mut(), ptr::null_mut()), 0);
        assert_eq!(mk12_topk_f32_avx2(ptr::null(), 10, 0, ptr::null_mut(), ptr::null_mut()), 0);
        assert_eq!(mk12_topk_f32_avx2(ptr::null(), 10, -3, ptr::null_mut(), ptr::null_mut()), 0);
    }

    for &n in &ns {
        let mut logits = vec![0.0f32; n];
        for v in &mut logits {
            *v = rng.f32_range(-30.0, 30.0);
        }
        // Inject a few ties in larger arrays
        if n >= 64 {
            logits[3] = 25.5;
            logits[31] = 25.5;
            logits[32] = 25.5;
            logits[n - 1] = 25.5;
        }

        for &k in &ks {
            let expected_k = k.min(n);
            let mut out_ids = vec![-1i32; expected_k];
            let mut out_logits = vec![0.0f32; expected_k];

            let got_k = unsafe {
                mk12_topk_f32_avx2(
                    logits.as_ptr(),
                    n as i32,
                    k as i32,
                    out_ids.as_mut_ptr(),
                    out_logits.as_mut_ptr(),
                )
            };
            assert_eq!(got_k, expected_k as i32, "returned k mismatch for n={n}, k={k}");

            let ref_res = ref_topk_sampler_heap(&logits, k);
            assert_eq!(ref_res.len(), expected_k);
            for rank in 0..expected_k {
                assert_eq!(
                    (out_ids[rank], out_logits[rank].to_bits()),
                    ref_res[rank],
                    "bit-exact mismatch at rank {rank} for n={n}, k={k}: got ({}, {:#010x}) vs ref ({}, {:#010x})",
                    out_ids[rank],
                    out_logits[rank].to_bits(),
                    ref_res[rank].0,
                    ref_res[rank].1
                );
            }
        }
    }
}

#[test]
fn test_topk_ties_all_equal_and_nan_immunity() {
    // 1. All-equal array (including negative zero / normal values)
    for &n in &[20usize, 31, 32, 33, 64, 200] {
        let k = 20usize;
        let expected_k = k.min(n);
        let logits = vec![-3.5f32; n];
        let mut ids = vec![-1i32; expected_k];
        let mut vals = vec![0.0f32; expected_k];
        let got_k = unsafe {
            mk12_topk_f32_avx2(logits.as_ptr(), n as i32, k as i32, ids.as_mut_ptr(), vals.as_mut_ptr())
        };
        assert_eq!(got_k, expected_k as i32);
        let ref_res = ref_topk_sampler_heap(&logits, k);
        for rank in 0..expected_k {
            assert_eq!(ids[rank], rank as i32, "all-equal must pick lowest IDs");
            assert_eq!((ids[rank], vals[rank].to_bits()), ref_res[rank]);
        }
    }

    // 2. Exact ties at head, middle (across 32-wide chunk boundaries), and scalar tail
    {
        let n = 103usize; // 32 * 3 + 7 scalar tail
        let k = 20usize;
        let mut logits = vec![-50.0f32; n];
        // Head ties
        logits[0] = 10.0;
        logits[1] = 10.0;
        logits[19] = 10.0;
        // Middle ties across 32-wide boundaries
        logits[31] = 10.0;
        logits[32] = 10.0;
        logits[63] = 10.0;
        logits[64] = 10.0;
        // Tail ties
        logits[96] = 10.0;
        logits[100] = 10.0;
        logits[102] = 10.0;
        // Higher ties
        logits[2] = 20.0;
        logits[50] = 20.0;
        logits[101] = 20.0;

        let mut ids = vec![-1i32; k];
        let mut vals = vec![0.0f32; k];
        let got_k = unsafe {
            mk12_topk_f32_avx2(logits.as_ptr(), n as i32, k as i32, ids.as_mut_ptr(), vals.as_mut_ptr())
        };
        assert_eq!(got_k, k as i32);
        let ref_res = ref_topk_sampler_heap(&logits, k);
        let got_pairs: Vec<(i32, u32)> = ids.iter().zip(vals.iter()).map(|(&id, &v)| (id, v.to_bits())).collect();
        assert_eq!(got_pairs, ref_res);

        // Also cross-check against full total_cmp sort
        let mut sorted: Vec<(f32, i32)> = logits.iter().enumerate().map(|(i, &v)| (v, i as i32)).collect();
        sorted.sort_by(|a, b| match b.0.total_cmp(&a.0) {
            Ordering::Equal => a.1.cmp(&b.1),
            ord => ord,
        });
        let sorted_pairs: Vec<(i32, u32)> = sorted.into_iter().take(k).map(|(v, id)| (id, v.to_bits())).collect();
        assert_eq!(got_pairs, sorted_pairs);
    }

    // 3. NaN values interspersed after the initial k elements (must never replace finite elements)
    {
        let mut rng = Rng(0x9876_5432_10FE_DCBA);
        for &(n, k) in &[(65usize, 5usize), (135, 20), (1000, 40)] {
            let mut logits: Vec<f32> = (0..n).map(|_| rng.f32_range(-10.0, 10.0)).collect();
            // Place finite high values after k as well as NaNs in both SIMD chunks and scalar tail
            logits[k + 3] = f32::NAN;
            logits[k + 17] = 55.0;
            logits[n - 1] = f32::NAN;
            logits[n - 2] = 44.0;
            for i in (k..n).step_by(11) {
                if i != k + 17 && i != n - 2 {
                    logits[i] = f32::NAN;
                }
            }

            let mut ids = vec![-1i32; k];
            let mut vals = vec![0.0f32; k];
            let got_k = unsafe {
                mk12_topk_f32_avx2(logits.as_ptr(), n as i32, k as i32, ids.as_mut_ptr(), vals.as_mut_ptr())
            };
            assert_eq!(got_k, k as i32);

            let ref_res = ref_topk_sampler_heap(&logits, k);
            for rank in 0..k {
                assert!(!vals[rank].is_nan(), "NaN leaked into top-k at rank {rank}");
                assert_eq!((ids[rank], vals[rank].to_bits()), ref_res[rank]);
            }
        }
    }
}

// ============================================================================
// 4. mk12_swiglu_clamp_f32 Tests
// ============================================================================

#[test]
fn test_swiglu_clamp_sizes_limits_and_extremes() {
    let mut rng = Rng(0xDEAD_C0DE_FEED_FACE);
    let sizes = [0usize, 1, 7, 8, 9, 31, 512, 2048];
    let limits = [0.0f32, 7.0f32, f32::INFINITY];

    // Negative n safety
    unsafe {
        mk12_swiglu_clamp_f32(ptr::null(), ptr::null(), ptr::null_mut(), -4, 7.0);
    }

    for &limit in &limits {
        for &n in &sizes {
            if n == 0 {
                let mut sentinel = [123.0f32; 4];
                unsafe {
                    mk12_swiglu_clamp_f32(ptr::null(), ptr::null(), sentinel.as_mut_ptr(), 0, limit);
                }
                assert_eq!(sentinel, [123.0; 4]);
                continue;
            }

            let mut gate = vec![0.0f32; n];
            let mut up = vec![0.0f32; n];
            let mut dst = vec![f32::NAN; n];

            for i in 0..n {
                gate[i] = rng.f32_range(-12.0, 12.0);
                up[i] = rng.f32_range(-12.0, 12.0);
            }
            // Inject extreme gate/up values across SIMD lanes and scalar tail
            let extremes = [-100.0f32, 100.0f32, 0.0f32, -88.0, 88.0];
            for i in 0..n.min(extremes.len()) {
                gate[i] = extremes[i];
                up[i] = extremes[(i + 1) % extremes.len()];
            }
            if n > 8 {
                gate[n - 1] = -100.0;
                up[n - 1] = 100.0;
                gate[n - 2] = 100.0;
                up[n - 2] = -100.0;
            }

            unsafe {
                mk12_swiglu_clamp_f32(gate.as_ptr(), up.as_ptr(), dst.as_mut_ptr(), n as i32, limit);
            }

            let mut max_abs_err = 0.0f64;
            for i in 0..n {
                assert!(
                    dst[i].is_finite(),
                    "non-finite dst[{i}]={} for n={n}, limit={limit}, gate={}, up={}",
                    dst[i],
                    gate[i],
                    up[i]
                );
                let want = ref_swiglu_clamp_f64(gate[i], up[i], limit);
                let abs_err = ((dst[i] as f64) - want).abs();
                if abs_err > max_abs_err {
                    max_abs_err = abs_err;
                }
                let tol = 1e-5_f64.max(want.abs() * 2e-5);
                assert!(
                    abs_err <= tol,
                    "swiglu error at i={i} (n={n}, limit={limit}, g={}, u={}): got {} vs want {} (abs_err={abs_err}, tol={tol})",
                    gate[i],
                    up[i],
                    dst[i],
                    want
                );
            }
            if limit == 7.0 {
                assert!(
                    max_abs_err < 1e-5,
                    "max abs error {max_abs_err} >= 1e-5 for n={n}, limit=7.0"
                );
            }
        }
    }
}

#[test]
fn test_swiglu_clamp_extremes_matrix() {
    let vals = [-100.0f32, -20.0, -7.0, -1.0, 0.0, 1.0, 7.0, 20.0, 100.0];
    let mut gate = Vec::new();
    let mut up = Vec::new();
    for &g in &vals {
        for &u in &vals {
            gate.push(g);
            up.push(u);
        }
    }
    let n = gate.len();
    assert_eq!(n, 81); // 8*10 + 1 scalar tail

    for &limit in &[0.0f32, 7.0f32, f32::INFINITY] {
        let mut dst = vec![f32::NAN; n];
        unsafe {
            mk12_swiglu_clamp_f32(gate.as_ptr(), up.as_ptr(), dst.as_mut_ptr(), n as i32, limit);
        }
        for i in 0..n {
            assert!(
                dst[i].is_finite(),
                "non-finite output at {i} (limit={limit}, g={}, u={}): {}",
                gate[i],
                up[i],
                dst[i]
            );
            let want = ref_swiglu_clamp_f64(gate[i], up[i], limit);
            let abs_err = ((dst[i] as f64) - want).abs();
            let tol = 1e-5_f64.max(want.abs() * 2e-5);
            assert!(
                abs_err <= tol,
                "matrix mismatch at {i} (limit={limit}, g={}, u={}): got {} vs want {} (err={abs_err})",
                gate[i],
                up[i],
                dst[i],
                want
            );
        }
    }
}
