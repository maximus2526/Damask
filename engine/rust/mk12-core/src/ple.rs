//! High-MLP PLE (Per-Layer Embedding) n-gram engram lookup & Zen 3 AVX2/F16C dequantizers.
//!
//! Qwen4-35B-A3B stores its 11.52 GiB IQ4_NL (or 21.76 GiB Q8_0) PLE table memory-mapped on NVMe/RAM.
//! Every decode token performs `ple_n_heads` (16) completely random lookups into that 11.52 GiB table.
//!
//! Upstream `qwen4.cpp` did these 16 lookups serially with a scalar C++ dequantizer.
//! Here we:
//! 1. Compute all n-gram hash indices in a tight loop with zero heap allocation.
//! 2. Issue `prefetcht0` for ALL `n_heads` random rows (and secondary cache lines) UP FRONT before
//!    touching head 0, saturating Zen 3's 22-entry Line Fill Buffer (MLP).
//!    `prefetcht0` only helps rows whose pages are already resident: it never faults a page in. On a
//!    32 GB machine the table does not stay resident, so `ple_prefetch_rows` first asks the OS to
//!    page in every row of the step in ONE call (parallel disk reads instead of serial hard faults).
//! 3. Dequantize `IQ4_NL` and `Q8_0` directly into FP32 using 256-bit AVX2 + F16C (`vpshufb`,
//!    `vpmovsxbd`, `vcvtdq2ps`, `vcvtph2ps`, `vmulps`) with 0-ULP bit-exact parity vs scalar.

use core::arch::x86_64::*;

use crate::quant_asm::{
    asm_f16_to_f32, asm_prefetch_t0, BlockIQ4NL, BlockQ8_0, KVALUES_IQ4NL, QK4_NL, QK8_0,
};

/// GGML type IDs matching `strata::quant::Type`
const TYPE_Q8_0: u32 = 8;
const TYPE_IQ4_NL: u32 = 20;

/// Most ranges handed to the OS in one call: 256 entries are 4 KiB of stack (16 tokens x 16 heads).
const PREFETCH_CHUNK: usize = 256;

#[cfg(windows)]
mod os {
    use core::ffi::c_void;

    /// `WIN32_MEMORY_RANGE_ENTRY`
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct MemRange {
        pub addr: *mut c_void,
        pub bytes: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn PrefetchVirtualMemory(
            process: *mut c_void,
            n: usize,
            ranges: *const MemRange,
            flags: u32,
        ) -> i32;
        pub fn GetCurrentProcess() -> *mut c_void;
    }
}

/// Asks the OS to page in `n_rows` random rows of the mapped PLE table in as few calls as possible.
///
/// A decode token reads 16 random 72-byte rows of an 11.52 GiB mapping. Rows whose pages are not
/// resident each take a hard page fault, one after another, on the thread the token waits on.
/// `PrefetchVirtualMemory` issues the reads for all of them at once and returns when they are in
/// memory; for pages already resident it is one cheap system call. Purely advisory: it never
/// changes what is read, and the dequantizers that follow work the same whether or not it ran.
///
/// Returns the number of rows handed to the OS (0 where there is nothing to do, the platform has
/// no such call, or the OS refused).
pub unsafe fn ple_prefetch_rows(
    ple_table: *const u8,
    ple_row_bytes: usize,
    indices: *const i64,
    n_rows: usize,
) -> usize {
    if ple_table.is_null() || indices.is_null() || ple_row_bytes == 0 || n_rows == 0 {
        return 0;
    }
    #[cfg(windows)]
    {
        let process = os::GetCurrentProcess();
        let mut ranges = [os::MemRange { addr: core::ptr::null_mut(), bytes: 0 }; PREFETCH_CHUNK];
        let mut handed = 0usize;
        let mut at = 0usize;
        while at < n_rows {
            let mut m = 0usize;
            while at < n_rows && m < PREFETCH_CHUNK {
                let idx = *indices.add(at);
                at += 1;
                if idx < 0 {
                    continue; // never a valid row: leave it to the caller's own checks
                }
                ranges[m] = os::MemRange {
                    addr: ple_table.add((idx as usize) * ple_row_bytes) as *mut core::ffi::c_void,
                    bytes: ple_row_bytes,
                };
                m += 1;
            }
            if m > 0 && os::PrefetchVirtualMemory(process, m, ranges.as_ptr(), 0) != 0 {
                handed += m;
            }
        }
        handed
    }
    #[cfg(not(windows))]
    {
        let _ = PREFETCH_CHUNK;
        0
    }
}

/// Exact bit-for-bit n-gram hash computation matching `Qwen4::prepare_ple()` in `qwen4.cpp`.
#[inline]
pub unsafe fn ple_hash_token(
    ctx: *const i64,
    ngram: usize,
    per_gram: usize,
    mult: *const u64,
    vocab_sizes: *const u64,
    offsets: *const u64,
    dst: *mut i64,
) {
    let m0 = *mult;
    let c0 = *ctx as u64;
    let base_mix = c0.wrapping_mul(m0);

    for ng in 2..=ngram {
        let mut mixed = base_mix;
        for j in 1..ng {
            mixed ^= (*ctx.add(j) as u64).wrapping_mul(*mult.add(j));
        }
        let base = (ng - 2) * per_gram;
        for g in 0..per_gram {
            let h = base + g;
            let vs = *vocab_sizes.add(h);
            let off = *offsets.add(h);
            *dst.add(h) = (mixed % vs + off) as i64;
        }
    }
}

/// 0-ULP bit-exact Zen 3 AVX2+F16C dequantizer for `block_iq4_nl` (32 values per 18-byte block).
/// Matches `dequant_iq4_nl()` in `engine/src/quant/dequant.cpp` bit-for-bit.
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn dequant_iq4_nl_avx2(src: *const u8, dst: *mut f32, k: usize) {
    let nb = k / QK4_NL;
    let blocks = src as *const BlockIQ4NL;
    let lut = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let mask_lo = _mm_set1_epi8(0x0F);

    for i in 0..nb {
        let b = &*blocks.add(i);
        let d = _mm256_set1_ps(asm_f16_to_f32(b.d));
        let qs = _mm_loadu_si128(b.qs.as_ptr() as *const __m128i);

        let lo_nib = _mm_and_si128(qs, mask_lo);
        let hi_nib = _mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo);

        // 16 signed int8 values for elements [0..16) and [16..32)
        let v_lo = _mm_shuffle_epi8(lut, lo_nib);
        let v_hi = _mm_shuffle_epi8(lut, hi_nib);

        let out = dst.add(i * QK4_NL);
        // [0..8)
        let f0 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo)));
        // [8..16)
        let f1 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v_lo))));
        // [16..24)
        let f2 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi)));
        // [24..32)
        let f3 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v_hi))));

        _mm256_storeu_ps(out.add(0), f0);
        _mm256_storeu_ps(out.add(8), f1);
        _mm256_storeu_ps(out.add(16), f2);
        _mm256_storeu_ps(out.add(24), f3);
    }
}

/// 0-ULP bit-exact Zen 3 AVX2+F16C dequantizer for `block_q8_0` (32 values per 34-byte block).
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn dequant_q8_0_avx2(src: *const u8, dst: *mut f32, k: usize) {
    let nb = k / QK8_0;
    let blocks = src as *const BlockQ8_0;

    for i in 0..nb {
        let b = &*blocks.add(i);
        let d = _mm256_set1_ps(asm_f16_to_f32(b.d));
        let q0 = _mm_loadu_si128(b.qs.as_ptr() as *const __m128i);
        let q1 = _mm_loadu_si128(b.qs.as_ptr().add(16) as *const __m128i);

        let out = dst.add(i * QK8_0);
        _mm256_storeu_ps(out.add(0), _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0))));
        _mm256_storeu_ps(
            out.add(8),
            _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q0)))),
        );
        _mm256_storeu_ps(out.add(16), _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1))));
        _mm256_storeu_ps(
            out.add(24),
            _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q1)))),
        );
    }
}

/// High-MLP gather + AVX2/F16C dequantize for all `n_heads` PLE embeddings of one token.
/// Returns `1` if handled natively (`IQ4_NL` or `Q8_0`), or `0` to let caller fall back.
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn ple_gather_dequant(
    ple_type: u32,
    ple_table: *const u8,
    ple_row_bytes: usize,
    indices: *const i64,
    n_heads: usize,
    head_dim: usize,
    dst: *mut f32,
) -> i32 {
    if ple_type != TYPE_IQ4_NL && ple_type != TYPE_Q8_0 {
        return 0;
    }

    // Phase 1: Issue ALL random cache-line prefetches across the 11.52 GiB mmap table up front
    // so Zen 3's Line Fill Buffers overlap DRAM / page-table walks in parallel (16x MLP).
    for h in 0..n_heads {
        let row_ptr = ple_table.add((*indices.add(h) as usize) * ple_row_bytes);
        asm_prefetch_t0(row_ptr);
        if ple_row_bytes > 64 {
            asm_prefetch_t0(row_ptr.add(64));
        }
        if ple_row_bytes > 128 {
            asm_prefetch_t0(row_ptr.add(128));
        }
    }

    // Phase 2: SIMD dequantize each prefetched head directly into pinned H2D buffer.
    if ple_type == TYPE_IQ4_NL {
        for h in 0..n_heads {
            let row_ptr = ple_table.add((*indices.add(h) as usize) * ple_row_bytes);
            dequant_iq4_nl_avx2(row_ptr, dst.add(h * head_dim), head_dim);
        }
    } else {
        for h in 0..n_heads {
            let row_ptr = ple_table.add((*indices.add(h) as usize) * ple_row_bytes);
            dequant_q8_0_avx2(row_ptr, dst.add(h * head_dim), head_dim);
        }
    }
    1
}
