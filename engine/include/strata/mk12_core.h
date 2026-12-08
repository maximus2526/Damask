// include/strata/mk12_core.h - C FFI to the MK-12Strata Rust + Zen 3 AVX2/FMA3 ASM static library (mk12_core).
//
// Tailored specifically for:
//   - AMD Ryzen 9 5900X (12 physical cores across 2x6-core Zen 3 CCDs, AVX2 + FMA3 + F16C + BMI2)
//   - NVIDIA RTX 5070 12 GB (Blackwell sm_120) + 32 GB RAM running Qwen4-35B-A3B (UD-Q4_K_XL / UD-IQ4_XS)
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Zen 3 12-Core Physical CCD-Pinned Lock-Free Worker Pool ----
typedef struct Mk12Pool Mk12Pool;
typedef void (*Mk12TaskFn)(int32_t task_idx, void* ctx);

Mk12Pool* mk12_pool_create(int32_t threads);
void mk12_pool_destroy(Mk12Pool* pool);
int32_t mk12_pool_threads(const Mk12Pool* pool);
void mk12_pool_run(Mk12Pool* pool, int32_t n_tasks, Mk12TaskFn fn, void* ctx);

// ---- Zen 3 High-Priority Pinned Aside Thread (for --defer-rank 4 GPU/CPU overlap) ----
typedef struct Mk12Aside Mk12Aside;
typedef void (*Mk12VoidFn)(void* ctx);

Mk12Aside* mk12_aside_create(void);
void mk12_aside_destroy(Mk12Aside* aside);
void mk12_aside_start(Mk12Aside* aside, Mk12VoidFn fn, void* ctx);
void mk12_aside_finish(Mk12Aside* aside);

// ---- Zen 3 AVX2/FMA3 MoE Router (256 experts top-8) & 248K-Vocab Argmax / Top-K ----
void mk12_route_top_k_avx2(const float* logits, int32_t n_expert, int32_t n_used, int32_t* ids, float* w, float* probs);
int32_t mk12_argmax_f32_avx2(const float* logits, int32_t n);
int32_t mk12_topk_f32_avx2(const float* logits, int32_t n, int32_t k, int32_t* out_ids, float* out_logits);

// ---- Zen 3 AVX2 + FMA3 + F16C + Inline ASM 4-Row Shared-Activation Quant Kernels ----
// All signatures match strata::quant::DotX4Fn:
//   void (*)(int n, float out[4], const void* w_base, size_t row_bytes, const void* a)
void mk12_dot_q4_K_q8_K_x4(int32_t n, float* out4, const void* w_base, size_t row_bytes, const void* vy);
void mk12_dot_q5_K_q8_K_x4(int32_t n, float* out4, const void* w_base, size_t row_bytes, const void* vy);
void mk12_dot_q6_K_q8_K_x4(int32_t n, float* out4, const void* w_base, size_t row_bytes, const void* vy);
void mk12_dot_iq4_xs_q8_K_x4(int32_t n, float* out4, const void* w_base, size_t row_bytes, const void* vy);
void mk12_dot_iq4_xs_q8_K_x4_xm(int32_t n, int32_t m, float* out, const void* w_base, size_t row_bytes,
                                const void* vy0, const void* vy1, const void* vy2, const void* vy3);
void mk12_dot_iq4_xs_q8_K_gu_x4(int32_t n, float* out_g, float* out_u, const void* g_base, const void* u_base,
                                size_t row_bytes, const void* vy);
void mk12_pack_iq4_xs_r4(void* dst, const void* src, int32_t nrows, size_t row_bytes);
void mk12_unpack_iq4_xs_r4(void* dst, const void* src, int32_t nrows, size_t row_bytes);
void mk12_dot_iq4_xs_r4_q8_K_x4(int32_t n, float* out4, const void* r4_tile, const void* vy);
void mk12_dot_iq4_xs_r4_q8_K_x4_xm(int32_t n, int32_t m, float* out4m, const void* r4_tile,
                                   const void* vy0, const void* vy1, const void* vy2, const void* vy3);
void mk12_dot_iq4_xs_r4_q8_K_gu_x4(int32_t n, float* out_g4, float* out_u4,
                                   const void* wg_r4_tile, const void* wu_r4_tile, const void* vy);
void mk12_dot_iq4_nl_q8_0_x4(int32_t n, float* out4, const void* w_base, size_t row_bytes, const void* vy);
void mk12_dot_q8_0_q8_0_x4(int32_t n, float* out4, const void* w_base, size_t row_bytes, const void* vy);

// Fast vectorized AVX2/FMA3 SwiGLU + clamp for Qwen4 CPU MoE gate/up fusion:
//   dst[i] = silu(min(g[i], limit)) * clamp(u[i], -limit, limit)
void mk12_swiglu_clamp_f32(const float* gate, const float* up, float* dst, int32_t n, float limit);

// ---- High-MLP PLE N-gram Engram Lookup + AVX2/F16C Dequantizers ----
void mk12_dequant_iq4_nl_avx2(const void* src, float* dst, size_t k);
void mk12_dequant_q8_0_avx2(const void* src, float* dst, size_t k);

// Compute n-gram PLE indices for a single token's context window ctx[0..ngram]
void mk12_ple_hash_token(const int64_t* ctx, size_t ngram, size_t per_gram, const uint64_t* mult,
                         const uint64_t* vocab_sizes, const uint64_t* offsets, int64_t* dst);

// Issue upfront prefetcht0 across ALL n_heads random rows in the 11.52 GB mmap PLE table,
// then dequantize each head into dst using AVX2/F16C. Returns 1 if handled (IQ4_NL / Q8_0), 0 otherwise.
int32_t mk12_ple_gather_dequant(uint32_t ple_type, const uint8_t* ple_table, size_t ple_row_bytes,
                                const int64_t* indices, size_t n_heads, size_t head_dim, float* dst);

// Page in n_rows random rows of the mapped PLE table with one OS call per 256 rows (PrefetchVirtualMemory):
// parallel disk reads in place of one hard page fault after another. Advisory only; returns the rows handed over.
size_t mk12_ple_prefetch_rows(const uint8_t* ple_table, size_t ple_row_bytes, const int64_t* indices, size_t n_rows);

#ifdef __cplusplus
}  // extern "C"
#endif
