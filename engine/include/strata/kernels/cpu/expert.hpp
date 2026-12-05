// include/strata/kernels/cpu/expert.hpp - the Q2_0 expert geometry and the CPU activation image (ActQ).
//
// What is left of the original Q2_0 CPU expert path: the compiled geometry and blob layout that
// expert_layout.hpp and the pinned arena use, and ActQ, the quantized activation the x86 quantizers fill.
// The kernels themselves (s2_expert_*, q2_0_gguf_rows_*, the AVX-512 probe) were never built into this engine
// and their declarations are gone.
//
// One Q2_0 WEIGHT block is QK=64 weights with one fp16 scale, while one ACTIVATION chunk is QKA=32 elements
// with its OWN scale, so a weight block spans TWO activation chunks with two different scales.
#pragma once

#include "strata/core/geometry.hpp"

#include <cstdint>
#include <cstddef>

namespace strata::kernels::cpu {

// ---- geometry, all of it fixed by the artifact (tools/verify_q2_0_geometry.py: 202/202 tensors at QK=64) ----
inline constexpr int H = strata::core::kCompiledGeometry.n_embd;      // 2560 in Flash-Next
inline constexpr int FF = strata::core::kCompiledGeometry.n_ff;      // expert intermediate width, 640
inline constexpr int NE = strata::core::kCompiledGeometry.n_expert;      // routed experts per layer, 512
static_assert(H == strata::core::kCompiledGeometry.n_embd && FF == strata::core::kCompiledGeometry.n_ff,
              "the CPU expert path is compiled for core/geometry.hpp");
inline constexpr int QK = 64;       // QK2_0: weights per fp16 scale
inline constexpr int QKA = 32;      // QK8_1/QK8_0: ACTIVATION elements per scale
inline constexpr int BB = 18;       // bytes per 64-weight Q2_0 block: 2 fp16-scale + 16 codes
inline constexpr int MAXC = H / QKA;             // 80 activation chunks across the widest reduction
inline constexpr int ROW_GU = H * 2 / 8;         // 640 B of codes per gate/up row
inline constexpr int ROW_D = FF * 2 / 8;         // 160 B of codes per down row
inline constexpr int SC_GU = H / QK;             // 40 weight blocks per gate/up row
inline constexpr int SC_D = FF / QK;             // 10 weight blocks per down row
inline constexpr size_t BLOB = 3ull * (H * FF * BB / QK);   // 1,382,400

// ---- the blob's internal layout (one expert) ----
inline constexpr size_t O_GU_CODES = 0;
inline constexpr size_t O_D_CODES = 2ull * FF * ROW_GU;
inline constexpr size_t O_GU_SCALES = O_D_CODES + 1ull * H * ROW_D;
inline constexpr size_t O_D_SCALES = O_GU_SCALES + 2ull * FF * SC_GU * 2;

/// One activation in Strata's planar storage: `QKA` elements per chunk.
/// FP32 scales; one 64-weight block always spans two 32-element chunks.
///
/// `hx[k] = scale[k] * sum[k]` is the weight-independent correction the Q2_0 identity needs
/// (`sum (c-1) d_w xhat d_x = d_w (d_x*sum(c*xhat) - d_x*sum(xhat))`), precomputed once per layer rather than
/// once per row: 640 rows would otherwise recompute it 640 times.
struct ActQ {
    alignas(64) int8_t q[H];
    float scale[MAXC];
    int32_t sum[MAXC];
    float hx[MAXC];
    int nchunks;
    /// The AVX-2 "bit-plane" image of `q`.  Per pair p of 64-value blocks:
    /// `qp[128p + 32k + 16h + i] = q[128p + 64h + 4i + k]`, `psum[8p + 4h + m]` = the sum of q[128p + 64h + 16m ..
    /// + 16), `pscale[8p + 2c + e] = scale[4p + c]`.  `bp_pairs` is 0 when the image is absent (n % 128 != 0).
    alignas(32) int8_t qp[H];
    alignas(32) int32_t psum[H / 16];
    alignas(32) float pscale[H / 16];
    int bp_pairs = 0;
};

}  // namespace strata::kernels::cpu
