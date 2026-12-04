// src/quant/registry.hpp - MK-12Strata Zen 3 (AVX2+FMA3+F16C) kernel tables.
#pragma once

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"

namespace strata::quant {

struct DotTable {
    const DotKernel* v;
    int n;
};
struct DotX4Table {
    const DotX4Kernel* v;
    int n;
};
struct ActTable {
    const ActKernel* v;
    int n;
};

DotTable generic_dot_table() noexcept;   // dot_generic.cpp
ActTable generic_act_table() noexcept;   // act_ref.cpp

bool iq3s_own_on() noexcept;

#ifdef STRATA_QUANT_X86_TIERS
DotTable avx2_dot_table() noexcept;      // x86/dot_avx2.cpp
DotX4Table avx2_dot_x4_table() noexcept; // x86/dot_avx2.cpp (+ mk12-core Rust/ASM x4 kernels)
ActTable avx2_act_table() noexcept;      // x86/act_avx2.cpp
DotRowsFn avx2_dot_rows(Type w) noexcept;
#endif

}  // namespace strata::quant
