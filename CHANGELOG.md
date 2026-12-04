# Changelog — Damask

All notable changes to **Damask** (built on [PolyStrata](https://github.com/simplexai-labs/PolyStrata) and [Strata](https://github.com/Niko1221/Strata) specifically for **Qwen4-35B-A3B 4-bit** on an **RTX 5070 12 GB + Ryzen 9 5900X + 32 GB RAM**).

## [Unreleased]

- Renamed the project from **PStrata MK** to **Damask**: launchers (`Damask-START.bat`, `win\start-damask.cmd`, `win\stop-damask.cmd`, `win\pi-gui-damask.cmd`), desktop shortcuts, environment variables (`DAMASK_QWEN4_Q4`, `DAMASK_QWEN4_IQ4`, `DAMASK_DFLASH2`) and the run config (`data\damask-run.json`). The engine binary keeps its old `--help` wording until the next build.
- Fixed `mk12-run.bat`: with delayed expansion on, the `!` in the inline Python that writes the run config was eaten by `cmd`, so the server never started.
- `README.md` and `CHANGELOG.md` translated to English; added a "Measured performance" section with numbers from the target machine for the 32K, 64K, 128K and DFlash2 presets.

## [v1.0.0] — 2026-12-04

### Architecture and specialization
- Removed all other models (13 adapters), the HIP/Metal/SYCL/ARM/AVX-512 backends, 50 extra CUDA modules, the dead `sk_codecs`, the never-called `layer_starts()` / `split_plan.hpp`, dead Inkling/Metal CLI flags and **775 dead/unreachable upstream files** (confirmed by a 3-thread `opencode` `deepseek-v4.1-flash` audit + a BFS `#include` graph).
- The **`bin\strata-poly.exe`** binary is compiled only for **CUDA 13.0 Blackwell `sm_120` / `sm_120a`** (size reduced from 117.39 MB to **51.66 MB**, −56%) with native Blackwell PDL support (`mk12_pdl_stubs.cu`).
- Built-in hardware defaults for RTX 5070 12 GB / PCIe 3.0 x16 / 32 GB RAM: `--threads 12`, `--vram-pool`, `--kv q8_0` (auto-switches to FP16 with `--basinkv`), `--stage-ring 1`, `--tail-skip 4`, `--defer-rank 4`, `--max-context 32768`, `--lock-experts` OFF (also updated in `--help`).

### Rust + Zen 3 AVX2/FMA3/F16C + inline x86-64 ASM (`mk12-core`)
- **`src/pool.rs`:** a lock-free 12-core CCD-pinned thread pool (`THREAD_PRIORITY_ABOVE_NORMAL`, adaptive Zen 3 `pause` spin, ~6 µs / 128 tasks) + a dedicated high-priority **`Mk12Aside`** thread (~0.5–0.9 µs handoff) for `--defer-rank 4`.
- **`src/quant_asm.rs`:** all 6 four-row (`x4`) kernels for 4-bit quants (`Q8_0` inline ASM, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL` 2× unrolled) with 0-ULP bit-exact parity + an 8-wide AVX2/FMA3 SwiGLU (`mk12_swiglu_clamp_f32`).
- **`src/ple.rs`:** 16-way `prefetcht0` + 0-ULP AVX2/F16C dequantization of the `IQ4_NL` and `Q8_0` PLE n-gram table (11.52 GiB mmap) with no heap allocations per step.
- **`src/route_simd.rs`:** a vectorized AVX2/FMA3 MoE router `256 → top-8` (**11.5 µs/token** for all 40 layers), a 248K-vocab `argmax` (**18.2 µs/token**) and a 32-wide SIMD filter-scan Top-K sampler (**12.6 µs/token**) with 100% bit-exact tie-breaking.
- **`cpu_experts.cpp` / `main.cpp`:** `O(1)` cached `rows_of(type)` dispatch, a zero-alloc in-place insertion sort (`n <= 48`) and a two-pass stable partition in `cpu_experts`, zero-alloc CDF sampling in `Sampler::pick()`.

### Launching, Pi Harness / Pi GUI and testing
- Added the console launcher **`Damask-START.bat`** / `win\start-qwen4.ps1` with auto-detection of `UD-Q4_K_XL`, `UD-IQ4_XS` and `DFlash2`, stopping of previous processes on `:8080`, and a desktop shortcut generator (`win\create-desktop-shortcuts.ps1`).
- Added a detailed **Pi Harness / Pi GUI** guide to `README.md` (including `thinkingLevelMap` for `xhigh`, `BasinKV` at 128K and recommendations for 32 GB RAM).
- Added a full automated test suite (`run-tests.bat`): **55 Rust tests** (`mk12-core` unit + 6 integration packages), **2 C++20 tests** (`mk12_cpu_experts_test` with `/W4 /WX` and the 0-ULP `cpu_x4_test` across all 6 formats) and **163 Python tests** (server, Pi Harness XML tool calls, Qwen4 thinking levels, tokenizer, 1:1 Rust↔C ABI sync, launcher validation and the `cuobjdump` `sm_120` audit).
- Fixed edge-case bugs found by the tests: a TOCTOU race in `Mk12Aside::drop`, guards against `n_expert <= 0` / `n_used > n_expert` in `mk12_route_top_k_avx2`, and a guard against negative `n` in all 6 `dot_*_x4` kernels.
