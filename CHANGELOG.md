# Changelog — Damask Engine

All notable changes to **Damask Engine** (built on [PolyStrata](https://github.com/simplexai-labs/PolyStrata) and [Strata](https://github.com/Niko1221/Strata) specifically for **Qwen4-35B-A3B 4-bit** on an **RTX 5070 12 GB + Ryzen 9 5900X + 32 GB RAM**).


## [Unreleased]

### Changed

- Renamed to **Damask Engine** (was Damask), so the engine and its desktop agent, Damask Harness, are told apart. Launchers, environment variables and file names stay the same.

### Added
- **`--deterministic`:** a greedy answer repeats bit for bit. The default takes the RAM budget for the experts outside VRAM from the free RAM at load (`Options::ram_experts_mib` below -1, measured 4,468-6,471 MiB between runs); `kept_` follows that budget, so the experts the CPU adds in their own pass (`moe_add`) instead of the card's (`moe_sum`) moved between runs, and so did the last bits of the answer. The flag freezes the split (`STRATA_FREEZE_EXPERTS`), fixes the budget at 8 GiB, and turns off `--tail-skip` and `--defer-rank`. Verified: five runs of 200 tokens, identical; three more with the same recipe before the flag existed. Cost is within the cold-start noise (39-50 tok/s against 26-40 for the default in the same one-shot runs). Mapping every expert instead (`--ram-experts-mib -1`) is also repeatable but read 9-17 tok/s on the 32 GB box, so the flag does not use it. Flags parsed after `--deterministic` still win.
- `tests/test_engine_determinism.py`: the help text must document the flag, and with `DAMASK_DET_MODEL` set two runs of 64 tokens must be identical (skipped otherwise: the run needs the model and the GPU).

### Fixed
- `--help` claimed that `STRATA_FREEZE_EXPERTS=1` alone repeated a greedy answer "with guesses on, add --window 1". Three runs of that recipe diverged at tokens 60 and 50: `--window 1` is not the missing piece, the RAM budget is. The text now says so and points at `--deterministic`.

## [v1.1.0] - 2026-12-05

### Performance
- **PLE table page-in (`src/ple.rs`, `Qwen4::prepare_ple`):** the 16 random rows a token reads from the 11.52 GiB mmap'd table are now requested from the OS in one `PrefetchVirtualMemory` call (`mk12_ple_prefetch_rows`) before the gather. `prefetcht0` never pages anything in, so a row that was not resident used to cost one synchronous hard fault each, one after another. Measured on the same machine under the same load: **5038 µs → 585 µs per token** with cold rows, 5 µs when they are resident. `STRATA_PLE_PREFETCH=0` switches it off.
- **One logical CPU per `Mk12Aside` (`src/pool.rs`):** the engine keeps two Aside threads (the GPU launch and the deferred CPU experts of `--defer-rank 4`) and both were pinned to logical CPU 1, so the GPU launch of a layer waited for the deferred experts to finish. Each live Aside now takes its own SMT sibling (1, 3, 5, …). The second task's wait fell from **751 µs mean / 34 ms worst to 16 µs / 3.2 ms** (`tests/aside_overlap_test.rs`).
- **One pool owns the pinned cores:** a second pool created while the first is alive (the four staging threads) no longer pins its spinning threads onto the same logical CPUs as the twelve workers; workers 12+ go to SMT siblings instead of sharing a CPU with another worker.
- **Server:** the `psutil` activity probe ran on every line the engine printed; it now runs on the first idle poll only. The API monitor stops copying a captured stream once its 256 KiB buffer is full.
- **Where the CPU experts stand (`examples/dot_x4_bench.rs`):** the four-row IQ4_XS kernel runs at ~15 GiB/s of weights on one thread when the matrix is in cache and ~8.8 GiB/s when it comes from RAM; twelve threads together reach ~36 GiB/s on weights from RAM (4.1× one thread, where in cache they reach 114 GiB/s). The CPU experts are therefore bound by the dual-channel DDR4 memory bus, not by the kernel: a faster kernel would not raise tokens/s, only fewer expert bytes read on the CPU per token would (more experts in VRAM, `--tail-skip`, a smaller quant).
- Checked against upstream PolyStrata (`df2c3ff`, 2026-12-04) and Strata 0.2.27: every Qwen4 engine change there (fused MoE/GR kernels, `full_snaps_`, PDL, the `--kv-resident` QSA fix, the MTP and `block_sum` fixes) is already in this tree; the newer upstream commits are Metal/HIP only.
- End to end, on an idle machine, the server presets now run at 134–147 tok/s (`iq4-32k`), 139–157 (`iq4-df2`), 142–146 (`iq4-64k`) and 109–116 (`iq4-128k`) warm; see "Measured performance" in the README. The earlier matrix (103–108 on `iq4-32k`) was taken under background load, so the two are not a clean before/after. Output is not identical from run to run of the same binary (greedy runs diverge after 66–94 tokens), so end-to-end bit-exactness is not claimed.

### Renamed
- The project is now **Damask** (was PStrata MK): launchers (`Damask-START.bat`, `win\start-damask.cmd`, `win\stop-damask.cmd`, `win\pi-gui-damask.cmd`), desktop shortcuts, environment variables (`DAMASK_QWEN4_Q4`, `DAMASK_QWEN4_IQ4`, `DAMASK_DFLASH2`, `DAMASK_RELEASE`) and the run config (`data\damask-run.json`). GitHub redirects the old repository address.
- `README.md` and `CHANGELOG.md` are in English; the README has a "Measured performance" section.

### Fixes
- `Workers::run` is exception safe: a task that throws no longer unwinds through the Rust pool (undefined behaviour); the exception is rethrown on the calling thread and the pool stays usable.
- `mk12-build.bat` fails when `strata-poly.exe` was not produced or `bin\strata-poly.exe` could not be replaced (a running server holds it open) instead of reporting success with the old binary. It finds other Visual Studio 2019/2022 editions through `vswhere`, and `MK12_BUILD_JOBS` sets the number of parallel jobs.
- `mk12-run.bat`: the context argument is optional (`mk12-run.bat model.gguf --basinkv` used to swallow `--basinkv` as the context); a missing model file is reported before anything is created; paths that contain `)`, `&` or spaces work; CRLF line endings.
- `win\start-qwen4.ps1` stopped the wrong process property (`ProcessId` → `Id`); `win\start-damask.cmd` returns the launcher's exit code; `win\pi-gui-damask.cmd` no longer breaks on a `)` in the path.
- `route_simd.rs`: prefetch addresses past the end of the logits are formed with `wrapping_add` (was undefined behaviour by the letter, never read).
- CMake rebuilds `mk12_core.lib` when `Cargo.lock` or `.cargo/config.toml` change.

### Tests and diagnostics
- Per-request stderr line with where the host time went (CPU experts, router wait, PLE rows) and how many MiB of experts were read from the model files.
- `run-tests.bat --release` (`DAMASK_RELEASE=1`): a missing `bin\strata-poly.exe` or `cuobjdump` fails the release audit instead of skipping it. `run-tests.bat` also runs the CPU-only C++ tests when they are built and uses `data\tokenizer` for the tokenizer tests when it exists.
- `mk12_cpu_experts_test` and `cpu_x4_test` are CMake targets under `-DSTRATA_BUILD_TESTS=ON` (the second existed as a source file only). **60 Rust tests**, 2 CPU-only C++ tests, 163 Python tests.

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
- Added a full automated test suite (`run-tests.bat`): **55 Rust tests** (`mk12-core` unit + 6 integration packages), **2 C++20 tests** (`mk12_cpu_experts_test` with `/W4 /WX` and the 0-ULP `cpu_x4_test` across all 6 formats; built with `-DSTRATA_BUILD_TESTS=ON`) and **163 Python tests** (server, Pi Harness XML tool calls, Qwen4 thinking levels, tokenizer, 1:1 Rust↔C ABI sync, launcher validation and the `cuobjdump` `sm_120` audit).
- Fixed edge-case bugs found by the tests: a TOCTOU race in `Mk12Aside::drop`, guards against `n_expert <= 0` / `n_used > n_expert` in `mk12_route_top_k_avx2`, and a guard against negative `n` in all 6 `dot_*_x4` kernels.
