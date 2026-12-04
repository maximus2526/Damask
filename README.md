# Damask

A local high-speed inference engine **exclusively for Qwen4-35B-A3B (4-bit: `UD-Q4_K_XL` and `UD-IQ4_XS`)**, tuned for one specific Windows x64 workstation:

| Component | Target configuration |
| --- | --- |
| **GPU** | NVIDIA GeForce RTX 5070 12 GB VRAM (Blackwell `sm_120` / `sm_120a`, PCIe 3.0 x16) |
| **CPU** | AMD Ryzen 9 5900X (12 physical cores / 2×6-core Zen 3 CCD, AVX2 + FMA3 + F16C + BMI2, 64 MB L3) |
| **RAM** | 32 GB (tuned so the 11.52 GiB mmap PLE table and the CPU experts fit side by side) |
| **API** | OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) on `127.0.0.1:8080` |

> **Formerly PStrata MK.** The project was renamed to Damask (after Damascus steel: layers of metal, like the strata it grew from); GitHub redirects the old repository address.
>
> **Project origin:** Damask is built on the open-source project [**PolyStrata**](https://github.com/simplexai-labs/PolyStrata) (and the [Strata](https://github.com/Niko1221/Strata) engine). Support for other models, backends and older architectures has been removed entirely in favour of maximum speed and minimum VRAM use on the RTX 5070 12 GB.

---

## Architecture

```text
Damask
├── engine/
│   ├── rust/mk12-core/       # Static Rust library (-C target-cpu=znver3, LTO fat)
│   │   ├── src/pool.rs       # Lock-free 12-core CCD-pinned pool + pinned Mk12Aside
│   │   ├── src/quant_asm.rs  # Zen 3 AVX2/FMA3/F16C + inline x86-64 ASM 4-row kernels + SIMD SwiGLU
│   │   ├── src/route_simd.rs # AVX2/FMA3 MoE router (256->8), 248K argmax and SIMD Top-K sampler
│   │   └── src/ple.rs        # One-call OS page-in (PrefetchVirtualMemory) + AVX2/F16C dequantization of the PLE n-gram table
│   └── src/                  # Minimal CUDA sm_120/sm_120a Qwen4 engine (GDN + QSA + BasinKV + DFlash2)
├── terminal/
│   ├── serve/                # OpenAI + Anthropic API HTTP server and Monitor
│   └── tools/                # Automatic extraction of the Qwen4 tiktoken tokenizer from the GGUF
├── mk12-build.bat            # Full Rust/ASM + CUDA 13 sm_120 build into bin\strata-poly.exe
├── mk12-run.bat              # Starts Qwen4-35B-A3B with a ready API on 127.0.0.1:8080/v1
├── run-tests.bat             # Runs the Rust/ASM + Python/ABI/release tests
└── CHANGELOG.md              # Damask release history
```

### Key optimizations
- **Blackwell `sm_120` / `sm_120a` only:** no `sm_75/80/86/89`, HIP, Metal, SYCL or the 50 extra CUDA modules — a smaller binary and hundreds of MB of extra VRAM for the hot MoE expert cache.
- **Rust + inline x86-64 ASM (`mk12-core`):**
  - 12 threads pinned to the 12 physical cores of the Ryzen 9 5900X (no SMT contention and no migration between CCDs), `ABOVE_NORMAL` priority, an adaptive Zen 3 `pause` spin (~6 µs per batch of 128 tasks), plus a dedicated lock-free `Mk12Aside` thread (~0.5–0.9 µs handoff) for `--defer-rank 4`.
  - All 6 four-row (`x4`) kernels for 4-bit quants (`Q8_0` inline ASM, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL` 2× unrolled) with 0-ULP bit-for-bit parity.
  - Vectorized AVX2/FMA3 SwiGLU (`mk12_swiglu_clamp_f32`), 16-way `prefetcht0` PLE dequantization, a SIMD MoE router (`mk12_route_top_k_avx2`, ~11.5 µs for all 40 layers), a 248K-vocab `argmax` (~18 µs) and a 32-wide SIMD filter-scan Top-K (~12.6 µs), with zero heap allocations per step in `cpu_experts` and the sampler.
- **Built-in defaults for 12 GB VRAM / 32 GB RAM / PCIe 3.0 x16:**
  - `--threads 12`, `--vram-pool`, `--kv q8_0` (switches to FP16 automatically with `--basinkv`), `--stage-ring 1`, `--tail-skip 4`, `--defer-rank 4`, `--max-context 32768`, `--lock-experts` off.
  - For bit-exact mode, pass `--tail-skip 0 --defer-rank off`.

---

## Measured performance

Measured on 2026-12-05 on the target machine (RTX 5070 12 GB, Ryzen 9 5900X, 32 GB RAM, Windows 11) with `Qwen4-35B-A3B-UD-IQ4_XS`, on the build that includes the PLE prefetch and the one-CPU-per-Aside change, started through `win\start-qwen4.ps1 -Choice <preset>` with nothing else loading the disk, RAM or GPU. Requests went to `/v1/chat/completions` with streaming; speed is generated tokens per second after the first token. Prompts were short Python coding tasks with thinking on. "Warm" is three 800-token runs after two warm-up requests; "cold" is the very first request after loading. Generation is greedy unless marked "sampled" (`temperature 1.0`, `top_p 0.95`, `top_k 20`).

| Preset | Context | Load time | Cold, first request | Warm, greedy | Warm, sampled | VRAM in use | Expert cache hit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `iq4-32k` (built-in MTP) | 32K | 34 s | 43 tok/s | 134–147 tok/s | 146 tok/s | 10.3 GiB | 93–96% |
| `iq4-df2` (+ DFlash2 drafter) | 32K | 34 s | 41 tok/s | 139–157 tok/s | 159 tok/s | 10.4 GiB | 94–97% |
| `iq4-64k` | 64K | 31 s | 46 tok/s | 142–146 tok/s | 152 tok/s | 10.4 GiB | 93–97% |
| `iq4-128k` (BasinKV) | 128K | 43 s | 39 tok/s | 109–116 tok/s | 113 tok/s | 10.3 GiB | 94–97% |

VRAM in use is the whole card as `nvidia-smi` reports it, including about 1.5 GiB taken by the desktop. With the model loaded, 21–23 GB of system RAM stayed free.

The first request after loading is slow (39–49 tok/s, 9–15 s to the first token) while the expert cache and the n-gram table warm up; the second request already runs at about 100 tok/s and the third at full speed. In a separate check on `iq4-32k` the second and third requests ran at 99 and 132 tok/s with the PLE prefetch on and at 77 and 104 tok/s with `STRATA_PLE_PREFETCH=0` (one run each).

Speed depends on what else the machine is doing. An earlier run of the same matrix on the previous build, while a large download and a `pip install` were running, gave 103–108 tok/s on `iq4-32k` and 76–88 tok/s on `iq4-128k`; under heavier memory pressure a one-prompt 25,665-token generation averaged 90 tok/s. The two runs differ in both the build and the background load, so the difference is not a clean before/after for the code changes.

### Long prompts

| Preset | Prompt size | Time to first token | Prompt speed | Generation with that prompt in context |
| --- | --- | --- | --- | --- |
| `iq4-32k` | 12,823 tokens | 8.1 s | ~1,580 tok/s | 123 tok/s |
| `iq4-df2` | 12,823 tokens | 8.4 s | ~1,520 tok/s | 98 tok/s |
| `iq4-64k` | 46,433 tokens | 21.5 s | ~2,160 tok/s | 134 tok/s |
| `iq4-128k` | 91,906 tokens | 67.0 s | ~1,370 tok/s | 106 tok/s |

A short request sent right after the long one ran at 134 tok/s on the 32K presets, 106 tok/s on `iq4-64k` and 104 tok/s on `iq4-128k`.

The `UD-Q4_K_XL` presets (`q4-*`) were not measured: that model file was not on the machine.

---

## Building from source

### Requirements
- Windows 10/11 x64
- **NVIDIA CUDA Toolkit 13.0+**
- **MSVC C++ Build Tools** (Visual Studio 2019 or 2022)
- **Rust** (`cargo`, `rustc`)
- **Python 3.11+** with `cmake` and `ninja`:
  ```powershell
  python -m pip install --user cmake ninja
  ```

### Build and test commands
```cmd
mk12-build.bat
run-tests.bat
```
`mk12-build.bat` runs the Rust/ASM parity tests (`cargo test --release`), builds `mk12_core.lib` for `znver3` and compiles `bin\strata-poly.exe` for CUDA 13 `sm_120`. `run-tests.bat` runs the whole integration test suite (`mk12-core`, server/tokenizer, Rust↔C ABI sync, launcher validation and the `sm_120` binary audit). `run-tests.bat --release` is the release gate: a missing `bin\strata-poly.exe` or `cuobjdump` fails instead of being skipped. `set MK12_BUILD_JOBS=4` before `mk12-build.bat` limits the parallel compile jobs on a busy machine. The CPU-only C++ tests (`mk12_cpu_experts_test`, `cpu_x4_test`) are built with `cmake -S engine -B engine\build -DSTRATA_BUILD_TESTS=ON` and run by `run-tests.bat` when present.

---

## Running in a console (`Damask START`)

Like `PolyStrata START` on the desktop, the project has an interactive console launcher. It stops previous instances on port `8080`, runs `guard-gpu.ps1` (if installed) and starts **Qwen4-35B-A3B** right in the console window, so the live `tok/s` logs, the VRAM expert hit rate and client requests stay visible:

- **Quick start from the project root:** `Damask-START.bat` (or `win\start-damask.cmd`)
- **Pick a preset directly, without the menu:**
  ```cmd
  win\start-damask.cmd q4-32k      :: UD-Q4_K_XL, 32K, Q8_0 KV + MTP
  win\start-damask.cmd iq4-32k     :: UD-IQ4_XS,  32K (highest tok/s on 12 GB VRAM)
  win\start-damask.cmd q4-64k      :: UD-Q4_K_XL, 64K (long coding sessions in Pi)
  win\start-damask.cmd iq4-128k    :: UD-IQ4_XS,  128K with BasinKV sparse offload
  ```
- **Stop and free the VRAM:** `win\stop-damask.cmd`
- **Create desktop shortcuts** (`Damask START`, `Damask STOP`, `Pi GUI (Damask)`):
  ```powershell
  powershell -ExecutionPolicy Bypass -File win\create-desktop-shortcuts.ps1
  ```

Both Unsloth 4-bit GGUF builds of `Qwen4-35B-A3B` are supported (`UD-Q4_K_XL` and `UD-IQ4_XS`). The launcher looks for them in `C:\PolyStrata-data\models\`, `Damask\models\` and `D:\Models\` (or takes the paths from the `DAMASK_QWEN4_Q4` / `DAMASK_QWEN4_IQ4` variables). Shard 2 (the 11.52 GiB PLE table) is picked up automatically from the same folder.

Running directly through `mk12-run.bat`:
```cmd
:: 32K context, Q8_0 KV, built-in MTP
mk12-run.bat C:\PolyStrata-data\models\qwen4-UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 32768

:: 32K + external DFlash2 drafter (maximum tok/s on code)
mk12-run.bat C:\PolyStrata-data\models\qwen4-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 32768 --dflash2 C:\PolyStrata-data\models\qwen4-dflash2\model.safetensors

:: 128K long context with BasinKV sparse offload
mk12-run.bat C:\PolyStrata-data\models\qwen4-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 131072 --basinkv
```

Once started, the API is available at `http://127.0.0.1:8080/v1`.

---

## Recommendations for Pi Harness and Pi GUI

Damask is fully compatible with **Pi Harness** and **Pi GUI** (`pi-gui.exe`) through the local OpenAI-compatible API at `http://127.0.0.1:8080/v1` (including XML tool calls, compact `<think>...</think>` and the reasoning levels `off` / `low` / `high` / `xhigh`).

### 1. Config in `%USERPROFILE%\.pi\agent\models.json`
Add the Qwen4 profiles to your `polystrata` provider (or to a separate `damask` provider on the same `127.0.0.1:8080/v1`):

```json
{
  "id": "qwen4-fast",
  "name": "Qwen4-35B-A3B Fast 64k (Damask)",
  "contextWindow": 65536,
  "maxTokens": 16384,
  "reasoning": true,
  "input": ["text"],
  "thinkingLevelMap": {
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh"
  }
},
{
  "id": "qwen4-128k",
  "name": "Qwen4-35B-A3B 128k BasinKV (Damask)",
  "contextWindow": 131072,
  "maxTokens": 16384,
  "reasoning": true,
  "input": ["text"],
  "samplingParams": {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20
  },
  "thinkingLevelMap": {
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh"
  }
}
```

### 2. Practical tips for Pi Harness + Pi GUI on an RTX 5070 (12 GB) / 32 GB RAM
1. **Keep the model and Pi GUI separate:** start **`Damask START`** first (a live console with VRAM / `tok/s` logs) and only then open **Pi GUI** (`Pi GUI (Damask)`). That way Pi never starts a second copy of the model on the GPU, and you see the real expert cache hit rate on every agent step.
2. **Do not set `samplingParams` in the `qwen4-fast` profile if you want maximum `tok/s`:** when a request passes no `temperature`/`top_p`, `strata-poly` stays in greedy mode, where the built-in **MTP** (and **DFlash2** even more so) gets its highest acceptance rate on code. For more "creative" answers use the official Qwen4 Thinking parameters: `temperature: 1.0`, `top_p: 0.95`, `top_k: 20` (as in the `qwen4-128k` profile above).
3. **Match `contextWindow` in Pi to the context the model was started with:**
   - For everyday Pi agent work (editing files, refactoring, tools) **32K–64K (`Q8_0` KV)** is the sweet spot — it leaves most of the 12 GB VRAM for hot MoE experts and keeps `tok/s` high.
   - If you go up to **128K**, always pick a **`BasinKV`** preset (`q4-128k` / `iq4-128k`); otherwise the KV cache eats the expert slots in the 12 GB of VRAM.
   - Set `contextWindow` in Pi equal to `--max-context` (or 4K below it), so Pi's auto-compaction kicks in smoothly without breaking the prompt cache.
4. **Thinking levels in Pi GUI:**
   - **`low`** — the best balance for routine Pi steps (finding files, small edits, shell commands): few extra `<think>` tokens and a fast tool loop.
   - **`high`** — the default for hard debugging and multi-file changes.
   - **`xhigh`** — a native Qwen4 feature for heavy architecture and algorithm work (do not leave it on for small edits; it eats context).
5. **Session cache and Pi's repeated system prompts:** `mk12-run.bat` already enables `--conversation-cache-mib auto` and `--expert-profile data\expert-profile.txt`. After 1–2 real coding sessions in Pi, the expert profile file collects statistics on how you work, and the hottest experts for code and tool calling settle in the 12 GB of VRAM (a noticeable `tok/s` gain on every later start).
6. **Memory on 32 GB RAM while Pi GUI is running:** Electron apps (Pi GUI + a browser) can take 4–8 GB of RAM on their own. When running `UD-Q4_K_XL` (21.4 GB of experts + 11.5 GB PLE), close heavy tabs you do not need, or use **`UD-IQ4_XS`** — it is ~4 GB lighter, fits the 12 GB of VRAM better and gives a steadier `tok/s` next to Pi GUI and an IDE.

---

## License and credits
- The base architecture, the Qwen4/BasinKV/DFlash2 CUDA kernels and the server are based on [**PolyStrata**](https://github.com/simplexai-labs/PolyStrata) and [**Strata**](https://github.com/Niko1221/Strata).
- Distributed under the license in the [LICENSE](LICENSE) file.
