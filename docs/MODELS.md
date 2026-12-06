# Models Damask runs

Damask runs **one model architecture: Qwen4-35B-A3B** (GGUF `general.architecture = qwen4exp`).
`Engine::open()` (`engine/src/poly/engine.cpp`) refuses every other architecture at load with
`MK-12Strata runs Qwen4-35B-A3B ('qwen4exp') exclusively`. Support for other models, backends and platforms
was removed to keep the engine small and tuned for one machine (RTX 5070 12 GB, Ryzen 9 5900X, 32 GB RAM).

## Hardware

| Part | Needs | Notes |
| --- | --- | --- |
| GPU | NVIDIA RTX 30 (sm_86), RTX 40 (sm_89) or RTX 50 (sm_120); CUDA driver for CUDA 13 | Measured on an RTX 5070 only. The Blackwell FP4 kernels run on RTX 50 only, and the older cards take the generic paths. `MK12_CUDA_ARCHS=120 mk12-build.bat` builds for RTX 50 only (faster). No AMD, Intel or Apple GPUs. |
| CPU | x86-64 with AVX2, FMA3, F16C and BMI2 (x86-64-v3): Intel Haswell (2013) / AMD Zen (2017) or newer | The engine refuses to start without it. Tuned on a Ryzen 9 5900X. No AVX-512 path, no ARM. |
| VRAM | 12 GB measured; less should load with fewer experts in VRAM (not tested) | At load, as many experts go to VRAM as fit after the KV cache. More VRAM means fewer experts on the CPU, so it runs faster. |
| RAM | 32 GB for UD-IQ4_XS | The experts outside VRAM are kept in RAM as far as free memory allows (`--ram-experts-mib`). The rest are read from disk, which is slow. |
| OS | Windows 10/11 | Launchers and the build are .bat/.ps1. |

## Qwen4-35B-A3B quantizations

Every Qwen4 GGUF is two files: the model and the PLE n-gram table (memory-mapped from disk).

| Quant | Download | In Damask | Launcher |
| --- | --- | --- | --- |
| **`UD-IQ4_XS`** | 32.0 GB | **supported, measured** (every number in the README) | `iq4-*` |
| `UD-Q4_K_XL` | 36.2 GB | supported, not measured; expected slower on 12 GB (more expert bytes on the CPU) | `q4-*` |
| `UD-IQ2_XS` | 24.5 GB | not supported yet | — |
| `UD-Q2_K_XL` | 27.7 GB | not supported yet | — |
| `UD-Q3_K_XL` | 30.9 GB | not supported yet | — |
| `UD-Q6_K_XL` | 52.2 GB | does not fit in 32 GB of RAM | — |
| `UD-Q8_K_XL` | 62.3 GB | does not fit in 32 GB of RAM | — |

"Not supported yet" is what the README states for these files; they have not been tried on this branch.

## Variants of Qwen4-35B-A3B

| Variant | Status | Launcher |
| --- | --- | --- |
| Stock Qwen4-35B-A3B (Unsloth `UD-*` GGUF) | supported | `iq4-*`, `q4-*` |
| **Uncensored** (abliterated) `UD-IQ4_XS` | supported: same architecture, with the refusals taken out of the weights. On this PC: `C:\PolyStrata-data\models\qwen4-abliterated\UD-IQ4_XS`, with its own `mmproj-BF16.gguf` | `abl-*` |
| Other uncensored builds of Qwen4-35B-A3B (Heretic, OBLITERATED, Uncensored-v2 and the like) in a supported quant | should load if they keep `qwen4exp`; not tested. The `abl` entry picks up a `*Qwen4*IQ4_XS*00001-of-*.gguf` whose name contains `abliterated` or `uncensored` | `abl-*` |
| Other fine-tunes of Qwen4-35B-A3B in GGUF | should load if they keep the `qwen4exp` architecture and its tensor layout; not tested | `start-damask.cmd` with `DAMASK_QWEN4_IQ4` / `DAMASK_QWEN4_Q4` pointing at the file |

## Add-ons

| Add-on | What it does | How |
| --- | --- | --- |
| Built-in MTP block | the model's own draft head guesses tokens ahead; on by default | `--no-draft` turns it off |
| DFlash2 drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), 790 MB BF16 safetensors) | an external block drafter, +5–10 tok/s in the README's measurements; ~0.5 GiB of VRAM | `*-df2` presets, or `--dflash2 PATH`; found automatically under `C:\PolyStrata-data\models` (a folder named `*dflash2*` or `*qwen4*` holding `model.safetensors`), or `DAMASK_DFLASH2` |
| Vision (`mmproj*.gguf`, e.g. `mmproj-BF16.gguf`) | pictures in requests through `bin\strata-vision.exe` | `--vision`; the mmproj is looked for beside the model shard or one folder up, or `DAMASK_MMPROJ` |

## Presets

`win\start-qwen4.ps1` / `start-damask.cmd` combine a model with a context:

- Models: `iq4` (stock `UD-IQ4_XS`), `q4` (stock `UD-Q4_K_XL`), `abl` (uncensored / abliterated `UD-IQ4_XS`).
- Contexts:
  - `32k`: Q8_0 KV.
  - `64k`.
  - `128k`: BasinKV.
  - `df2`: 32K plus the DFlash2 drafter.
  - `exact`: 32K bit-exact, no tail-skip and no deferral.

So a preset is `iq4-32k`, `abl-64k`, `q4-df2`, and so on. A model or the drafter shows up in the menu only when its file is found on disk.

## What does not run

Any other model: Qwen3.x / Qwen3.6, LFM 2.5, Gemma 4, Inkling 2, DeepSeek, Kimi, GLM, Mixtral, gpt-oss and the rest. Damask
stops at load with the error above. For those, use upstream [PolyStrata](https://github.com/simplexai-labs/PolyStrata)
(Qwen3.6, LFM 2.5, Gemma 4, Inkling 2) or llama.cpp (`--n-cpu-moe` / `-ot exps=CPU` keeps the experts in RAM the
same way, slower than Damask on Qwen4).

Bringing a model family back means writing its family class (as `engine/src/poly/qwen4.cpp/.cu/.hpp` is for
Qwen4) and checking its tokens against llama.cpp. The engine core (expert cache, RAM pool, CPU experts,
drafting, server) is already generic, and the GPU kernels cover most GGUF types. The Rust/asm CPU expert
kernels cover the 4-bit types only.
