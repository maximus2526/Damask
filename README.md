# Damask

**Qwen4-35B-A3B on a 12 GB graphics card: 134–159 tokens per second on short answers, 90–110 on average over long real tasks.**

Damask is a local inference engine for one model and one machine: the 4-bit `Qwen4-35B-A3B` on an RTX 5070 12 GB, a Ryzen 9 5900X and 32 GB of RAM, under Windows. It serves an OpenAI and Anthropic compatible API on `127.0.0.1:8080`.

<p align="center">
  <img src="docs/img/slide-speed.png" width="270" alt="Tokens per second: Damask 134–159 on an RTX 5070 12 GB next to public llama.cpp reports">
  <img src="docs/img/slide-how.png" width="270" alt="Hot paths rewritten in Rust and assembly">
  <img src="docs/img/terminal.png" width="270" alt="The model writing index.html, with a live tokens-per-second counter">
</p>

The other rows in the first chart are public reports from different hardware, not a controlled comparison.

▶ **[Watch the 48-second video](docs/video/damask-reel.mp4)** (speed, how it works, and a game written from one prompt).

## How it gets there

- **Only the hot experts live in VRAM.** The model file is about 32 GB; the engine keeps the most used MoE experts on the card (93–97% cache hits, 10.4 GiB in use) and runs the rest on the CPU.
- **Hot CPU paths are in Rust and inline x86-64 assembly** (`engine/rust/mk12-core`, built for `znver3`): the four-row dot kernels for the 4-bit quants, the MoE router, the sampler, the n-gram table gather and a thread pool pinned to the 12 physical cores.
- **One CUDA target.** The binary is built for Blackwell `sm_120` only. Other models, backends and architectures were removed.
- **Defaults are set for this machine**: `--threads 12`, `--vram-pool`, `--kv q8_0`, `--tail-skip 4`, `--defer-rank 4`, 32K context.

Damask is a fork of [PolyStrata](https://github.com/simplexai-labs/PolyStrata) and the [Strata](https://github.com/Niko1221/Strata) engine, which provide the base architecture, the Qwen4 CUDA kernels and the server. It was called PStrata MK before; GitHub redirects the old address.

## Measured speed

Measured on 2026-12-05 with `Qwen4-35B-A3B-UD-IQ4_XS` on an idle machine. Speed is generated tokens per second after the first token, over three 800-token coding answers with thinking on, after two warm-up requests.

| Preset | Context | Load | Warm, greedy | Warm, sampled | VRAM in use |
| --- | --- | --- | --- | --- | --- |
| `iq4-32k` (built-in MTP) | 32K | 34 s | 134–147 tok/s | 146 tok/s | 10.3 GiB |
| `iq4-df2` (+ DFlash2 drafter) | 32K | 34 s | 139–157 tok/s | 159 tok/s | 10.4 GiB |
| `iq4-64k` | 64K | 31 s | 142–146 tok/s | 152 tok/s | 10.4 GiB |
| `iq4-128k` (BasinKV) | 128K | 43 s | 109–116 tok/s | 113 tok/s | 10.3 GiB |

Long prompts:

| Preset | Prompt | Time to first token | Generation after it |
| --- | --- | --- | --- |
| `iq4-32k` | 12,823 tokens | 8.1 s | 123 tok/s |
| `iq4-64k` | 46,433 tokens | 21.5 s | 134 tok/s |
| `iq4-128k` | 91,906 tokens | 67.0 s | 106 tok/s |

What to expect in practice:

- **The first request after loading is slow**: 39–49 tok/s and 9–15 s to the first token. The second runs at about 100 tok/s and the third at full speed.
- **Long real tasks average 90–110 tok/s.** Answers of thousands of tokens with thinking and a growing context run below the short-answer peak: a 25,665-token generation averaged 90 tok/s on a loaded machine, and about 110 tok/s on an idle one.
- **Background load costs a lot.** With a large download and a `pip install` running, the same presets gave 103–108 tok/s (32K) and 76–88 tok/s (128K). Under heavier memory pressure a 25,665-token answer averaged 90 tok/s.
- VRAM in use is the whole card as `nvidia-smi` reports it, including about 1.5 GiB for the desktop. 21–23 GB of system RAM stayed free.
- The `UD-Q4_K_XL` presets (`q4-*`) were not measured.
- Output is not identical from run to run: greedy runs of the same binary diverge after 66–94 tokens.

## One prompt, one game

As a test, the `iq4-32k` preset got a single prompt asking for a voxel sandbox game with a castle, in one HTML file. It wrote 1,352 lines (25,665 tokens) in 4 min 49 s. The first version did not run; the browser's error text was sent back to the model five times (2 min 8 s in total) and it fixed its own three bugs. Nothing was edited by hand.

<p align="center">
  <img src="docs/img/game-castle-1.jpg" width="200" alt="The castle keep in the generated game">
  <img src="docs/img/game-castle-2.jpg" width="200" alt="The castle from another angle">
  <img src="docs/img/game-castle-3.jpg" width="200" alt="The castle at dusk">
  <img src="docs/img/slide-stats.png" width="266" alt="1,352 lines, 25,665 tokens at 90 tok/s, 4:49 to write, 2:08 fixing its own bugs">
</p>

## Run it

You need the two GGUF shards of the Unsloth build of `Qwen4-35B-A3B` (`UD-IQ4_XS` or `UD-Q4_K_XL`) in `C:\PolyStrata-data\models\`, `models\` in this folder, or `D:\Models\`. Other locations go in the `DAMASK_QWEN4_IQ4` / `DAMASK_QWEN4_Q4` variables. Shard 2 is found next to shard 1.

```cmd
Damask-START.bat
```

This opens a menu of presets. To pick one directly:

```cmd
win\start-damask.cmd iq4-32k     :: 32K context, the everyday choice
win\start-damask.cmd iq4-df2     :: 32K + DFlash2 drafter, fastest on code
win\start-damask.cmd iq4-64k     :: 64K context
win\start-damask.cmd iq4-128k    :: 128K context with BasinKV
win\stop-damask.cmd              :: stop and free the VRAM
```

The API is then at `http://127.0.0.1:8080/v1` (`/v1/chat/completions`, `/v1/responses`, and `/v1/messages` for Anthropic clients). The launcher stops whatever was running on port 8080 first.

Or start the engine directly with a model path, an optional context size and engine flags:

```cmd
mk12-run.bat <shard-1.gguf> 32768
mk12-run.bat <shard-1.gguf> 32768 --dflash2 C:\PolyStrata-data\models\qwen4-dflash2\model.safetensors
mk12-run.bat <shard-1.gguf> 131072 --basinkv
```

Things worth knowing:

- **Use `--basinkv` at 128K.** Without it the KV cache takes the VRAM the experts need.
- **Limit thinking with `reasoning_budget_tokens`** in the request. `reasoning_effort` did not limit it in our tests.
- **Leave sampling parameters out for top speed.** A request with no `temperature` or `top_p` runs greedy, where the drafters accept the most tokens.
- **Close heavy apps on 32 GB of RAM.** The 11.5 GiB n-gram table is memory-mapped, so anything that pushes it out of the file cache slows generation.
- **Stop the server before rebuilding.** A running server holds `bin\strata-poly.exe` open.

For Pi Harness and Pi GUI (config and tips) see [docs/PI.md](docs/PI.md). Desktop shortcuts: `powershell -ExecutionPolicy Bypass -File win\create-desktop-shortcuts.ps1`.

## Build from source

Requirements: Windows 10/11 x64, NVIDIA CUDA Toolkit 13.0+, MSVC C++ Build Tools (Visual Studio 2019 or 2022), Rust, and Python 3.11+ with `cmake` and `ninja` (`python -m pip install --user cmake ninja`).

```cmd
mk12-build.bat
run-tests.bat
```

`mk12-build.bat` runs the Rust tests, builds `mk12_core.lib` and compiles `bin\strata-poly.exe`. `run-tests.bat` runs the whole suite: 60 Rust tests, 2 C++ tests and 163 Python tests. `run-tests.bat --release` also fails when the binary or `cuobjdump` is missing.

## Layout

```text
engine/rust/mk12-core/   Rust + assembly hot paths (pool, quant kernels, router, sampler, PLE)
engine/src/              CUDA sm_120 Qwen4 engine (BasinKV, DFlash2)
terminal/serve/          OpenAI + Anthropic API server
terminal/tools/          tokenizer extraction from the GGUF
win/                     launchers and shortcuts
docs/                    Pi guide, BasinKV and model notes
```

Release history is in [CHANGELOG.md](CHANGELOG.md).

## License and credits

Based on [PolyStrata](https://github.com/simplexai-labs/PolyStrata) and [Strata](https://github.com/Niko1221/Strata). Distributed under the license in [LICENSE](LICENSE).
