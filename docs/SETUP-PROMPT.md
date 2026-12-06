# Set Damask up on your PC with an AI agent

Damask was tuned on one machine (RTX 5070 12 GB, Ryzen 9 5900X, 32 GB). To set it up on yours, open a coding agent
(Claude Code, Codex, Cursor's agent and the like) in the folder where you cloned Damask, and paste the prompt below.
The agent checks your hardware, builds the engine for your card, measures a few settings and keeps the fastest.

Without an agent, run this and follow what it prints:

```powershell
powershell -ExecutionPolicy Bypass -File win\tune-damask.ps1
```

## The prompt

````text
You are setting up Damask, a Qwen4-35B-A3B inference engine (C++/CUDA + Rust), on my Windows PC. This folder is the
Damask repository. Work step by step, show me what you find, and ask me before you install software, download
files or change anything outside this folder. Do not edit the engine's source code: only settings files.

1. Hardware. Run `powershell -ExecutionPolicy Bypass -File win\tune-damask.ps1`. Read data\damask-hw.json and
   tell me in a few lines what this PC has and what was chosen. If it lists "blockers", explain them and stop.
   Read docs\MODELS.md (the Hardware section) for what Damask needs.

2. Tools. Check, without installing: NVIDIA driver 580+ (`nvidia-smi`), CUDA Toolkit 13.x (`nvcc --version`),
   Visual Studio 2022 Build Tools with the C++ workload, Rust (`cargo --version`), CMake 3.24+ and Ninja, Python 3.10+
   with the packages terminal\serve needs. List what is missing with the official download page for each, and
   wait for me to install them or allow you to.

3. Build. Run `mk12-build.bat`. It reads data\damask-tuned.cmd and builds for this GPU only. If it fails, read the
   error, fix the setup (not the code) and try again. Report the error if you cannot fix it.

4. Model. Look for Qwen4-35B-A3B UD-IQ4_XS (two GGUF files, about 32 GB) under C:\PolyStrata-data\models and in
   Downloads. If it is not there, tell me where to get it (Unsloth's Qwen4-35B-A3B-GGUF on Hugging Face) and ask
   before downloading. Optional: the DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2), only if VRAM is 12 GB+.

5. First run. Start `powershell -ExecutionPolicy Bypass -File win\start-qwen4.ps1 -Choice iq4-32k`. Wait for the
   server at http://127.0.0.1:8080/v1, send one short chat request, and read the engine's log line
   "generated N tokens X tok/s ... experts from VRAM Y%". Stop the server afterwards.

6. Tune. Measure each candidate 3 times, alternating them (single runs differ by about 10%), with the same prompt
   and 300 new tokens, and compare the averages. Candidates:
   - context: the one in data\damask-tuned.cmd, and one size smaller (a smaller KV cache leaves VRAM for experts);
   - drafting: default (MTP), `--dflash2 <path>` if downloaded, `--no-draft`;
   - only if the CPU has 8 cores or fewer: `--threads` equal to the physical cores, and that minus 1.
   Keep a setting only when it wins by more than the spread of its runs. Write the winners into
   data\damask-tuned.cmd (DAMASK_CTX, and engine flags in DAMASK_EXTRA, space-separated).

7. Report. Show a table of what you measured, the final data\damask-tuned.cmd, and how to start Damask
   (Damask-START.bat). Mention anything that limits speed on this PC (little VRAM or RAM, a hard disk, few cores).
````

## What the settings do

| Setting | Where | Effect |
| --- | --- | --- |
| `MK12_CUDA_ARCHS` | data\damask-tuned.cmd, read by mk12-build.bat | The GPUs the build is for: `120` RTX 50, `89-real` RTX 40, `86-real` RTX 30. One architecture builds about 3x faster than all three. |
| `DAMASK_CTX` | read by mk12-run.bat | The context when the launcher gives none. Every 32K of context takes ~0.7 GB of VRAM away from experts. |
| `DAMASK_EXTRA` | read by mk12-run.bat | Engine flags added to every start, before the launcher's own flags (which win). |

The engine sizes the rest itself at every start: how many experts go to VRAM, how much RAM the expert pool gets,
and the CPU threads.
