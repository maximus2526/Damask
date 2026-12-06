# Plan: faster than Basalt on a 12 GB card

Machine: RTX 5070 12 GB, Ryzen 9 5900X (12 cores, two CCDs), 32 GB DDR4-3200, Windows. Model: Qwen4-35B-A3B
UD-IQ4_XS. Basalt (jesdga95/basalt, a Strata fork like Damask) splits the experts between VRAM and RAM the same way.

## Where the time goes now (measured, 300 tokens, `STRATA_CPU_DETAIL=1`)

| What | Per token |
| --- | --- |
| Experts the CPU runs | 26 uses, 18.5 distinct, ~33 MB of weights |
| CPU expert throughput | 1.4-4 GB/s, where DDR4 gives ~36 GB/s |
| gate/up / down | 5-17 ms / 1.5-8 ms |
| Late pool reads (expert not in RAM yet, read from disk while the call waits) | 24-58 ms of thread time |

The CPU does not spend its time on arithmetic. It waits for experts to arrive from the disk.

- **Bug, fixed:** a one-shot run (`--tokens`, every benchmark) never called `trim()`, so `pool_fill()` never filled
  the RAM pool from the profile. Every CPU expert was read from disk at its first use. `serve()` fills it before its
  first request; `once()` now does too.
- **Late reads remain** after that fix (17-32 thousand in 300 tokens), because swaps (`--expert-swaps`, 64 a window)
  push experts off the card, and `pool_fill()` only holds the ones that were outside VRAM at load. The CPU then
  reads those from disk. An A/B of 16 swaps against 64, alternating, 3 runs each, gave 62-75 against 71-74 tok/s:
  no difference. Single runs vary by ±7 tok/s here, so every change needs 3+ alternating runs.
- **Budget:** the automatic RAM budget holds 5-6 GiB of the 10.1 GiB of experts outside VRAM, where 16-17 GiB is
  free. Pool sweep on the cold path: auto 61-65 tok/s, 8 GiB 67-69, all experts (10.4 GiB) 67-73.
- **Whole mapping from disk** (`--ram-experts-mib -1`): 32 tok/s. The file's pages are not in the cache.

## Steps, in order of payoff per effort

### 1. RAM: every CPU expert in RAM, read before the first token (days)

- Done: `once()` fills the pool as `serve()` does.
- Auto budget: when `free - 4 GiB` holds every expert outside VRAM, take all of them (the code already does this).
  Otherwise take the whole budget and not three quarters. The 75% rule came from a laptop with other models; on
  this machine more pool was faster at every size measured. Measure auto against 8 GiB and the full pool with the
  pool filled.
- An expert that a swap pushes off the card goes to the pool from VRAM (a D2H copy, ~1.7 MB), not from the disk.
- Fill in the background: `pool_fill()` reads on every CPU thread and blocks. Let the first request start while
  the rest is read, most-used first (the read threads and `pool_state_` already allow it).
- Use large pages for the pool (`MEM_LARGE_PAGES` with the lock-pages privilege, falling back silently). This cuts
  the TLB misses of 18 random 1.7 MB experts a token.

### 2. CPU kernels at memory speed (1-2 weeks)

At 33 MB a token and 36 GB/s the floor is ~1 ms; now it is 7-25 ms.

- Pin the pool's slots and the threads that read them to one CCD (Basalt: an L3-group-pinned pool). On a 5900X
  the two CCDs share memory but not L3: a token's experts and the activations stay in one L3.
- One distinct expert once per window: the draft window's rows for one expert go through gate/up/down together.
  Damask groups gate/up already. The multi-row down (`STRATA_EXPERIMENT_DOWN_MULTIROW`) is still experimental:
  measure it and make it the default if it holds.
- Prefetch the next layer's likely experts. The router of layer L+1 is known only after L, but the profile and the
  draft's tokens give a good guess. Touch their first cache lines while layer L runs.

### 3. Fewer host stops on the GPU side (2-3 weeks)

The GPU is busy ~45% of decode. Every MoE layer stops at `cudaEventSynchronize` for the router's choice.

- The GPU splits hits from misses itself (Basalt's native router): a kernel writes the misses and their weights
  into mapped (zero-copy) host memory, and the CPU waits on a flag in that memory, not on a CUDA event.
- The whole token as one CUDA graph. The CPU's sum comes back through mapped memory, and the graph waits on a
  flag (a spin kernel or `cuStreamWaitValue32`). There is no per-layer launch and no host sync.
- Defer the CPU's sum one layer (already `defer-rank 4`). With the graph the shared expert and the next attention
  cover the CPU's time.

### 4. What sits in VRAM (1 week)

- Promotion: an expert the CPU missed more than N times in a window goes to VRAM in place of the least used one
  (Basalt: an LRU on repeated misses). Damask has swaps (`expert_swaps`). Tune their budget so uploads do not
  compete with decode on PCIe (~500 MB/s in decode).
- Placement by cost, not by count: a VRAM slot is worth (uses x CPU cost of that expert). The down of a large
  quant costs more.
- KV in VRAM against experts: at 32K, Q8_0 KV takes ~0.7 GB. Each GB holds ~600 more experts. For short chats a
  smaller KV reservation (`--max-context` by request) frees experts.

### 5. Drafting by cost (1 week)

- Cost-aware window: draft k tokens only when (accept rate x tokens saved) beats the CPU's extra rows. On this
  machine every extra row costs CPU experts. Basalt sizes the window per step from measured costs.
- DFlash2 for structured output (JSON, code), MTP for prose. Pick automatically by the last window's acceptance.

## How to measure

- `STRATA_CPU_DETAIL=1` prints the CPU split at the end of a run: quantize, gate/up, down, GB/s, late reads.
- `damask-ab\ab.ps1 -Runs 3`: A/B against the base build. `-Det` checks the tokens are bit-identical.
- Target: Basalt reports about 152-165 tok/s on conversation with a 12 GB card and DDR5. With DDR4 the target is
  the same order of magnitude: CPU time a token under 5 ms, GPU busy over 80%.
