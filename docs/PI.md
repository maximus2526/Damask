# Pi Harness and Pi GUI with Damask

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
