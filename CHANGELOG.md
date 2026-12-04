# Історія змін (Changelog) — PStrata MK

Усі суттєві зміни проєкту **PStrata MK** (створеного на базі [PolyStrata](https://github.com/simplexai-labs/PolyStrata) та [Strata](https://github.com/Niko1221/Strata) спеціально під **Qwen4-35B-A3B 4-bit** на **RTX 5070 12 GB + Ryzen 9 5900X + 32 GB RAM**).

## [v1.0.0] — 2026-12-04

### Архітектура та спеціалізація
- Вирізано всі сторонні моделі (13 адаптерів), HIP/Metal/SYCL/ARM/AVX-512 бекенди, 50 зайвих CUDA-модулів, мертвий `sk_codecs`, невикликаний `layer_starts()` / `split_plan.hpp`, мертві Inkling/Metal CLI-прапори та **775 мертвих/недосяжних upstream-файлів** (підтверджено 3-потоковим аудитом `opencode` `deepseek-v4.1-flash` + BFS-графом `#include`).
- Компіляція бінарника **`bin\strata-poly.exe`** виключно під **CUDA 13.0 Blackwell `sm_120` / `sm_120a`** (розмір зменшено з 117.39 МБ до **51.66 МБ**, −56%) із нативною підтримкою Blackwell PDL (`mk12_pdl_stubs.cu`).
- Зашито апаратні дефолти під RTX 5070 12 GB / PCIe 3.0 x16 / 32 GB RAM: `--threads 12`, `--vram-pool`, `--kv q8_0` (авто-перемикання на FP16 при `--basinkv`), `--stage-ring 1`, `--tail-skip 4`, `--defer-rank 4`, `--max-context 32768`, `--lock-experts` OFF (актуалізовано й у `--help`).

### Rust + Zen 3 AVX2/FMA3/F16C + Inline x86-64 ASM (`mk12-core`)
- **`src/pool.rs`:** Lock-free 12-ядерний CCD-прив'язаний пул потоків (`THREAD_PRIORITY_ABOVE_NORMAL`, адаптивний Zen 3 `pause`-спін, ~6 мкс / 128 задач) + виділений високопріоритетний потік **`Mk12Aside`** (~0.5–0.9 мкс handoff) під `--defer-rank 4`.
- **`src/quant_asm.rs`:** Усі 6 чотирирядкових (`x4`) ядер під 4-біт кванти (`Q8_0` inline ASM, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL` 2× unrolled) із 0-ULP біт-точним паритетом + 8-wide AVX2/FMA3 SwiGLU (`mk12_swiglu_clamp_f32`).
- **`src/ple.rs`:** 16-way `prefetcht0` + 0-ULP AVX2/F16C деквантизація `IQ4_NL` та `Q8_0` PLE n-gram таблиці (11.52 GiB mmap) без heap-алокацій на крок.
- **`src/route_simd.rs`:** Векторизований AVX2/FMA3 MoE-роутер `256 → top-8` (**11.5 мкс/токен** за всі 40 шарів), 248K-vocab `argmax` (**18.2 мкс/токен**) та 32-wide SIMD filter-scan Top-K семплер (**12.6 мкс/токен**) із 100% біт-точним tie-breaking.
- **`cpu_experts.cpp` / `main.cpp`:** `O(1)` кешована диспетчеризація `rows_of(type)`, zero-alloc in-place insertion sort (`n <= 48`) та two-pass stable partition у `cpu_experts`, zero-alloc CDF-вибірка у `Sampler::pick()`.

### Запуск, Pi Harness / Pi GUI та тестування
- Додано консольний лаунчер **`PStrata-MK-START.bat`** / `win\start-qwen4.ps1` з автовизначенням `UD-Q4_K_XL`, `UD-IQ4_XS` і `DFlash2`, зупинкою попередніх процесів на `:8080` та генератором ярликів на робочий стіл (`win\create-desktop-shortcuts.ps1`).
- Додано детальний гайд по **Pi Harness / Pi GUI** у `README.md` (включно з `thinkingLevelMap` під `xhigh`, `BasinKV` на 128K і рекомендаціями для 32 GB RAM).
- Додано повний набір автоматизованих тестів (`run-tests.bat`): **55 Rust-тестів** (`mk12-core` unit + 6 інтеграційних пакетів), **2 C++20 тести** (`mk12_cpu_experts_test` `/W4 /WX` та 0-ULP `cpu_x4_test` по всіх 6 форматах) та **163 Python-тести** (сервер, Pi Harness XML tool-calls, Qwen4 thinking levels, токенізатор, 1:1 ABI-синхронізація Rust↔C, валідація лаунчерів і `cuobjdump` аудит `sm_120`).
- Виправлено знайдені тестами граничні баги: TOCTOU race у `Mk12Aside::drop`, захист від `n_expert <= 0` / `n_used > n_expert` у `mk12_route_top_k_avx2` та захист від від'ємного `n` у всіх 6 `dot_*_x4` ядрах.
