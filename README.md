# PStrata MK

Локальний високошвидкісний рушій інференсу **виключно для Qwen4-35B-A3B (4-bit: `UD-Q4_K_XL` та `UD-IQ4_XS`)**, заточений під конкретну робочу станцію Windows x64:

| Компонент | Цільова конфігурація |
| --- | --- |
| **GPU** | NVIDIA GeForce RTX 5070 12 GB VRAM (Blackwell `sm_120` / `sm_120a`, PCIe 3.0 x16) |
| **CPU** | AMD Ryzen 9 5900X (12 фізичних ядер / 2×6-core Zen 3 CCD, AVX2 + FMA3 + F16C + BMI2, 64 MB L3) |
| **RAM** | 32 GB (оптимізовано під спільну роботу 11.52 GiB mmap PLE-таблиці та CPU-експертів) |
| **API** | OpenAI (`/v1/chat/completions`, `/v1/responses`) та Anthropic (`/v1/messages`) на `127.0.0.1:8080` |

> **Основа проєкту:** PStrata MK створено на базі відкритого проєкту [**PolyStrata**](https://github.com/simplexai-labs/PolyStrata) (і рушія [Strata](https://github.com/Niko1221/Strata)). Підтримку сторонніх моделей, бекендів і старих архітектур повністю видалено на користь максимальної швидкості та мінімального споживання VRAM на RTX 5070 12 GB.

---

## Архітектура

```text
PStrata MK
├── engine/
│   ├── rust/mk12-core/       # Статична Rust-бібліотека (-C target-cpu=znver3, LTO fat)
│   │   ├── src/pool.rs       # Lock-free 12-ядерний CCD-прив'язаний пул потоків під 5900X
│   │   ├── src/quant_asm.rs  # Zen 3 AVX2/FMA3/F16C + inline x86-64 ASM 4-row ядра + SIMD SwiGLU
│   │   └── src/ple.rs        # High-MLP prefetcht0 + AVX2/F16C деквантизація PLE n-gram таблиці
│   └── src/                  # Мінімальний CUDA sm_120/sm_120a рушій Qwen4 (GDN + QSA + BasinKV + DFlash2)
├── terminal/
│   ├── serve/                # HTTP-сервер OpenAI + Anthropic API та Monitor
│   └── tools/                # Автоматичне витягування Qwen4 tiktoken-токенізатора з GGUF
├── mk12-build.bat            # Повна збірка Rust/ASM + CUDA 13 sm_120 в bin\strata-poly.exe
└── mk12-run.bat              # Запуск Qwen4-35B-A3B із готовим API на 127.0.0.1:8080/v1
```

### Ключові оптимізації
- **Тільки Blackwell `sm_120` / `sm_120a`:** жодного `sm_75/80/86/89`, HIP, Metal, SYCL чи 50 зайвих CUDA-модулів — менший бінарник і сотні МБ додаткової VRAM під кеш гарячих MoE-експертів.
- **Rust + inline x86-64 ASM (`mk12-core`):**
  - Прив'язка 12 потоків до 12 фізичних ядер Ryzen 9 5900X (без SMT-конкуренції й міграції між CCD), пріоритет `ABOVE_NORMAL`, адаптивний Zen 3 `pause`-спін (~5.4 мкс на батч зі 128 задач).
  - Усі 6 чотирирядкових (`x4`) ядер під 4-біт кванти (`Q8_0` inline ASM, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL` 2× unrolled) із 0-ULP біт-в-біт паритетом.
  - Векторизований AVX2/FMA3 SwiGLU (`mk12_swiglu_clamp_f32`) та 16-way `prefetcht0` PLE-деквантизація без heap-алокацій на крок.
- **Зашиті дефолти під 12 GB VRAM / 32 GB RAM / PCIe 3.0 x16:**
  - `--threads 12`, `--vram-pool`, `--kv q8_0` (автоматично перемикається на FP16 при `--basinkv`), `--stage-ring 1`, `--tail-skip 4`, `--defer-rank 4`, `--max-context 32768`, `--lock-experts` вимкнено.
  - Для біт-точного режиму достатньо передати `--tail-skip 0 --defer-rank off`.

---

## Збірка з вихідного коду

### Вимоги
- Windows 10/11 x64
- **NVIDIA CUDA Toolkit 13.0+**
- **MSVC C++ Build Tools** (Visual Studio 2019 або 2022)
- **Rust** (`cargo`, `rustc`)
- **Python 3.11+** з `cmake` та `ninja`:
  ```powershell
  python -m pip install --user cmake ninja
  ```

### Команда збірки
```cmd
mk12-build.bat
```
Скрипт автоматично проганяє Rust/ASM parity-тести (`cargo test --release`), збирає `mk12_core.lib` під `znver3` і компілює `bin\strata-poly.exe` під CUDA 13 `sm_120`.

---

## Запуск

Підтримуються обидва 4-біт GGUF-шарди Unsloth для `Qwen4-35B-A3B` (`UD-Q4_K_XL` та `UD-IQ4_XS`). Шард 2 (11.52 GiB PLE-таблиця) підхоплюється автоматично з тієї ж теки.

```cmd
:: 32K контекст, Q8_0 KV, вбудований MTP (рекомендовано на щодень)
mk12-run.bat C:\PolyStrata-data\models\qwen4-UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 32768

:: 32K + зовнішній DFlash2 драфтер (максимум tok/s на коді)
mk12-run.bat C:\PolyStrata-data\models\qwen4-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 32768 --dflash2 C:\PolyStrata-data\models\qwen4-dflash2\model.safetensors

:: 128K довгий контекст із BasinKV sparse offload
mk12-run.bat C:\PolyStrata-data\models\qwen4-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 131072 --basinkv
```

Після запуску API доступний за адресою `http://127.0.0.1:8080/v1`.

---

## Ліцензія та подяки
- Базова архітектура, CUDA-ядра Qwen4/BasinKV/DFlash2 і серверна частина базуються на [**PolyStrata**](https://github.com/simplexai-labs/PolyStrata) та [**Strata**](https://github.com/Niko1221/Strata).
- Поширюється за ліцензією з файлу [LICENSE](LICENSE).
