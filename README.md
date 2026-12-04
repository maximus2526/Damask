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
│   │   ├── src/pool.rs       # Lock-free 12-ядерний CCD-прив'язаний пул + pinned Mk12Aside
│   │   ├── src/quant_asm.rs  # Zen 3 AVX2/FMA3/F16C + inline x86-64 ASM 4-row ядра + SIMD SwiGLU
│   │   ├── src/route_simd.rs # AVX2/FMA3 MoE-роутер (256->8), 248K argmax і SIMD Top-K семплер
│   │   └── src/ple.rs        # High-MLP prefetcht0 + AVX2/F16C деквантизація PLE n-gram таблиці
│   └── src/                  # Мінімальний CUDA sm_120/sm_120a рушій Qwen4 (GDN + QSA + BasinKV + DFlash2)
├── terminal/
│   ├── serve/                # HTTP-сервер OpenAI + Anthropic API та Monitor
│   └── tools/                # Автоматичне витягування Qwen4 tiktoken-токенізатора з GGUF
├── mk12-build.bat            # Повна збірка Rust/ASM + CUDA 13 sm_120 в bin\strata-poly.exe
├── mk12-run.bat              # Запуск Qwen4-35B-A3B із готовим API на 127.0.0.1:8080/v1
├── run-tests.bat             # Автоматичний прогін Rust/ASM + Python/ABI/реліз-тестів
└── CHANGELOG.md              # Історія змін релізів PStrata MK
```

### Ключові оптимізації
- **Тільки Blackwell `sm_120` / `sm_120a`:** жодного `sm_75/80/86/89`, HIP, Metal, SYCL чи 50 зайвих CUDA-модулів — менший бінарник і сотні МБ додаткової VRAM під кеш гарячих MoE-експертів.
- **Rust + inline x86-64 ASM (`mk12-core`):**
  - Прив'язка 12 потоків до 12 фізичних ядер Ryzen 9 5900X (без SMT-конкуренції й міграції між CCD), пріоритет `ABOVE_NORMAL`, адаптивний Zen 3 `pause`-спін (~6 мкс на батч зі 128 задач), плюс виділений lock-free потік `Mk12Aside` (~0.5–0.9 мкс handoff) під `--defer-rank 4`.
  - Усі 6 чотирирядкових (`x4`) ядер під 4-біт кванти (`Q8_0` inline ASM, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL` 2× unrolled) із 0-ULP біт-в-біт паритетом.
  - Векторизований AVX2/FMA3 SwiGLU (`mk12_swiglu_clamp_f32`), 16-way `prefetcht0` PLE-деквантизація, SIMD MoE-роутер (`mk12_route_top_k_avx2`, ~11.5 мкс за всі 40 шарів), 248K-vocab `argmax` (~18 мкс) та 32-wide SIMD filter-scan Top-K (~12.6 мкс) із нульовими heap-алокаціями на крок у `cpu_experts` і семплері.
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

### Команда збірки та тестів
```cmd
mk12-build.bat
run-tests.bat
```
`mk12-build.bat` автоматично проганяє Rust/ASM parity-тести (`cargo test --release`), збирає `mk12_core.lib` під `znver3` і компілює `bin\strata-poly.exe` під CUDA 13 `sm_120`. `run-tests.bat` проганяє весь пакет інтеграційних тестів (`mk12-core`, сервер/токенізатор, ABI-синхронізацію Rust↔C, валідацію лаунчерів і аудит бінарника `sm_120`).

---

## Запуск у консолі (`PStrata MK START`)

Як і `PolyStrata START` на робочому столі, у проєкті є інтерактивний консольний лаунчер, який зупиняє попередні інстанси на порту `8080`, перевіряє `guard-gpu.ps1` (якщо встановлено) та запускає **Qwen4-35B-A3B** прямо у вікні консолі, щоб було видно живі логи `tok/s`, hit-rate експертів у VRAM і запити від клієнта:

- **Швидкий запуск із кореня проєкту:** `PStrata-MK-START.bat` (або `win\start-pstrata-mk.cmd`)
- **Прямий вибір пресету без меню:**
  ```cmd
  win\start-pstrata-mk.cmd q4-32k      :: UD-Q4_K_XL, 32K, Q8_0 KV + MTP
  win\start-pstrata-mk.cmd iq4-32k     :: UD-IQ4_XS,  32K (найвищий tok/s на 12 GB VRAM)
  win\start-pstrata-mk.cmd q4-64k      :: UD-Q4_K_XL, 64K (довгі кодинг-сесії в Pi)
  win\start-pstrata-mk.cmd iq4-128k    :: UD-IQ4_XS,  128K із BasinKV sparse offload
  ```
- **Зупинка і звільнення VRAM:** `win\stop-pstrata-mk.cmd`
- **Створити ярлики на робочому столі** (`PStrata MK START`, `PStrata MK STOP`, `Pi GUI (PStrata MK)`):
  ```powershell
  powershell -ExecutionPolicy Bypass -File win\create-desktop-shortcuts.ps1
  ```

Підтримуються обидва 4-біт GGUF-шарди Unsloth для `Qwen4-35B-A3B` (`UD-Q4_K_XL` та `UD-IQ4_XS`). Лаунчер автоматично шукає їх у `C:\PolyStrata-data\models\`, `PStrata-MK\models\`, `D:\Models\` (або через змінні `PSTRATA_QWEN4_Q4` / `PSTRATA_QWEN4_IQ4`). Шард 2 (11.52 GiB PLE-таблиця) підхоплюється автоматично з тієї ж теки.

Прямий запуск через `mk12-run.bat`:
```cmd
:: 32K контекст, Q8_0 KV, вбудований MTP
mk12-run.bat C:\PolyStrata-data\models\qwen4-UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 32768

:: 32K + зовнішній DFlash2 драфтер (максимум tok/s на коді)
mk12-run.bat C:\PolyStrata-data\models\qwen4-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 32768 --dflash2 C:\PolyStrata-data\models\qwen4-dflash2\model.safetensors

:: 128K довгий контекст із BasinKV sparse offload
mk12-run.bat C:\PolyStrata-data\models\qwen4-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 131072 --basinkv
```

Після запуску API доступний за адресою `http://127.0.0.1:8080/v1`.

---

## Рекомендації для Pi Harness та Pi GUI

PStrata MK повністю сумісний із **Pi Harness** та **Pi GUI** (`pi-gui.exe`) через локальний OpenAI-сумісний API `http://127.0.0.1:8080/v1` (включно з XML tool calls, компактним `<think>...</think>` та рівнями міркування `off` / `low` / `high` / `xhigh`).

### 1. Конфіг у `%USERPROFILE%\.pi\agent\models.json`
Додай профілі Qwen4 у свій `polystrata`-провайдер (або окремий провайдер `pstrata-mk` на тому ж `127.0.0.1:8080/v1`):

```json
{
  "id": "qwen4-fast",
  "name": "Qwen4-35B-A3B Fast 64k (PStrata MK)",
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
  "name": "Qwen4-35B-A3B 128k BasinKV (PStrata MK)",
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

### 2. Практичні поради саме під Pi Harness + Pi GUI на RTX 5070 (12 GB) / 32 GB RAM
1. **Тримай модель і Pi GUI розділеними:** спочатку запускай **`PStrata MK START`** (жива консоль із логами VRAM / `tok/s`), і вже потім відкривай **Pi GUI** (`Pi GUI (PStrata MK)`). Так Pi ніколи не запустить дубль моделі в GPU, а ти бачиш реальний cache hit-rate експертів на кожному кроці агента.
2. **Не задавай `samplingParams` у профілі `qwen4-fast`, якщо хочеш максимум `tok/s`:** коли запит не передає `temperature`/`top_p`, `strata-poly` лишається в greedy-режимі, де вбудований **MTP** (і особливо **DFlash2**) дає максимальний acceptance rate на коді. Для більш «творчих» відповідей використовуй офіційні параметри Qwen4 Thinking: `temperature: 1.0`, `top_p: 0.95`, `top_k: 20` (як у профілі `qwen4-128k` вище).
3. **Узгоджуй `contextWindow` у Pi з контекстом запуску:**
   - На щодень для Pi-агента (редагування файлів, рефакторинг, тули) оптимально **32K–64K (`Q8_0` KV)** — це залишає максимум із 12 GB VRAM під гарячі MoE-експерти і тримає високий `tok/s`.
   - Якщо піднімаєш **128K** — обов'язково обирай пресет **`BasinKV`** (`q4-128k` / `iq4-128k`), інакше KV-кеш з'їсть слоти експертів у 12 GB VRAM.
   - Виставляй у Pi `contextWindow` рівним (або на 4K меншим) від `--max-context`, щоб авто-компакція Pi спрацьовувала плавно, не ламаючи prompt-cache.
4. **Рівні мислення (Thinking) у Pi GUI:**
   - **`low`** — найкращий баланс для рутинних кроків Pi (пошук файлів, дрібні правки, shell-команди): мінімум зайвих `<think>`-токенів, швидкий цикл інструментів.
   - **`high`** — дефолт для складного дебагу й багатофайлових змін.
   - **`xhigh`** — нативна фіча Qwen4 для важкої архітектури й алгоритмів (не тримай постійно ввімкненою на дрібних правках, бо з'їдає контекст).
5. **Кеш сесій та повторювані системні промпти Pi:** у `mk12-run.bat` уже ввімкнено `--conversation-cache-mib auto` та `--expert-profile data\expert-profile.txt`. Після 1–2 реальних кодинг-сесій у Pi файл профілю експертів набере статистику твого стилю роботи, і найгарячіші експерти для коду/tool-calling стабільно закріпляться у 12 GB VRAM (помітний приріст `tok/s` на кожному наступному запуску).
6. **Пам'ять на 32 GB RAM під час роботи Pi GUI:** Electron-додатки (Pi GUI + браузер) самі можуть забирати 4–8 GB RAM. При запуску `UD-Q4_K_XL` (21.4 GB експертів + 11.5 GB PLE) закривай зайві важкі вкладки або використовуй **`UD-IQ4_XS`** — він легший на ~4 GB, краще тримається в 12 GB VRAM і дає стабільніший `tok/s` паралельно з Pi GUI та IDE.

---

## Ліцензія та подяки
- Базова архітектура, CUDA-ядра Qwen4/BasinKV/DFlash2 і серверна частина базуються на [**PolyStrata**](https://github.com/simplexai-labs/PolyStrata) та [**Strata**](https://github.com/Niko1221/Strata).
- Поширюється за ліцензією з файлу [LICENSE](LICENSE).
