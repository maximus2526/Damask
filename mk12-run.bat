@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

:: MK-12Strata Launcher for Qwen4-35B-A3B (UD-Q4_K_XL / UD-IQ4_XS)
:: Tuned for RTX 5070 12 GB (sm_120, PCIe 3.0 x16) + Ryzen 9 5900X (12C Zen 3) + 32 GB RAM
::
:: Usage:
::   mk12-run.bat <path-to-Qwen4-shard-1.gguf> [context] [extra flags...]
:: Examples:
::   mk12-run.bat C:\PolyStrata-data\models\qwen4-UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 32768
::   mk12-run.bat C:\PolyStrata-data\models\qwen4-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 131072 --basinkv
::   mk12-run.bat <shard1.gguf> 32768 --dflash2 C:\PolyStrata-data\models\qwen4-dflash2\model.safetensors

if "%~1"=="" (
    echo Usage: mk12-run.bat ^<path-to-Qwen4-shard-1.gguf^> [max_context=32768] [extra strata-poly flags...]
    echo.
    echo Built-in MK-12Strata hardware defaults:
    echo   --threads 12          ^(12 physical CCD-pinned Zen 3 cores via mk12-core^)
    echo   --vram-pool           ^(persistent VMM pool maximizing RTX 5070 12 GB expert slots^)
    echo   --kv q8_0             ^(halves KV VRAM; auto-switches to FP16 when --basinkv is used^)
    echo   --tail-skip 4         ^(skip cold low-weight tail experts; pass --tail-skip 0 for bit-exact^)
    echo   --defer-rank 4        ^(async CPU/GPU expert deferral overlap; pass --defer-rank off to disable^)
    echo   --stage-ring 1        ^(double-buffered PCIe 3.0 x16 DMA ring^)
    echo   --lock-experts OFF    ^(keeps 11.52 GiB PLE shard warm in Windows file cache on 32 GB RAM^)
    exit /b 1
)

set MODEL=%~1
set CTX=%~2
if "%CTX%"=="" set CTX=32768

:: Shift off first two args; auto-wrap extra engine flags as --engine-arg=...
set EXTRA=
shift
if not "%~1"=="" shift
:loop_args
if "%~1"=="" goto done_args
set "ARG=%~1"
if /I "!ARG:~0,13!"=="--engine-arg=" (
    set EXTRA=!EXTRA! "!ARG!"
) else if /I "!ARG!"=="--engine-arg" (
    set EXTRA=!EXTRA! --engine-arg "%~2"
    shift
) else (
    set EXTRA=!EXTRA! --engine-arg "!ARG!"
)
shift
goto loop_args
:done_args

set ENGINE=%~dp0bin\strata-poly.exe
if not exist "%ENGINE%" (
    echo [ERROR] %ENGINE% not found. Run mk12-build.bat first!
    exit /b 1
)
for %%V in (v13.2 v13.1 v13.0) do (
    if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V\bin\x64" (
        set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V\bin\x64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V\bin;!PATH!"
        goto :cuda_rt_ok
    )
)
:cuda_rt_ok

set DATA_DIR=%~dp0data
if not exist "%DATA_DIR%" mkdir "%DATA_DIR%"
set TOK_DIR=%DATA_DIR%\tokenizer
set PROFILE=%DATA_DIR%\expert-profile.txt

:: Extract Qwen4 tiktoken tokenizer from GGUF shard 1 once (writes into %DATA_DIR%\tokenizer\)
if not exist "%TOK_DIR%\tokenizer.json" (
    echo [MK-12] Extracting Qwen4 tokenizer from GGUF...
    python terminal\tools\strata_tokenizer.py --gguf "%MODEL%" --out "%DATA_DIR%"
    if errorlevel 1 exit /b 1
)

:: Start OpenAI + Anthropic API server on http://127.0.0.1:8080/v1
echo [MK-12] Starting Qwen4-35B-A3B API server (ctx=%CTX%, RTX 5070 12 GB + Ryzen 9 5900X)...
python terminal\serve\server.py ^
    --engine "%ENGINE%" ^
    --model "%MODEL%" ^
    --tokenizer "%TOK_DIR%" ^
    --host 127.0.0.1 ^
    --port 8080 ^
    --engine-arg=--max-context --engine-arg=%CTX% ^
    --engine-arg=--expert-profile --engine-arg="%PROFILE%" ^
    --engine-arg=--conversation-cache-mib --engine-arg=auto ^
    %EXTRA%
