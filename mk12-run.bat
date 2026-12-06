@echo off
setlocal enabledelayedexpansion
set "ROOT=%~dp0"
cd /d "%ROOT%"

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

set "MODEL=%~1"
if not exist "%MODEL%" (
    echo [ERROR] Model file not found: "%MODEL%"
    exit /b 1
)

:: win\tune-damask.ps1 writes this PC's settings here: DAMASK_CTX (the default context) and DAMASK_EXTRA (engine
:: flags, before the ones given here, which win).
if exist "%ROOT%data\damask-tuned.cmd" call "%ROOT%data\damask-tuned.cmd"

:: The context is optional: the second argument is taken as it only when it is a number, so
:: "mk12-run.bat model.gguf --basinkv" keeps the default and passes --basinkv to the engine.
set "CTX=32768"
if defined DAMASK_CTX set "CTX=!DAMASK_CTX!"
set "CTX_ARG=%~2"
shift
if defined CTX_ARG (
    set "CTX_IS_NUM=1"
    for /f "delims=0123456789" %%D in ("!CTX_ARG!") do set "CTX_IS_NUM="
    if defined CTX_IS_NUM (
        set "CTX=!CTX_ARG!"
        shift
    )
)

:: Auto-wrap the remaining engine flags as --engine-arg ...
set "EXTRA="
if defined DAMASK_EXTRA for %%A in (!DAMASK_EXTRA!) do set EXTRA=!EXTRA! --engine-arg "%%~A"
:loop_args
if "%~1"=="" goto done_args
set "ARG=%~1"
if /I "!ARG!"=="--vision" (
    set "VISION=%~2"
    shift
    shift
    goto loop_args
)
if /I "!ARG:~0,9!"=="--vision=" (
    set "VISION=!ARG:~9!"
    shift
    goto loop_args
)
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

set "ENGINE=%ROOT%bin\strata-poly.exe"
if not exist "%ENGINE%" (
    rem quoted: a ")" in the path would close this block
    echo [ERROR] "%ENGINE%" not found. Run mk12-build.bat first.
    exit /b 1
)
for %%V in (v13.2 v13.1 v13.0) do (
    if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V\bin\x64" (
        set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V\bin\x64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V\bin;!PATH!"
        goto :cuda_rt_ok
    )
)
:cuda_rt_ok

set "DATA_DIR=%ROOT%data"
if not exist "%DATA_DIR%" mkdir "%DATA_DIR%"
set "TOK_DIR=%DATA_DIR%\tokenizer"
set "PROFILE=%DATA_DIR%\expert-profile.txt"

:: Extract Qwen4 tiktoken tokenizer from GGUF shard 1 once (writes into %DATA_DIR%\tokenizer\)
if not exist "%TOK_DIR%\vocab.json" (
    echo [MK-12] Extracting Qwen4 tokenizer from GGUF...
    python terminal\tools\strata_tokenizer.py --gguf "%MODEL%" --out "%DATA_DIR%"
    if errorlevel 1 exit /b 1
)

:: Pictures: strata-vision (the mmproj reader) is wired into the server when both it and an mmproj file are
:: present. DAMASK_MMPROJ overrides the search; otherwise mmproj*.gguf beside the model shard or one folder up.
for %%F in ("%MODEL%") do set "MODEL_DIR=%%~dpF"
set "VISION_EXE=%ROOT%bin\strata-vision.exe"
if not defined VISION if defined DAMASK_VISION set "VISION=%DAMASK_VISION%"
if not defined VISION set "VISION=auto"
set "MMPROJ=%DAMASK_MMPROJ%"
if not defined MMPROJ for %%F in ("!MODEL_DIR!mmproj*.gguf") do if not defined MMPROJ set "MMPROJ=%%~fF"
if not defined MMPROJ for %%F in ("!MODEL_DIR!..\mmproj*.gguf") do if not defined MMPROJ set "MMPROJ=%%~fF"
if /I not "!VISION!"=="off" if defined MMPROJ if not exist "!VISION_EXE!" (
    echo [Damask] mmproj found but bin\strata-vision.exe is missing: run terminal\tools\vision\build.bat
    set "VISION=off"
)

:: Start OpenAI + Anthropic API server on http://127.0.0.1:8080/v1
:: Generate run-config JSON for terminal\serve\server.py (--engine strata --config ...)
set "RUN_CFG=%DATA_DIR%\damask-run.json"
python -c "import json,sys,os; exe,model,tok,prof,ctx,out,vex,mm,vm=sys.argv[1:10]; raw=sys.argv[10:]; extra=[a[13:] if a.startswith('--engine-arg=') else a for a in raw if not a=='--engine-arg']; extra=['--draft-model' if x=='--dflash2' else x for x in extra]; args=['--model',model,'--max-context',str(ctx),'--expert-profile',prof,'--conversation-cache-mib','auto']+extra; cfg={'exe':exe,'tokenizer':tok,'model_name':'qwen4-35b-a3b','family':'qwen4','arch':'qwen4exp','backend':'cuda','drafting':'dflash2' if '--draft-model' in args else 'mtp','args':args}; mode=(vm or 'auto').strip().lower(); vis=(mode not in ('off','none')) and os.path.isfile(vex) and bool(mm) and os.path.isfile(mm); cfg.update({'vision':{'exe':vex,'mmproj':mm,'model':model,'gpu':mode=='gpu','elastic':mode in ('cpu','auto')}} if vis else {}); open(out,'w',encoding='utf-8').write(json.dumps(cfg,indent=2))" "%ENGINE%" "%MODEL%" "%TOK_DIR%" "%PROFILE%" "%CTX%" "%RUN_CFG%" "%VISION_EXE%" "%MMPROJ%" "%VISION%" %EXTRA%
if errorlevel 1 exit /b 1
if defined MMPROJ if /I not "!VISION!"=="off" echo [Damask] pictures: !VISION! - !MMPROJ!

echo [Damask] Starting Qwen4-35B-A3B API server (ctx=%CTX%)...
python terminal\serve\server.py ^
    --engine strata ^
    --config "%RUN_CFG%" ^
    --tokenizer "%TOK_DIR%" ^
    --host 127.0.0.1 ^
    --port 8080
