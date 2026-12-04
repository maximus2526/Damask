@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

:: run-tests.bat            what can run on this machine; a missing build product is a skip
:: run-tests.bat --release  the release gate: a missing bin\strata-poly.exe or cuobjdump is a failure
if /I "%~1"=="--release" set "PSTRATA_RELEASE=1"
:: The tokenizer the launcher extracted from the model, when there is one: the tokenizer tests then run
:: against the real vocabulary instead of being skipped.
if not defined STRATA_TOKENIZER if exist "%~dp0data\tokenizer\tokenizer.json" set "STRATA_TOKENIZER=%~dp0data\tokenizer"

echo ============================================================================
echo  PStrata MK Test Suite  [Rust/ASM mk12-core + C++ CPU kernels + Python Serve/Tokenizer/Audit]
echo ============================================================================

echo.
echo [1/3] Running Rust mk12-core unit ^& integration tests (znver3 release)...
pushd engine\rust\mk12-core
cargo test --release
if errorlevel 1 (
    popd
    echo [FAIL] Rust mk12-core tests failed!
    exit /b 1
)
popd

echo.
echo [2/3] Running the CPU-only C++ tests (built by: cmake -S engine -B engine\build -DSTRATA_BUILD_TESTS=ON)...
set "CPP_RAN="
for %%T in (mk12_cpu_experts_test cpu_x4_test) do (
    if exist "engine\build\%%T.exe" (
        set "CPP_RAN=1"
        "engine\build\%%T.exe"
        if errorlevel 1 (
            echo [FAIL] %%T failed!
            exit /b 1
        )
    )
)
if not defined CPP_RAN echo [SKIP] C++ test executables are not built.

echo.
echo [3/3] Running Python serve, tokenizer, launcher ^& release audit tests...
python -m pytest tests terminal/serve/test_qwen4.py terminal/serve/test_pstrata_mk_serve.py terminal/tools/test_strata_tokenizer.py terminal/tools/test_tokenizer_plain_spans.py -v
if errorlevel 1 (
    echo [FAIL] Python test suite failed!
    exit /b 1
)

echo.
echo [PASS] All PStrata MK release tests passed!
exit /b 0
