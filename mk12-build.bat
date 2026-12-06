@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================================
echo  MK-12Strata Builder  [Qwen4-35B-A3B  ^|  RTX 30/40/50  ^|  AVX2 x86-64-v3]
echo ============================================================================

:: 0. Load MSVC x64 developer environment (CUDA 13.0 officially supports VS 2022 & VS 2019;
::    VS 18 / MSVC 14.51 crashes CUDA 13.0 cudafe++, so prefer VS 2022 / VS 2019 BuildTools first)
set "VCVARS="
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
    set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" (
    set "VCVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
)
rem Any other VS 2019/2022 edition or install folder (Professional, Enterprise, another drive)
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not defined VCVARS if exist "!VSWHERE!" for /f "usebackq delims=" %%I in (`^""!VSWHERE!" -latest -products * -version "[16.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath^"`) do if exist "%%I\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%I\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS (
    echo [ERROR] MSVC vcvars64.bat not found! Install Visual Studio C++ Build Tools.
    exit /b 1
)
call "!VCVARS!" >nul

:: Prefer CUDA 13.x explicitly when installed alongside older toolkits
for %%V in (v13.2 v13.1 v13.0) do (
    if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V\bin\nvcc.exe" (
        set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V"
        set "PATH=!CUDA_PATH!\bin;!PATH!"
        goto :cuda_found
    )
)
:cuda_found

:: Include pip-installed cmake / ninja if present
for /f "delims=" %%P in ('python -c "import cmake; print(cmake.CMAKE_BIN_DIR)" 2^>nul') do set "PATH=%%P;!PATH!"
for /f "delims=" %%P in ('python -c "import ninja; print(ninja.BIN_DIR)" 2^>nul') do set "PATH=%%P;!PATH!"

:: 1. Build & test Rust + Zen 3 AVX2/FMA3/F16C + ASM core (mk12_core.lib)
where cargo >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Rust/cargo not found in PATH. Install from https://rustup.rs
    exit /b 1
)
echo.
echo [1/3] Running mk12-core Rust/ASM parity tests ^& release znver3 build...
pushd engine\rust\mk12-core
cargo test --release
if errorlevel 1 ( popd & exit /b 1 )
cargo build --release
if errorlevel 1 ( popd & exit /b 1 )
popd

:: 2. Verify CMake + CUDA 13.0+
where cmake >nul 2>&1
if errorlevel 1 (
    echo [ERROR] cmake not found. Run: python -m pip install --user cmake ninja
    exit /b 1
)
where nvcc >nul 2>&1
if errorlevel 1 (
    echo [ERROR] nvcc not found. Install NVIDIA CUDA Toolkit 13.0+.
    exit /b 1
)
for /f "tokens=*" %%v in ('nvcc --version ^| findstr /C:"release "') do set "NVCC_VER=%%v"
echo [INFO] !NVCC_VER!

:: 3. Configure & build strata-poly.exe for RTX 30/40/50.  MK12_CUDA_ARCHS=120 builds for RTX 50 only (faster).
rem win\tune-damask.ps1 writes this PC's card there; MK12_CUDA_ARCHS set by hand wins
if not defined MK12_CUDA_ARCHS if exist "data\damask-tuned.cmd" call "data\damask-tuned.cmd"
if not defined MK12_CUDA_ARCHS set "MK12_CUDA_ARCHS=86-real;89-real;120"
echo.
echo [2/3] Configuring CMake (CUDA 13, GPU archs !MK12_CUDA_ARCHS! + x86-64-v3 AVX2 + mk12_core)...
set "GEN_ARG="
where ninja >nul 2>&1
if not errorlevel 1 set "GEN_ARG=-G Ninja"

set "NVCC_EXE=!CUDA_PATH:\=/!/bin/nvcc.exe"
if not exist "!CUDA_PATH!\bin\nvcc.exe" (
    for /f "delims=" %%N in ('where nvcc') do set "NVCC_EXE=%%N"
)

cmake -S engine -B engine\build !GEN_ARG! ^
    -DCMAKE_BUILD_TYPE=Release ^
    "-DCMAKE_CUDA_ARCHITECTURES=!MK12_CUDA_ARCHS!" ^
    -DCMAKE_CUDA_COMPILER="!NVCC_EXE!" ^
    -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler" ^
    -DSTRATA_BUILD_TESTS=OFF
if errorlevel 1 exit /b 1

echo.
rem MK12_BUILD_JOBS=4 mk12-build.bat keeps a machine that is busy with something else responsive
if not defined MK12_BUILD_JOBS set "MK12_BUILD_JOBS=%NUMBER_OF_PROCESSORS%"
echo [3/3] Compiling strata-poly.exe (!MK12_BUILD_JOBS! parallel jobs)...
cmake --build engine\build --target strata-poly --config Release -j !MK12_BUILD_JOBS!
if errorlevel 1 exit /b 1

if not exist bin mkdir bin
set "BUILT_EXE="
if exist engine\build\strata-poly.exe set "BUILT_EXE=engine\build\strata-poly.exe"
if not defined BUILT_EXE if exist engine\build\Release\strata-poly.exe set "BUILT_EXE=engine\build\Release\strata-poly.exe"
if not defined BUILT_EXE (
    echo [ERROR] The build finished but strata-poly.exe was not found under engine\build.
    exit /b 1
)
copy /Y "!BUILT_EXE!" bin\strata-poly.exe >nul
if errorlevel 1 (
    echo [ERROR] Could not replace bin\strata-poly.exe. Stop the running server first, then build again.
    exit /b 1
)
if exist "!CUDA_PATH!\bin\x64\cudart64_13.dll" copy /Y "!CUDA_PATH!\bin\x64\cudart64_13.dll" bin\ >nul
if exist "!CUDA_PATH!\bin\x64\cublas64_13.dll" copy /Y "!CUDA_PATH!\bin\x64\cublas64_13.dll" bin\ >nul
if exist "!CUDA_PATH!\bin\x64\cublasLt64_13.dll" copy /Y "!CUDA_PATH!\bin\x64\cublasLt64_13.dll" bin\ >nul

echo.
echo [DONE] Built: %~dp0bin\strata-poly.exe
exit /b 0
