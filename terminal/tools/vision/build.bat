@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
set "ROOT=%~dp0..\..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"

echo ============================================================================
echo  Building strata-vision (Qwen4 mmproj picture reader)
echo  CUDA sm_120 + AVX2, from terminal\tools\vision
echo ============================================================================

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
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not defined VCVARS if exist "!VSWHERE!" for /f "usebackq delims=" %%I in (`"!VSWHERE!" -latest -products * -version "[16.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do if exist "%%I\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%I\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS (
    echo [ERROR] MSVC vcvars64.bat not found.
    exit /b 1
)
call "!VCVARS!" >nul

for %%V in (v13.2 v13.1 v13.0) do (
    if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V\bin\nvcc.exe" (
        set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V"
        set "PATH=!CUDA_PATH!\bin;!PATH!"
        goto :cuda_found
    )
)
:cuda_found

for /f "delims=" %%P in ('python -c "import cmake; print(cmake.CMAKE_BIN_DIR)" 2^>nul') do set "PATH=%%P;!PATH!"
for /f "delims=" %%P in ('python -c "import ninja; print(ninja.BIN_DIR)" 2^>nul') do set "PATH=%%P;!PATH!"

where cmake >nul 2>&1 || (echo [ERROR] cmake not found & exit /b 1)
where nvcc  >nul 2>&1 || (echo [ERROR] nvcc not found & exit /b 1)

cmake -S . -B build -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DSTRATA_VISION_CUDA=ON ^
    -DCMAKE_CUDA_ARCHITECTURES=120 ^
    -DCMAKE_CUDA_COMPILER="!CUDA_PATH!\bin\nvcc.exe" ^
    -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler" ^
    -DSTRATA_PORTABLE=OFF
if errorlevel 1 exit /b 1

cmake --build build --target strata-vision
if errorlevel 1 exit /b 1

if not exist "%ROOT%\bin" mkdir "%ROOT%\bin"
copy /y "build\bin\strata-vision.exe" "%ROOT%\bin\strata-vision.exe" >nul
if errorlevel 1 (
    echo [ERROR] build\bin\strata-vision.exe not produced
    exit /b 1
)
echo.
echo [DONE] Built: %ROOT%\bin\strata-vision.exe
