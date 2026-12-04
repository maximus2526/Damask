@echo off
setlocal
title PStrata MK: START (Qwen4-35B-A3B)
rem Usage:
rem   start-pstrata-mk.cmd              -> interactive console menu
rem   start-pstrata-mk.cmd q4-32k       -> Qwen4 UD-Q4_K_XL 32K (fast Q8_0 KV)
rem   start-pstrata-mk.cmd iq4-32k      -> Qwen4 UD-IQ4_XS  32K (fastest 4-bit)
rem   start-pstrata-mk.cmd q4-128k      -> Qwen4 UD-Q4_K_XL 128K (BasinKV)
rem   start-pstrata-mk.cmd iq4-128k     -> Qwen4 UD-IQ4_XS  128K (BasinKV)
rem   start-pstrata-mk.cmd q4-32k --force

set "P1=%~1"
set "P2=%~2"
set "ARGS="
if /I "%P2%"=="--force" set "ARGS=-Force"
if /I "%P1%"=="--force" (
  set "ARGS=-Force"
  set "P1="
)

if defined P1 (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-qwen4.ps1" -Choice "%P1%" %ARGS%
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-qwen4.ps1" %ARGS%
)

set "RC=%errorlevel%"
if not "%RC%"=="0" (
  echo.
  echo Press any key to close.
  pause >nul
)
exit /b %RC%
