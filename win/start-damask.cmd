@echo off
setlocal
title Damask: START (Qwen4-35B-A3B)
rem shift moves %0 too, so the script's own folder is taken before any shift
for %%I in ("%~f0") do set "HERE=%%~dpI"
rem Usage:
rem   start-damask.cmd                            interactive wizard (model -> context -> pictures)
rem   start-damask.cmd iq4-32k                    a preset, no questions
rem   start-damask.cmd abl-32k --vision gpu       preset + picture reader on the card
rem   start-damask.cmd iq4-64k -Vision cpu        picture reader on demand, no VRAM
rem   start-damask.cmd abl-32k -DryRun            print the command, start nothing
rem   start-damask.cmd iq4-32k --force            skip the GPU guard
rem
rem Keys: model q4 | iq4 | abl ; context 32k | 64k | 128k | df2 | exact ;
rem       vision off | cpu | ram | gpu

set "P1=%~1"
set "ARGS="
if not "%P1%"=="" shift
:collect
if "%~1"=="" goto run
set "ARGS=%ARGS% %1"
shift
goto collect
:run

rem PowerShell wants -Name, not --name
if defined ARGS set "ARGS=%ARGS:--vision=-Vision%"
if defined ARGS set "ARGS=%ARGS:--force=-Force%"
if defined ARGS set "ARGS=%ARGS:--dryrun=-DryRun%"

if "%P1:~0,1%"=="-" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%HERE%start-qwen4.ps1" %P1% %ARGS%
) else if defined P1 (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%HERE%start-qwen4.ps1" -Choice "%P1%" %ARGS%
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%HERE%start-qwen4.ps1" %ARGS%
)

set "RC=%errorlevel%"
if not "%RC%"=="0" (
  echo.
  echo Press any key to close.
  pause >nul
)
exit /b %RC%
