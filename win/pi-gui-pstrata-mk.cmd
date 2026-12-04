@echo off
setlocal
title Pi GUI (PStrata MK)
rem Opens Pi GUI only. Start the Qwen4-35B-A3B model in console first with "PStrata MK START".
set "PIGUI=%LOCALAPPDATA%\Programs\@pi-guidesktop\pi-gui.exe"
if not exist "%PIGUI%" (
    rem quoted: a ")" in the path (a user folder like "John (Work)") would close this block
    echo [ERROR] Pi GUI not found at: "%PIGUI%"
    pause
    exit /b 1
)
start "" "%PIGUI%"
exit /b 0
