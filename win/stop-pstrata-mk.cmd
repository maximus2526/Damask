@echo off
setlocal
title PStrata MK: STOP
echo Stopping PStrata MK server...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'serve[\\/]server\.py' }; foreach ($x in $p) { Write-Host ('  stopping python ' + $x.ProcessId); Stop-Process -Id $x.ProcessId -Force -ErrorAction SilentlyContinue }; Get-Process strata-poly -ErrorAction SilentlyContinue | ForEach-Object { Write-Host ('  stopping strata-poly ' + $_.Id); Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }"
ping -n 3 127.0.0.1 >nul
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-WebRequest 'http://127.0.0.1:8080/health' -UseBasicParsing -TimeoutSec 2 | Out-Null; Write-Host 'WARNING: port 8080 still answering' -ForegroundColor Yellow } catch { Write-Host 'PStrata MK stopped cleanly' -ForegroundColor Green }"
echo.
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
ping -n 4 127.0.0.1 >nul
exit /b 0
