param(
    [string]$Choice = '',
    [switch]$Force
)

# PStrata MK interactive console launcher for Qwen4-35B-A3B (UD-Q4_K_XL / UD-IQ4_XS).
# Stops any previous PolyStrata / PStrata MK instance on port 8080, runs optional GPU guard,
# then starts Qwen4-35B-A3B directly in the console window so live tok/s & VRAM logs are visible.
$ErrorActionPreference = 'SilentlyContinue'

$Root = Split-Path -Parent $PSScriptRoot
$Engine = Join-Path $Root 'bin\strata-poly.exe'

function Find-Qwen4Shard {
    param([string]$QuantTag, [string]$EnvVar)
    $envVal = [Environment]::GetEnvironmentVariable($EnvVar)
    if ($envVal -and (Test-Path $envVal)) { return $envVal }

    $searchRoots = @(
        'C:\PolyStrata-data\models',
        (Join-Path $Root 'models'),
        'D:\Models',
        'D:\PolyStrata\models',
        "$env:USERPROFILE\Downloads"
    )
    foreach ($dir in $searchRoots) {
        if (-not (Test-Path $dir)) { continue }
        $hit = Get-ChildItem -Path $dir -Recurse -Depth 3 -Filter "*Qwen4*$QuantTag*00001-of-*.gguf" -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return $null
}

function Find-DFlash2 {
    if ($env:PSTRATA_DFLASH2 -and (Test-Path $env:PSTRATA_DFLASH2)) { return $env:PSTRATA_DFLASH2 }
    $searchRoots = @('C:\PolyStrata-data\models', (Join-Path $Root 'models'), 'D:\Models')
    foreach ($dir in $searchRoots) {
        if (-not (Test-Path $dir)) { continue }
        $hit = Get-ChildItem -Path $dir -Recurse -Depth 3 -Filter "model.safetensors" -ErrorAction SilentlyContinue |
            Where-Object { $_.DirectoryName -match 'dflash2|qwen4' } | Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return $null
}

$q4Path  = Find-Qwen4Shard -QuantTag 'Q4_K_XL' -EnvVar 'PSTRATA_QWEN4_Q4'
$iq4Path = Find-Qwen4Shard -QuantTag 'IQ4_XS'  -EnvVar 'PSTRATA_QWEN4_IQ4'
$df2Path = Find-DFlash2

$presets = @(
    @{ Key = 'q4-32k';    Label = 'Qwen4 UD-Q4_K_XL   32k   (default, fast Q8_0 KV + MTP)';     Model = $q4Path;  Ctx = 32768;  Extra = @() },
    @{ Key = 'iq4-32k';   Label = 'Qwen4 UD-IQ4_XS    32k   (fastest 4-bit on 12 GB VRAM)';     Model = $iq4Path; Ctx = 32768;  Extra = @() },
    @{ Key = 'q4-64k';    Label = 'Qwen4 UD-Q4_K_XL   64k   (Q8_0 KV, Pi coding sessions)';     Model = $q4Path;  Ctx = 65536;  Extra = @() },
    @{ Key = 'iq4-64k';   Label = 'Qwen4 UD-IQ4_XS    64k   (Q8_0 KV, Pi coding sessions)';     Model = $iq4Path; Ctx = 65536;  Extra = @() },
    @{ Key = 'q4-128k';   Label = 'Qwen4 UD-Q4_K_XL  128k   (BasinKV sparse KV offload)';       Model = $q4Path;  Ctx = 131072; Extra = @('--engine-arg=--basinkv') },
    @{ Key = 'iq4-128k';  Label = 'Qwen4 UD-IQ4_XS   128k   (BasinKV sparse KV offload)';       Model = $iq4Path; Ctx = 131072; Extra = @('--engine-arg=--basinkv') },
    @{ Key = 'q4-exact';  Label = 'Qwen4 UD-Q4_K_XL   32k   (bit-exact: no tail-skip/defer)';   Model = $q4Path;  Ctx = 32768;  Extra = @('--engine-arg=--tail-skip','--engine-arg=0','--engine-arg=--defer-rank','--engine-arg=off') }
)

if ($df2Path) {
    $presets += @{ Key = 'q4-df2';  Label = 'Qwen4 UD-Q4_K_XL   32k   (+ DFlash2 drafter)'; Model = $q4Path;  Ctx = 32768; Extra = @('--engine-arg=--dflash2', "--engine-arg=$df2Path") }
    $presets += @{ Key = 'iq4-df2'; Label = 'Qwen4 UD-IQ4_XS    32k   (+ DFlash2 drafter)'; Model = $iq4Path; Ctx = 32768; Extra = @('--engine-arg=--dflash2', "--engine-arg=$df2Path") }
}

function Show-Menu {
    Write-Host ''
    Write-Host '  ==============================================================' -ForegroundColor DarkCyan
    Write-Host '   PStrata MK  [Qwen4-35B-A3B | RTX 5070 sm_120 | Ryzen 9 5900X]' -ForegroundColor Cyan
    Write-Host '  ==============================================================' -ForegroundColor DarkCyan
    Write-Host ("   UD-Q4_K_XL : " + $(if ($q4Path)  { $q4Path }  else { '(not found - set PSTRATA_QWEN4_Q4 or drop in C:\PolyStrata-data\models)' })) -ForegroundColor DarkGray
    Write-Host ("   UD-IQ4_XS  : " + $(if ($iq4Path) { $iq4Path } else { '(not found - set PSTRATA_QWEN4_IQ4 or drop in C:\PolyStrata-data\models)' })) -ForegroundColor DarkGray
    if ($df2Path) { Write-Host ("   DFlash2    : " + $df2Path) -ForegroundColor DarkGray }
    Write-Host ''
    for ($i = 0; $i -lt $presets.Count; $i++) {
        $p = $presets[$i]
        $color = if ($p.Model) { 'White' } else { 'DarkGray' }
        Write-Host ("   {0}) {1}" -f ($i + 1), $p.Label) -ForegroundColor $color
    }
    Write-Host '   0) cancel' -ForegroundColor Yellow
    Write-Host ''
}

if (-not (Test-Path $Engine)) {
    Write-Host "  [ERROR] $Engine not found. Run mk12-build.bat first." -ForegroundColor Red
    exit 1
}

$pick = $null
if ($Choice) {
    $pick = $presets | Where-Object { $_.Key -eq $Choice.ToLower() } | Select-Object -First 1
} else {
    Show-Menu
    $defaultIdx = if ($q4Path) { 1 } elseif ($iq4Path) { 2 } else { 1 }
    $answer = Read-Host "  Number (Enter = $defaultIdx)"
    if ($answer -eq '0') { Write-Host '  cancelled'; exit 0 }
    $index = if ([string]::IsNullOrWhiteSpace($answer)) { $defaultIdx } else { [int]$answer }
    if ($index -lt 1 -or $index -gt $presets.Count) { Write-Host '  wrong number' -ForegroundColor Red; exit 1 }
    $pick = $presets[$index - 1]
}

if (-not $pick) { Write-Host "  unknown choice: $Choice" -ForegroundColor Red; exit 1 }

$modelPath = $pick.Model
if (-not $modelPath -or -not (Test-Path $modelPath)) {
    Write-Host ''
    Write-Host '  Model shard 1 not found automatically.' -ForegroundColor Yellow
    $modelPath = (Read-Host '  Paste full path to Qwen4-35B-A3B-...-00001-of-00002.gguf').Trim('"')
    if (-not $modelPath -or -not (Test-Path $modelPath)) {
        Write-Host "  [ERROR] File not found: $modelPath" -ForegroundColor Red
        exit 1
    }
}

Write-Host ''
Write-Host '  Stopping any running PolyStrata / PStrata MK server on port 8080...' -ForegroundColor DarkGray
Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'serve[\\/]server\.py' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Get-Process strata-poly -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 2

$guardScript = "$env:USERPROFILE\.local\bin\guard-gpu.ps1"
if (Test-Path $guardScript) {
    if ($Force) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File $guardScript -Force
    } else {
        & powershell -NoProfile -ExecutionPolicy Bypass -File $guardScript
    }
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

Write-Host ("  Starting in console: " + $pick.Label) -ForegroundColor Green
Write-Host ("  API endpoint       : http://127.0.0.1:8080/v1  (Pi GUI / OpenAI / Anthropic)") -ForegroundColor Cyan
Write-Host ''

# Run directly in THIS console window so live tok/s, VRAM hit-rate & Pi requests stay visible
$runBat = Join-Path $Root 'mk12-run.bat'
& cmd.exe /c "`"$runBat`" `"$modelPath`" $($pick.Ctx) $($pick.Extra -join ' ')"
exit $LASTEXITCODE
