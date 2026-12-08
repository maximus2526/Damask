param(
    [string]$Choice = '',
    [string]$Vision = '',
    [switch]$Force,
    [switch]$DryRun
)

# Damask interactive launcher for Qwen4-35B-A3B.
# Step by step: model -> context -> pictures -> summary, then the console engine starts in this window.
#
#   Damask START                         the wizard
#   start-damask.cmd iq4-32k             a preset, no questions
#   start-damask.cmd abl-32k --vision gpu
#   start-damask.cmd iq4-64k -Vision cpu -DryRun   (prints the command only)
#
# Keys: model q4 | iq4 | abl ; context 32k | 64k | 128k | df2 | exact ; vision off | cpu | ram | gpu
$ErrorActionPreference = 'SilentlyContinue'

$Root = Split-Path -Parent $PSScriptRoot
$Engine = Join-Path $Root 'bin\strata-poly.exe'
$VisionExe = Join-Path $Root 'bin\strata-vision.exe'

function Find-Qwen4Shard {
    param([string]$QuantTag, [string]$EnvVar, [switch]$Abliterated)
    if ($EnvVar) {
        $envVal = [Environment]::GetEnvironmentVariable($EnvVar)
        if ($envVal -and (Test-Path $envVal)) { return $envVal }
    }
    $searchRoots = @(
        'C:\PolyStrata-data\models',
        (Join-Path $Root 'models'),
        'D:\Models',
        'D:\PolyStrata\models',
        "$env:USERPROFILE\Downloads"
    )
    foreach ($dir in $searchRoots) {
        if (-not (Test-Path $dir)) { continue }
        # Sorted: with two IQ4_XS models under one root the old "first hit" picked whichever the
        # filesystem returned first, which silently switched models between runs.
        $hit = Get-ChildItem -Path $dir -Recurse -Depth 3 -Filter "*Qwen4*$QuantTag*00001-of-*.gguf" -ErrorAction SilentlyContinue |
            Where-Object { if ($Abliterated) { $_.Name -match 'abliterated|uncensored' } else { $_.Name -notmatch 'abliterated|uncensored' } } |
            Sort-Object FullName | Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return $null
}

function Find-DFlash2 {
    if ($env:DAMASK_DFLASH2 -and (Test-Path $env:DAMASK_DFLASH2)) { return $env:DAMASK_DFLASH2 }
    foreach ($dir in @('C:\PolyStrata-data\models', (Join-Path $Root 'models'), 'D:\Models')) {
        if (-not (Test-Path $dir)) { continue }
        $hit = Get-ChildItem -Path $dir -Recurse -Depth 3 -Filter "model.safetensors" -ErrorAction SilentlyContinue |
            Where-Object { $_.DirectoryName -match 'dflash2|qwen4' } | Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return $null
}

function Find-Mmproj([string]$modelPath) {
    if ($env:DAMASK_MMPROJ -and (Test-Path $env:DAMASK_MMPROJ)) { return $env:DAMASK_MMPROJ }
    if (-not $modelPath) { return $null }
    $dir = Split-Path $modelPath -Parent
    foreach ($d in @($dir, (Split-Path $dir -Parent))) {
        $hit = Get-ChildItem -Path $d -Filter 'mmproj*.gguf' -File -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return $null
}

function Read-Choice {
    param([string]$Title, [string[]]$Items, [int]$Default, [switch]$AllowBack)
    Write-Host ''
    Write-Host "  $Title" -ForegroundColor Cyan
    for ($i = 0; $i -lt $Items.Count; $i++) {
        $color = if ($i + 1 -eq $Default) { 'White' } else { 'Gray' }
        Write-Host ("   {0}) {1}" -f ($i + 1), $Items[$i]) -ForegroundColor $color
    }
    if ($AllowBack) { Write-Host '   b) back' -ForegroundColor DarkYellow }
    Write-Host '   0) cancel' -ForegroundColor Yellow
    while ($true) {
        $answer = Read-Host ("  Choice (Enter = {0})" -f $Default)
        if ([string]::IsNullOrWhiteSpace($answer)) { return $Default }
        if ($answer -eq '0') { return 0 }
        if ($AllowBack -and $answer -ieq 'b') { return -1 }
        $n = 0
        if ([int]::TryParse($answer, [ref]$n) -and $n -ge 1 -and $n -le $Items.Count) { return $n }
        Write-Host '  wrong number' -ForegroundColor Red
    }
}

function Show-Header {
    Write-Host ''
    Write-Host '  ==============================================================' -ForegroundColor DarkCyan
    Write-Host '   Damask  [Qwen4-35B-A3B | RTX 30/40/50 | AVX2 CPU]' -ForegroundColor Cyan
    Write-Host '  ==============================================================' -ForegroundColor DarkCyan
}

# ---- what the machine has -------------------------------------------------
$q4Path = Find-Qwen4Shard -QuantTag 'Q4_K_XL' -EnvVar 'DAMASK_QWEN4_Q4'
$iq4Path = Find-Qwen4Shard -QuantTag 'IQ4_XS' -EnvVar 'DAMASK_QWEN4_IQ4'
$ablPath = Find-Qwen4Shard -QuantTag 'IQ4_XS' -Abliterated
$df2Path = Find-DFlash2

$models = @(
    @{ Key = 'iq4'; Label = 'Qwen4-35B-A3B  UD-IQ4_XS       (stock, 19.1 GB, fastest 4-bit)'; Path = $iq4Path },
    @{ Key = 'q4'; Label = 'Qwen4-35B-A3B  UD-Q4_K_XL      (stock, 21.4 GB, a bit better)'; Path = $q4Path },
    @{ Key = 'abl'; Label = 'Qwen4-35B-A3B  Uncensored      (abliterated UD-IQ4_XS, 19.1 GB)'; Path = $ablPath }
)

$contexts = @(
    @{ Key = '32k'; Label = '32K   (32768, fast: Q8_0 KV, the Pi default)'; Ctx = 32768; Extra = @() },
    @{ Key = '64k'; Label = '64K   (65536, longer Pi sessions)'; Ctx = 65536; Extra = @() },
    @{ Key = '128k'; Label = '128K  (131072, BasinKV sparse KV offload)'; Ctx = 131072; Extra = @('--basinkv') },
    @{ Key = '256k'; Label = '256K  (262144, BasinKV sparse KV offload)'; Ctx = 262144; Extra = @('--basinkv') }
)
if ($df2Path) { $contexts += @{ Key = 'df2'; Label = '32K + DFlash2 drafter (fastest on code)'; Ctx = 32768; Extra = @('--dflash2', $df2Path) } }
$contexts += @{ Key = 'exact'; Label = '32K bit-exact (no tail-skip, no defer)'; Ctx = 32768; Extra = @('--tail-skip', '0', '--defer-rank', 'off') }

$model = $null
$context = $null
$visionMode = ''

if (-not (Test-Path $Engine)) {
    Write-Host "  [ERROR] $Engine not found. Run mk12-build.bat first." -ForegroundColor Red
    exit 1
}

# ---- non-interactive: a preset key ----------------------------------------
if ($Choice) {
    $cut = $Choice.LastIndexOf('-')
    if ($cut -lt 1) { Write-Host "  unknown choice: $Choice (use iq4-32k, abl-64k, q4-df2, ...)" -ForegroundColor Red; exit 1 }
    $mk = $Choice.Substring(0, $cut).ToLower()
    $ck = $Choice.Substring($cut + 1).ToLower()
    $model = $models | Where-Object { $_.Key -eq $mk } | Select-Object -First 1
    $context = $contexts | Where-Object { $_.Key -eq $ck } | Select-Object -First 1
    if (-not $model) { Write-Host "  unknown model '$mk' (q4, iq4, abl)" -ForegroundColor Red; exit 1 }
    if (-not $context) { Write-Host "  unknown context '$ck' (32k, 64k, 128k, 256k, df2, exact)" -ForegroundColor Red; exit 1 }
    $visionMode = if ($Vision) { $Vision.ToLower() } elseif ($env:DAMASK_VISION) { $env:DAMASK_VISION.ToLower() } else { 'auto' }
}

# ---- interactive: model -> context -> pictures -> summary -----------------
if (-not $Choice) {
    $step = 1
    while ($true) {
        if ($step -eq 1) {
            Show-Header
            $items = @()
            $default = 1
            for ($i = 0; $i -lt $models.Count; $i++) {
                $m = $models[$i]
                if ($m.Path) {
                    $items += $m.Label
                    if ($m.Key -eq 'iq4') { $default = $i + 1 }
                } else {
                    $items += $m.Label + '   [not found]'
                }
            }
            Write-Host ''
            Write-Host ('   models under C:\PolyStrata-data\models') -ForegroundColor DarkGray
            $pick = Read-Choice -Title 'Step 1/3  Model' -Items $items -Default $default
            if ($pick -eq 0) { Write-Host '  cancelled' -ForegroundColor Yellow; exit 0 }
            $model = $models[$pick - 1]
            $step = 2
        } elseif ($step -eq 2) {
            $items = @($contexts | ForEach-Object { $_.Label })
            $pick = Read-Choice -Title ('Step 2/3  Context   [' + $model.Key + ']') -Items $items -Default 1 -AllowBack
            if ($pick -eq 0) { Write-Host '  cancelled' -ForegroundColor Yellow; exit 0 }
            if ($pick -eq -1) { $step = 1; continue }
            $context = $contexts[$pick - 1]
            $step = 3
        } elseif ($step -eq 3) {
            $mmproj = Find-Mmproj $model.Path
            if ($mmproj -and (Test-Path $VisionExe)) {
                $items = @(
                    'off   - no picture reader (the engine uses no VRAM for it)',
                    'cpu   - on demand: starts with the first picture, stops after 120 s idle, 0 VRAM, ~1.2 s a picture',
                    'ram   - always in RAM: 0 VRAM, ~1 GiB RAM, no start delay, ~1.2 s a picture',
                    'gpu   - always on the card: ~1.1 GiB VRAM, ~35 ms a picture'
                )
                Write-Host ''
                Write-Host ('   mmproj: ' + $mmproj) -ForegroundColor DarkGray
                $pick = Read-Choice -Title 'Step 3/3  Pictures (vision)' -Items $items -Default 2 -AllowBack
                if ($pick -eq 0) { Write-Host '  cancelled' -ForegroundColor Yellow; exit 0 }
                if ($pick -eq -1) { $step = 2; continue }
                $visionMode = @('off', 'cpu', 'ram', 'gpu')[$pick - 1]
            } else {
                $visionMode = 'off'
                Write-Host ''
                if (-not $mmproj) { Write-Host '  pictures: no mmproj*.gguf beside the model or one folder up' -ForegroundColor DarkGray }
                if (-not (Test-Path $VisionExe)) { Write-Host '  pictures: bin\strata-vision.exe is missing (terminal\tools\vision\build.bat)' -ForegroundColor DarkGray }
                Write-Host '  pictures: off' -ForegroundColor DarkGray
            }
            $step = 4
        } else {
            $extra = @($context.Extra)
            if ($visionMode -and $visionMode -ne 'auto') { $extra += @('--vision', $visionMode) }
            $label = if ($visionMode) { $visionMode } else { 'off' }
            Write-Host ''
            Write-Host '  --------------------------------------------------------------' -ForegroundColor DarkCyan
            Write-Host ('   model    : ' + $model.Label) -ForegroundColor White
            Write-Host ('   path     : ' + $model.Path) -ForegroundColor DarkGray
            Write-Host ('   context  : ' + $context.Label) -ForegroundColor White
            Write-Host ('   pictures : ' + $label) -ForegroundColor White
            Write-Host ('   command  : mk12-run.bat <model> ' + $context.Ctx + ' ' + ($extra -join ' ')) -ForegroundColor DarkGray
            Write-Host '  --------------------------------------------------------------' -ForegroundColor DarkCyan
            $go = Read-Host '  Enter = start, b = back, 0 = cancel'
            if ($go -eq '0') { Write-Host '  cancelled' -ForegroundColor Yellow; exit 0 }
            if ($go -ieq 'b') { $step = 3; continue }
            break
        }
    }
}

# ---- model file check / manual path --------------------------------------
$modelPath = $model.Path
if (-not $modelPath -or -not (Test-Path $modelPath)) {
    if ($Choice) {
        Write-Host ''
        Write-Host ('  [ERROR] ' + $model.Label + ' is not downloaded here.') -ForegroundColor Red
        Write-Host '          Set DAMASK_QWEN4_Q4 / DAMASK_QWEN4_IQ4, or drop the shard into C:\PolyStrata-data\models.' -ForegroundColor DarkGray
        exit 1
    }
    Write-Host ''
    Write-Host ('  Model shard 1 for "' + $model.Label + '" not found automatically.') -ForegroundColor Yellow
    $modelPath = (Read-Host '  Paste full path to Qwen4-35B-A3B-...-00001-of-00002.gguf').Trim('"')
    if (-not $modelPath -or -not (Test-Path $modelPath)) {
        Write-Host "  [ERROR] File not found: $modelPath" -ForegroundColor Red
        exit 1
    }
}

$extraArgs = @($context.Extra)
if ($visionMode -and $visionMode -ne 'auto') { $extraArgs += @('--vision', $visionMode) }

if ($DryRun) {
    Write-Host ''
    Write-Host ('  DRY RUN: mk12-run.bat "' + $modelPath + '" ' + $context.Ctx + ' ' + ($extraArgs -join ' ')) -ForegroundColor Yellow
    exit 0
}

Write-Host ''
Write-Host '  Stopping any running PolyStrata / Damask server on port 8080...' -ForegroundColor DarkGray
Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'serve[\\/]server\.py' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Get-Process strata-poly -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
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

Write-Host ('  Starting in console: ' + $model.Label) -ForegroundColor Green
Write-Host ('  Context            : ' + $context.Label) -ForegroundColor Green
Write-Host ('  Pictures           : ' + $(if ($visionMode) { $visionMode } else { 'off' })) -ForegroundColor Green
Write-Host '  API endpoint       : http://127.0.0.1:8080/v1  (Pi GUI / OpenAI / Anthropic)' -ForegroundColor Cyan
Write-Host ''

# Run directly in THIS console window so live tok/s, VRAM hit-rate & Pi requests stay visible
$runBat = Join-Path $Root 'mk12-run.bat'
& $runBat $modelPath $context.Ctx @extraArgs
exit $LASTEXITCODE
