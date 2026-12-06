# tune-damask.ps1 - looks at this PC and picks Damask's settings for it.
#
#   powershell -ExecutionPolicy Bypass -File win\tune-damask.ps1          # detect, show, write data\damask-tuned.cmd
#   powershell -ExecutionPolicy Bypass -File win\tune-damask.ps1 -Show    # detect and show only, write nothing
#
# Writes:
#   data\damask-tuned.cmd   set MK12_CUDA_ARCHS / DAMASK_CTX / DAMASK_EXTRA: mk12-build.bat and mk12-run.bat read it
#   data\damask-hw.json     what was found, for a person or an agent to read
# Delete data\damask-tuned.cmd to go back to the built-in defaults (RTX 30/40/50 build, 32K context).
param([switch]$Show)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$warn = New-Object System.Collections.Generic.List[string]
$stop = New-Object System.Collections.Generic.List[string]

# ---- CPU -------------------------------------------------------------------
Add-Type -Namespace Damask -Name Cpu -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern bool IsProcessorFeaturePresent(uint feature);
'@
$procs = @(Get-CimInstance Win32_Processor)
$cpuName = ($procs[0].Name).Trim()
$cores = ($procs | Measure-Object NumberOfCores -Sum).Sum
$logical = ($procs | Measure-Object NumberOfLogicalProcessors -Sum).Sum
$avx2 = [Damask.Cpu]::IsProcessorFeaturePresent(40)      # PF_AVX2_INSTRUCTIONS_AVAILABLE (Windows 10+)
$avx512 = [Damask.Cpu]::IsProcessorFeaturePresent(41)    # PF_AVX512F_INSTRUCTIONS_AVAILABLE
if (-not $avx2) { $stop.Add("CPU '$cpuName' has no AVX2: Damask's CPU experts need AVX2/FMA/F16C/BMI2 (Intel Haswell 2013 / AMD Zen 2017 or newer).") }
if ($cores -lt 6) { $warn.Add("$cores CPU cores: the experts outside VRAM run on the CPU, so expect it to be slow.") }

# ---- RAM -------------------------------------------------------------------
$os = Get-CimInstance Win32_OperatingSystem
$ramGiB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 1)
$freeGiB = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
if ($ramGiB -lt 24) { $warn.Add("$ramGiB GiB of RAM: the experts that do not fit are read from disk at every use. 32 GB is the tested size.") }

# ---- GPU -------------------------------------------------------------------
$gpu = $null
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi -and (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe")) { $smi = Get-Command "$env:SystemRoot\System32\nvidia-smi.exe" }
if ($smi) {
    $line = & $smi.Source --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits 2>$null |
        Select-Object -First 1
    if ($line) {
        $f = $line.Split(',') | ForEach-Object { $_.Trim() }
        $gpu = [ordered]@{ name = $f[0]; compute_cap = $f[1]; vram_mib = [int]$f[2]; driver = $f[3] }
    }
}
$arch = $null
if (-not $gpu) {
    $stop.Add('No NVIDIA GPU found (nvidia-smi is missing or reports none). Damask needs an NVIDIA RTX 30/40/50 card.')
} else {
    $cc = [int]([double]$gpu.compute_cap * 10 + 0.5)
    if ($cc -ge 120) { $arch = '120' }
    elseif ($cc -eq 89) { $arch = '89-real' }
    elseif ($cc -ge 86 -and $cc -lt 89) { $arch = '86-real' }
    elseif ($cc -eq 80) { $arch = '80-real'; $warn.Add("$($gpu.name) (sm_80) is not tested.") }
    elseif ($cc -eq 75) { $arch = '75-real'; $warn.Add("$($gpu.name) (RTX 20, sm_75) is not tested: some kernels take slower fallbacks.") }
    else { $stop.Add("$($gpu.name) (compute $($gpu.compute_cap)) is older than Damask supports (RTX 20 / sm_75 at the least).") }
    if ([int]($gpu.driver.Split('.')[0]) -lt 580) { $warn.Add("NVIDIA driver $($gpu.driver): CUDA 13 needs 580 or newer. Update the driver.") }
}

# ---- context by VRAM: the KV cache takes VRAM that the experts would use -----
$vramGiB = if ($gpu) { [math]::Round($gpu.vram_mib / 1024, 1) } else { 0 }
$ctx = 32768
if ($gpu) {
    if ($vramGiB -lt 10) { $ctx = 16384; $warn.Add("$vramGiB GiB of VRAM: fewer experts fit on the card, and the context is set to 16K to leave them room.") }
    elseif ($vramGiB -ge 20) { $ctx = 65536 }
}

# ---- extra engine flags ----------------------------------------------------
$extra = @()
# The DFlash2 drafter takes ~0.5 GiB of VRAM. Under 12 GB that VRAM holds experts instead; start-qwen4.ps1 offers
# it as the 'df2' context when the file is there, so it is not forced here.
if ($gpu -and $vramGiB -lt 10) { $extra += '--no-draft' }

# ---- the disk the models are on --------------------------------------------
$modelsDir = if ($env:DAMASK_MODELS) { $env:DAMASK_MODELS } else { 'C:\PolyStrata-data\models' }
$diskKind = 'unknown'
try {
    $drive = (Split-Path -Qualifier $modelsDir).TrimEnd(':')
    $part = Get-Partition -DriveLetter $drive -ErrorAction Stop
    $pd = Get-PhysicalDisk | Where-Object { $_.DeviceId -eq [string]$part.DiskNumber } | Select-Object -First 1
    if ($pd) { $diskKind = "$($pd.MediaType) $($pd.BusType)" }
    if ($pd -and $pd.MediaType -eq 'HDD') { $warn.Add("The models are on a hard disk ($modelsDir): experts read from it at every miss. Move them to an SSD.") }
} catch { }

# ---- report ----------------------------------------------------------------
$hw = [ordered]@{
    cpu = [ordered]@{ name = $cpuName; cores = $cores; threads = $logical; avx2 = $avx2; avx512 = $avx512 }
    ram_gib = $ramGiB; ram_free_gib = $freeGiB
    gpu = $gpu; vram_gib = $vramGiB
    models_dir = $modelsDir; models_disk = $diskKind
    chosen = [ordered]@{ cuda_arch = $arch; max_context = $ctx; extra = $extra }
    warnings = @($warn); blockers = @($stop)
}

Write-Host ''
Write-Host '  Damask: this PC' -ForegroundColor Cyan
Write-Host ("   CPU   : {0}  ({1} cores / {2} threads, AVX2 {3}, AVX-512 {4})" -f $cpuName, $cores, $logical, $avx2, $avx512)
Write-Host ("   RAM   : {0} GiB ({1} GiB free)" -f $ramGiB, $freeGiB)
if ($gpu) { Write-Host ("   GPU   : {0}  ({1} GiB, compute {2}, driver {3})" -f $gpu.name, $vramGiB, $gpu.compute_cap, $gpu.driver) }
Write-Host ("   Disk  : {0}  ({1})" -f $modelsDir, $diskKind)
Write-Host ''
Write-Host '  Chosen' -ForegroundColor Cyan
Write-Host ("   build for     : sm_{0}   (MK12_CUDA_ARCHS)" -f $arch)
Write-Host ("   context       : {0}   (DAMASK_CTX; a launcher's own context choice wins)" -f $ctx)
Write-Host ("   engine flags  : {0}" -f $(if ($extra) { $extra -join ' ' } else { '(none: the engine sizes VRAM, RAM and threads itself)' }))
foreach ($w in $warn) { Write-Host "   ! $w" -ForegroundColor Yellow }
foreach ($s in $stop) { Write-Host "   X $s" -ForegroundColor Red }

if ($Show) { exit $(if ($stop.Count) { 2 } else { 0 }) }

$data = Join-Path $Root 'data'
if (-not (Test-Path $data)) { New-Item -ItemType Directory $data | Out-Null }
$hw | ConvertTo-Json -Depth 5 | Out-File (Join-Path $data 'damask-hw.json') -Encoding utf8
$cmd = @(
    '@rem written by win\tune-damask.ps1; edit it or delete it to go back to the defaults',
    $(if ($arch) { "set `"MK12_CUDA_ARCHS=$arch`"" } else { '@rem no supported GPU found: MK12_CUDA_ARCHS left to the default' }),
    "set `"DAMASK_CTX=$ctx`"",
    "set `"DAMASK_EXTRA=$($extra -join ' ')`""
)
# ASCII without a BOM: cmd.exe reads a BOM as part of the first command
[System.IO.File]::WriteAllLines((Join-Path $data 'damask-tuned.cmd'), $cmd, (New-Object System.Text.ASCIIEncoding))
Write-Host ''
Write-Host "  Written: data\damask-tuned.cmd, data\damask-hw.json" -ForegroundColor Green
if ($arch) { Write-Host '  Next   : mk12-build.bat (builds for this card only), then Damask-START.bat' -ForegroundColor Green }
exit $(if ($stop.Count) { 2 } else { 0 })
