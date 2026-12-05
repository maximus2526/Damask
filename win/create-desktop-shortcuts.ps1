# Creates (or repairs) the Desktop shortcuts for Damask: START, STOP and Pi GUI.
# Re-run it after moving the repository: the shortcuts are absolute paths.
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$Desktop = [Environment]::GetFolderPath('Desktop')
$Wsh = New-Object -ComObject WScript.Shell

$engineIcon = Join-Path $Root 'bin\strata-poly.exe'
$piIcon = Join-Path $env:LOCALAPPDATA 'Programs\@pi-guidesktop\pi-gui.exe'

$shortcuts = @(
    @{ Name = 'Damask START.lnk';    Target = (Join-Path $Root 'win\start-damask.cmd');  Desc = 'Start Qwen4-35B-A3B: model -> context -> pictures (Damask)'; Icon = $engineIcon },
    @{ Name = 'Damask STOP.lnk';     Target = (Join-Path $Root 'win\stop-damask.cmd');   Desc = 'Stop Damask server and release RTX 5070 VRAM';                Icon = $engineIcon },
    @{ Name = 'Pi GUI (Damask).lnk'; Target = (Join-Path $Root 'win\pi-gui-damask.cmd'); Desc = 'Open Pi GUI for Damask (127.0.0.1:8080/v1)';                     Icon = $piIcon }
)

foreach ($s in $shortcuts) {
    if (-not (Test-Path $s.Target)) {
        Write-Host "Skip (missing target): $($s.Target)" -ForegroundColor Yellow
        continue
    }
    $lnkPath = Join-Path $Desktop $s.Name
    $sc = $Wsh.CreateShortcut($lnkPath)
    $sc.TargetPath = $s.Target
    $sc.WorkingDirectory = $Root
    $sc.Description = $s.Desc
    if ($s.Icon -and (Test-Path $s.Icon)) { $sc.IconLocation = "$($s.Icon),0" }
    $sc.Save()
    Write-Host "Created: $lnkPath -> $($s.Target)" -ForegroundColor Green
}
