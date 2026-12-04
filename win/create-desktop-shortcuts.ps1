# Creates Desktop shortcuts matching the PolyStrata START / STOP / Pi GUI workflow.
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$Desktop = [Environment]::GetFolderPath('Desktop')
$Wsh = New-Object -ComObject WScript.Shell

$shortcuts = @(
    @{ Name = 'PStrata MK START.lnk';       Target = (Join-Path $Root 'win\start-pstrata-mk.cmd');   Desc = 'Start Qwen4-35B-A3B in console (PStrata MK)' },
    @{ Name = 'PStrata MK STOP.lnk';        Target = (Join-Path $Root 'win\stop-pstrata-mk.cmd');    Desc = 'Stop PStrata MK server and release RTX 5070 VRAM' },
    @{ Name = 'Pi GUI (PStrata MK).lnk';    Target = (Join-Path $Root 'win\pi-gui-pstrata-mk.cmd');  Desc = 'Open Pi GUI for PStrata MK (127.0.0.1:8080/v1)' }
)

foreach ($s in $shortcuts) {
    $lnkPath = Join-Path $Desktop $s.Name
    $sc = $Wsh.CreateShortcut($lnkPath)
    $sc.TargetPath = $s.Target
    $sc.WorkingDirectory = $Root
    $sc.Description = $s.Desc
    $sc.Save()
    Write-Host "Created: $lnkPath" -ForegroundColor Green
}
