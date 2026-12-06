$ErrorActionPreference = "Stop"

$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "GPU Stress Center.lnk"

$PythonW = "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\pythonw.exe"
if (-not (Test-Path $PythonW)) {
    $cmd = Get-Command pythonw -ErrorAction SilentlyContinue
    if ($cmd) { $PythonW = $cmd.Source }
}

$Launcher = Join-Path $AppDir "app_launcher.pyw"
$IconPath = Join-Path $AppDir "assets\sweating_pc.ico"

$Shell = New-Object -ComObject WScript.Shell
$Shortcut = $Shell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $PythonW
$Shortcut.Arguments = "`"$Launcher`""
$Shortcut.WorkingDirectory = $AppDir
$Shortcut.IconLocation = "$IconPath,0"
$Shortcut.Description = "GPU Stress Center - Live RTX Telemetry & Stress Test Suite"
$Shortcut.WindowStyle = 1
$Shortcut.Save()

Write-Host "Desktop shortcut created at: $ShortcutPath"
Write-Host "  Target : $PythonW"
Write-Host "  Args   : `"$Launcher`""
Write-Host "  Icon   : $IconPath"
