# IBlabSeq Launcher for Windows. Paste into PowerShell (Start menu > PowerShell):
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/IvanBedzhov/labseq-app/main/packaging/launcher/install.ps1 | iex"
# It installs uv (Astral's Python installer, into your user folder) if needed, the launcher, and an
# "IBlabSeq Launcher" shortcut on the desktop and in the Start menu. No administrator rights needed.
$ErrorActionPreference = 'Stop'
$Repo = 'IvanBedzhov/labseq-app'
$Ref = if ($env:LABSEQ_REF) { $env:LABSEQ_REF } else { 'main' }
$Raw = "https://raw.githubusercontent.com/$Repo/$Ref/packaging"
$Dir = Join-Path $HOME '.labseq\launcher'
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
Write-Host 'IBlabSeq Launcher: installing...'
$env:Path = "$HOME\.local\bin;$env:Path"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Write-Host '  getting uv (Python installer from astral.sh)'
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex" | Out-Null
}
foreach ($f in 'launcher/iblabseq_launcher.py', 'launcher/sizes.json', 'launcher/logo_icon.svg', 'launcher/start.ps1',
               'icons/iblabseq.ico') {
  Invoke-WebRequest -UseBasicParsing -Uri "$Raw/$f" -OutFile (Join-Path $Dir (Split-Path $f -Leaf))
}
Set-Content -Path (Join-Path $Dir 'ref') -Value $Ref
Write-Host '  getting Python 3.13 (once, about 20 MB)'
try { uv python install 3.13 *> $null } catch { }
$ws = New-Object -ComObject WScript.Shell
$places = @([Environment]::GetFolderPath('Desktop'), (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'))
foreach ($p in $places) {
  if (-not (Test-Path $p)) { continue }
  $s = $ws.CreateShortcut((Join-Path $p 'IBlabSeq Launcher.lnk'))
  $s.TargetPath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
  $s.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$Dir\start.ps1`""
  $s.IconLocation = "$Dir\iblabseq.ico"
  $s.WorkingDirectory = $Dir
  $s.Description = 'Start IBlabSeq'
  $s.Save()
}
Write-Host 'Installed: IBlabSeq Launcher on the desktop and in the Start menu'
if (-not $env:LABSEQ_INSTALL_ONLY) {
  Start-Process powershell.exe -WindowStyle Hidden -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "$Dir\start.ps1"
}
