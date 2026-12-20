# Starts the IBlabSeq Launcher (what the shortcut runs). Refreshes the launcher first when online.
$Dir = Join-Path $HOME '.labseq\launcher'
$Ref = (Get-Content (Join-Path $Dir 'ref') -ErrorAction SilentlyContinue | Select-Object -First 1)
if (-not $Ref) { $Ref = 'main' }
$env:Path = "$HOME\.local\bin;$HOME\.cargo\bin;$env:Path"
$Url = "https://raw.githubusercontent.com/IvanBedzhov/labseq-app/$Ref/packaging/launcher"
try {
  Invoke-WebRequest -UseBasicParsing -TimeoutSec 6 -Uri "$Url/iblabseq_launcher.py" -OutFile "$Dir\iblabseq_launcher.py.new"
  Move-Item -Force "$Dir\iblabseq_launcher.py.new" "$Dir\iblabseq_launcher.py"
  Invoke-WebRequest -UseBasicParsing -TimeoutSec 4 -Uri "$Url/sizes.json" -OutFile "$Dir\sizes.json"
} catch { Remove-Item -ErrorAction SilentlyContinue "$Dir\iblabseq_launcher.py.new" }
$env:LABSEQ_REF = $Ref
uv run --python 3.13 --no-project "$Dir\iblabseq_launcher.py" *> "$Dir\launcher.log"
