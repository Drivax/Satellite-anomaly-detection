param([string]$Output = "outputs/new_run")
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$pythonExe = Join-Path $PSScriptRoot ".venv-real\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $pythonExe)) { throw "Create a Python 3.12 .venv-real and install requirements-real.txt first." }
& $pythonExe -m src.opssat.run --output $Output
if ($LASTEXITCODE -ne 0) { throw "Experiment failed. See the error above." }
