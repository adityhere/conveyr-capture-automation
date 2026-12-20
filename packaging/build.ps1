# Build the Windows installer locally.
# Run from the repository root in PowerShell:   .\packaging\build.ps1
# Needs Python 3.10+ and Inno Setup 6 (https://jrsoftware.org/isinfo.php).
$ErrorActionPreference = "Stop"

python -m venv .build-venv
.\.build-venv\Scripts\python -m pip install --upgrade pip
.\.build-venv\Scripts\python -m pip install . pyinstaller pytest

.\.build-venv\Scripts\python -m pytest -q
.\.build-venv\Scripts\pyinstaller packaging\conveyor_capture.spec --noconfirm --distpath dist --workpath build

# Smoke test of the packaged program.
.\dist\ConveyorCapture\conveyor-capture.exe selftest
if ($LASTEXITCODE -ne 0) { throw "Packaged selftest failed" }

$version = (.\.build-venv\Scripts\python -c "import conveyor_capture; print(conveyor_capture.__version__)").Trim()
$iscc = (Get-Command iscc -ErrorAction SilentlyContinue).Source
if (-not $iscc) { $iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe" }
& $iscc "/DAppVersion=$version" packaging\installer.iss
Write-Host "Installer: dist\ConveyorCapture-Setup-$version.exe"
