@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto dependencies
set "check=import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32 else 1)"
py -3.12 -c "%check%" >nul 2>&1
if not errorlevel 1 (
    py -3.12 -m venv .venv
    if errorlevel 1 exit /b 1
    goto dependencies
)
python -c "%check%" >nul 2>&1
if errorlevel 1 (
    echo Python 3.12 x64 is required. Install the Windows installer ^(64-bit^) from:
    echo https://www.python.org/downloads/release/python-31210/
    echo Select Add python.exe to PATH, then reopen demo.cmd.
    exit /b 1
)
python -m venv .venv
if errorlevel 1 exit /b 1
:dependencies
".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -c "from saigak_orto.atlas_model import installed_path, read_model; print(read_model(installed_path())['atlas_id'])"
if errorlevel 1 exit /b 1
echo Ready. Run: run.cmd --scan examples\scans\103.stl
