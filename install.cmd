@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 exit /b 1
)
".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -c "from saigak_orto.atlas_model import installed_path, read_model; print(read_model(installed_path())['atlas_id'])"
if errorlevel 1 exit /b 1
echo Ready. Run: run.cmd --scan examples\scans\103.stl
