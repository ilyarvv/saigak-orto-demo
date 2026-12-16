@echo off
setlocal
cd /d "%~dp0"
if not exist "examples\scans\103.stl" (
    echo Extract the entire ZIP archive before running demo.cmd.
    goto failed
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import saigak_orto.app; from saigak_orto.atlas_model import installed_path, read_model; read_model(installed_path())" >nul 2>&1
    if not errorlevel 1 goto start_demo
)
echo Installing dependencies. Keep this window open.
call install.cmd
if errorlevel 1 goto failed
:start_demo
call run.cmd --scan examples\scans\103.stl
if not errorlevel 1 exit /b 0
:failed
echo Demo could not start. See the message above.
pause
exit /b 1
