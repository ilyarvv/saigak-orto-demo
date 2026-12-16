@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run install.cmd or follow the README first.
    exit /b 1
)
.venv\Scripts\python.exe -m saigak_orto %*
exit /b %errorlevel%
