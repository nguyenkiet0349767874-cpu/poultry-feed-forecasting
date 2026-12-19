@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo [CANH BAO] Chua tim thay moi truong ao .venv.
    echo Hay chay setup_env.bat truoc khi mo ung dung Desktop.
    pause
    exit /b 1
)

start "" ".venv\Scripts\pythonw.exe" "%~dp0launch_desktop_app.py"
exit /b 0
