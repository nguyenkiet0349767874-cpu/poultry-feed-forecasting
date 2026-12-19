@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $root = (Get-Location).Path; $desktop = [Environment]::GetFolderPath('Desktop'); $lnk = $ws.CreateShortcut((Join-Path $desktop 'Du Bao Thuc An Trai Ga.lnk')); $pyw = Join-Path $root '.venv\Scripts\pythonw.exe'; if (-not (Test-Path $pyw)) { Write-Host '[LOI] Chua co .venv. Hay chay setup_env.bat truoc.' -ForegroundColor Red; exit 1 }; $lnk.TargetPath = $pyw; $lnk.Arguments = ([char]34 + (Join-Path $root 'launch_desktop_app.py') + [char]34); $lnk.WorkingDirectory = $root; $lnk.IconLocation = ((Join-Path $root 'assets\app_icon.ico') + ',0'); $lnk.Description = 'Phan mem Du bao Luong Thuc An Trang Trai Ga'; $lnk.Save(); Write-Host ('Da tao shortcut ngoai Desktop: ' + (Join-Path $desktop 'Du Bao Thuc An Trai Ga.lnk')) -ForegroundColor Green"

if errorlevel 1 (
    pause
    exit /b 1
)
echo Nhan phim bat ky de dong...
pause >nul
