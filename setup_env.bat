@echo off
chcp 65001 >nul
setlocal

echo ====================================================================
echo   CAI DAT MOI TRUONG AO (.venv) - HE THONG DU BAO THUC AN TRAI GA
echo ====================================================================

where python >nul 2>nul
if errorlevel 1 (
    echo [LOI] Khong tim thay Python trong PATH. Vui long cai Python 3.10+ truoc.
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [1/3] Dang tao moi truong ao .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [LOI] Khong the tao moi truong ao .venv.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Moi truong ao .venv da ton tai, bo qua buoc tao moi.
)

echo [2/3] Dang nang cap pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo [LOI] Khong the nang cap pip.
    pause
    exit /b 1
)

echo [3/3] Dang cai dat cac thu vien trong requirements.txt ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [LOI] Cai dat thu vien that bai. Vui long kiem tra ket noi mang.
    pause
    exit /b 1
)

echo.
echo ====================================================================
echo   CAI DAT THANH CONG!
echo   - De chay ung dung Web Demo: nhap dup run_demo.bat
echo   - De chay kiem thu: .venv\Scripts\python.exe -m pytest -v
echo ====================================================================
pause
