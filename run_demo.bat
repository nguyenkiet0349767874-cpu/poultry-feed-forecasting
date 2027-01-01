@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ====================================================================
echo   KHOI CHAY WEB DEMO STREAMLIT - DU BAO LUONG THUC AN TRAI GA
echo ====================================================================

if not exist "app\streamlit_app.py" (
    echo [LOI] Khong tim thay tep app\streamlit_app.py trong thu muc du an.
    pause
    exit /b 1
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [CANH BAO] Chua tim thay moi truong ao .venv.
    echo Hay chay setup_env.bat truoc de cai dat moi truong chuan.
    pause
    exit /b 1
)

if not exist "models\best_feed_model.joblib" (
    echo [THONG BAO] Chua co mo hinh da huan luyen. Dang chay run_pipeline.py ...
    "%VENV_PY%" run_pipeline.py
    if errorlevel 1 (
        echo [LOI] Khong the huan luyen mo hinh tu dong.
        pause
        exit /b 1
    )
)

echo Dang mo giao dien Streamlit tai http://localhost:8501 ...
"%VENV_PY%" -m streamlit run app/streamlit_app.py
if errorlevel 1 (
    echo [LOI] Khong the khoi chay Streamlit. Kiem tra lai moi truong cai dat.
    pause
    exit /b 1
)
