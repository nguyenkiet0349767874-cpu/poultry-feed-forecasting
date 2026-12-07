@echo off
chcp 65001 >nul
setlocal

echo ====================================================================
echo   KHOI CHAY WEB DEMO STREAMLIT - DU BAO LUONG THUC AN TRAI GA
echo ====================================================================

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
    set "STREAMLIT_CMD=.venv\Scripts\streamlit.exe"
) else (
    echo [CANH BAO] Chua tim thay moi truong ao .venv.
    echo Hay chay setup_env.bat truoc de cai dat moi truong chuan.
    set "STREAMLIT_CMD=streamlit"
)

if not exist "models\best_feed_model.joblib" (
    echo [THONG BAO] Chua co mo hinh da huan luyen. Dang chay run_pipeline.py ...
    python run_pipeline.py
    if errorlevel 1 (
        echo [LOI] Khong the huan luyen mo hinh tu dong.
        pause
        exit /b 1
    )
)

echo Dang mo giao dien Streamlit tai http://localhost:8501 ...
"%STREAMLIT_CMD%" run app/streamlit_app.py
if errorlevel 1 (
    echo [LOI] Khong the khoi chay Streamlit. Kiem tra lai moi truong cai dat.
    pause
    exit /b 1
)
