"""Windows Desktop Application Launcher for the Chicken Farm Feed Forecasting System.

Starts the Streamlit ML engine silently in the background (no black console window),
shows a brief loading splash screen until healthy, opens a standalone native-like
app window via Microsoft Edge / Google Chrome (--app mode without browser bars),
and terminates the background ML server automatically when the user closes the window.

Usage:
    .\\.venv\\Scripts\\pythonw.exe launch_desktop_app.py
    .\\.venv\\Scripts\\python.exe launch_desktop_app.py --check
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Optional
import urllib.request


PROJECT_ROOT = Path(__file__).resolve().parent
APP_SCRIPT = PROJECT_ROOT / "app" / "streamlit_app.py"
ICON_ICO = PROJECT_ROOT / "assets" / "app_icon.ico"
BEST_MODEL_PATH = PROJECT_ROOT / "models" / "best_feed_model.joblib"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


def find_free_port(preferred: int = 8510, span: int = 30) -> int:
    """Find an available localhost port starting at preferred."""
    for port in range(preferred, preferred + span):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def find_app_browser() -> Optional[Path]:
    """Locate Microsoft Edge or Google Chrome on Windows for standalone --app window mode."""
    pf_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    local_app = os.environ.get("LOCALAPPDATA", "")

    candidates = [
        Path(pf_x86) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(pf) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(pf) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(pf_x86) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    for path in candidates:
        if path.is_file():
            return path
    for cmd in ("msedge", "chrome"):
        found = shutil.which(cmd)
        if found:
            return Path(found)
    return None


def resolve_python_exe() -> Path:
    """Return project .venv python.exe (preferred) or current interpreter."""
    venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.is_file():
        return venv_py
    return Path(sys.executable)


def wait_for_health(port: int, timeout_sec: float = 35.0) -> bool:
    """Poll Streamlit's local health endpoint until ready."""
    url = f"http://127.0.0.1:{port}/_stcore/health"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.read().decode("utf-8", errors="ignore").strip() == "ok":
                    return True
        except Exception:
            time.sleep(0.35)
    return False


def show_error_dialog(title: str, message: str) -> None:
    """Display a native Windows error popup without requiring a console."""
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(title, message)
        root.destroy()
    except Exception:
        print(f"[ERROR] {title}: {message}", file=sys.stderr)


def run_splash_while_waiting(port: int, server_proc: subprocess.Popen, ready_flag: dict) -> None:
    """Render a compact frameless loading splash screen until the local server is ready."""
    try:
        import tkinter as tk
    except Exception:
        ready_flag["ready"] = wait_for_health(port)
        return

    root = tk.Tk()
    root.title("Phần mềm Dự báo Thức ăn Trại Gà")
    root.overrideredirect(True)
    root.configure(bg="#1B365D")

    w, h = 460, 175
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    root.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")
    root.attributes("-topmost", True)

    frame = tk.Frame(root, bg="#1B365D", highlightbackground="#2A9D8F", highlightthickness=2)
    frame.pack(fill="both", expand=True)

    tk.Label(
        frame,
        text="🐔 HỆ THỐNG DỰ BÁO THỨC ĂN TRẠI GÀ",
        font=("Segoe UI", 13, "bold"),
        fg="#FFFFFF",
        bg="#1B365D",
    ).pack(pady=(28, 8))
    tk.Label(
        frame,
        text="Đang khởi động mô hình AI & giao diện Desktop...",
        font=("Segoe UI", 10),
        fg="#CBD5E1",
        bg="#1B365D",
    ).pack(pady=(0, 12))
    status_lbl = tk.Label(
        frame,
        text="Vui lòng chờ trong giây lát",
        font=("Segoe UI", 9, "italic"),
        fg="#5EEAD4",
        bg="#1B365D",
    )
    status_lbl.pack()

    def worker() -> None:
        ready_flag["ready"] = wait_for_health(port, timeout_sec=35.0)

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    def poll() -> None:
        if server_proc.poll() is not None:
            ready_flag["ready"] = False
            root.destroy()
            return
        if not t.is_alive():
            root.destroy()
            return
        root.after(150, poll)

    root.after(150, poll)
    root.mainloop()


def launch_desktop_app(check_only: bool = False) -> int:
    """Validate prerequisites, start Streamlit silently, and open standalone Desktop App window."""
    if not APP_SCRIPT.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp ứng dụng: {APP_SCRIPT}")

    py_exe = resolve_python_exe()
    browser = find_app_browser()
    port = find_free_port(preferred=8510)

    if check_only:
        print(
            f"[CHECK OK] python={py_exe} | browser={browser} | "
            f"icon_exists={ICON_ICO.is_file()} | model_exists={BEST_MODEL_PATH.is_file()} | port={port}"
        )
        return 0

    no_window_flag = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(log_dir / "desktop_app_server.log", "w", encoding="utf-8")

    # Auto-train if model artifacts haven't been built yet
    if not BEST_MODEL_PATH.is_file() or not MODEL_METADATA_PATH.is_file():
        try:
            subprocess.run(
                [str(py_exe), str(PROJECT_ROOT / "run_pipeline.py"), "--skip-tuning"],
                cwd=str(PROJECT_ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=no_window_flag,
                check=True,
            )
        except Exception as exc:
            log_file.write(f"\n[AUTO-TRAIN ERROR] {exc}\n")
            log_file.flush()
            log_file.close()
            show_error_dialog(
                "Không thể tự động huấn luyện mô hình",
                f"Quá trình khởi tạo mô hình ban đầu gặp lỗi: {exc}\n"
                f"Kiểm tra nhật ký tại: {log_dir / 'desktop_app_server.log'}",
            )
            return 1

    server_cmd = [
        str(py_exe),
        "-m",
        "streamlit",
        "run",
        str(APP_SCRIPT),
        "--server.headless=true",
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--browser.gatherUsageStats=false",
    ]
    server_proc = subprocess.Popen(
        server_cmd,
        cwd=str(PROJECT_ROOT),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        creationflags=no_window_flag,
    )

    try:
        ready_state = {"ready": False}
        run_splash_while_waiting(port, server_proc, ready_state)
        if not ready_state["ready"]:
            show_error_dialog(
                "Không thể khởi động ứng dụng",
                f"Máy chủ cục bộ không phản hồi trên cổng {port}.\n"
                f"Kiểm tra nhật ký tại: {log_dir / 'desktop_app_server.log'}",
            )
            return 1

        app_url = f"http://127.0.0.1:{port}"
        if browser is not None:
            local_app_data = Path(os.environ.get("LOCALAPPDATA", str(PROJECT_ROOT / "logs")))
            profile_dir = local_app_data / "PoultryFeedDesktopApp" / "BrowserProfile"
            profile_dir.mkdir(parents=True, exist_ok=True)

            browser_cmd = [
                str(browser),
                f"--app={app_url}",
                f"--user-data-dir={profile_dir}",
                "--window-size=1420,900",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-features=msEdgeSidebarV2",
            ]
            app_proc = subprocess.Popen(browser_cmd, cwd=str(PROJECT_ROOT))
            app_proc.wait()
        else:
            import webbrowser

            webbrowser.open(app_url)
            server_proc.wait()
    finally:
        if server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()
        log_file.close()

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the Chicken Feed Forecasting Windows Desktop App.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate Python, browser app-mode binary, icon, and port without launching GUI.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(launch_desktop_app(check_only=args.check))
