"""Automated narrated screen-recording pipeline for the G4.3 Demo Video (3-5 minutes).

Generates high-resolution 1920x1080 MP4 footage of the live Streamlit 5-tab application
with synchronized Vietnamese AI voiceover (gTTS + FFmpeg), pointer highlights,
smooth scrolling, real CSV upload, SHAP/Test exploration, and real pytest output.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Callable, List
import urllib.request

from gtts import gTTS
import imageio_ffmpeg
from playwright.sync_api import Page, sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_SCRIPT = PROJECT_ROOT / "app" / "streamlit_app.py"
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample_demo_upload.csv"
OUTPUT_VIDEO_PATH = PROJECT_ROOT / "docs" / "Demo_HeThong_DuBaoThucAnGa.mp4"


@dataclass(frozen=True)
class DemoScene:
    """Definition of one narrated demo segment."""

    scene_id: str
    title: str
    narration: str


SCENES: List[DemoScene] = [
    DemoScene(
        scene_id="01_intro_overview",
        title="Phân đoạn 1: Giới thiệu đề tài & Tổng quan hệ thống 5 Tab",
        narration=(
            "Xin chào quý thầy cô. Em là Nguyễn Tuấn Kiệt, mã số sinh viên 2 3 4 7 9 5. "
            "Hôm nay em xin trình bày Demo Đồ án Cơ sở 2: Hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà. "
            "Hệ thống dùng mô hình Random Forest tối ưu Ốp tu na với 5 Fold Group K Fold, "
            "đạt sai số phần trăm M A P E trên tập Test độc lập chỉ 3 phẩy 30 phần trăm, R bình phương 0 phẩy 9 9 4 2, "
            "và được đóng gói giao diện Desktop 5 tab chạy một click trên Windows."
        ),
    ),
    DemoScene(
        scene_id="02_tab1_single_heatwave",
        title="Phân đoạn 2: Tab 1 — Dự báo đơn lẻ & Kịch bản nắng nóng 37°C",
        narration=(
            "Đầu tiên là Tab 1, Dự báo đơn lẻ theo ngày và chuồng nuôi. "
            "Người quản lý có thể điều chỉnh thông số sinh học, cảm biến chuồng nuôi hoặc chọn nhanh ba kịch bản mẫu. "
            "Khi chọn kịch bản Gà con 7 ngày giống Ross 308, hệ thống dự báo ngay lượng cám cần cấp, "
            "định mức gam trên mỗi con và đánh dấu vị trí hiện tại bằng ngôi sao đỏ trên đường cong chuẩn 45 ngày. "
            "Chuyển sang kịch bản Gà trưởng thành 35 ngày ở điều kiện mát mẻ 23 phẩy 5 độ C, "
            "chỉ số nhiệt ẩm T H I nằm ở mức Bình thường màu xanh lá và lượng cám bám sát định mức chuẩn. "
            "Đặc biệt, khi chọn kịch bản Trời nắng nóng 37 độ C và độ ẩm 78 phần trăm, "
            "mô hình phản ứng đúng quy luật sinh học: lượng cám dự báo giảm sâu xuống còn khoảng 1.614 ki lô gam một ngày; "
            "đồng thời hộp cảnh báo chuyển màu đỏ mức Nguy hiểm với chỉ số T H I trên 93, "
            "kèm khuyến nghị vận hành khẩn cấp, lịch cho ăn theo khung giờ mát và chi tiết 19 đặc trưng nhất quán với lúc huấn luyện."
        ),
    ),
    DemoScene(
        scene_id="03_tab2_tab4_farm_ops",
        title="Phân đoạn 3: Điểm nhanh Tab 2 (Đa chuồng) & Tab 4 (Kho cám, Kinh tế, What-If)",
        narration=(
            "Bên cạnh dự báo đơn lẻ, phần mềm còn tích hợp Tab 2 Tổng quan Đa chuồng "
            "giúp điều phối lượng cám, quy đổi số bao 25 ki lô gam và theo dõi cảnh báo nhiệt ẩm cho cả 5 chuồng nuôi cùng lúc. "
            "Và Tab 4 cung cấp bộ 6 công cụ vận hành trang trại gồm: quản lý kho bao cám, dự báo 7 ngày và tồn kho xi lô, "
            "giám sát bất thường và hệ số F C R, phân tích kinh tế lợi nhuận, mô phỏng kịch bản nhiệt ẩm 2 chiều và Đấu trường A I."
        ),
    ),
    DemoScene(
        scene_id="04_tab3_batch_csv",
        title="Phân đoạn 4: Tab 3 — Dự báo hàng loạt từ tệp CSV 45 ngày",
        narration=(
            "Tiếp theo là Tab 3, Dự báo hàng loạt từ tệp C S V để lập kế hoạch cấp cám cho cả chu kỳ nuôi. "
            "Em sẽ tải lên tệp dữ liệu mẫu 45 ngày của lứa gà Ross 308 quy mô 11.200 con. "
            "Hệ thống tự động kiểm tra cấu trúc cột, trích xuất đủ 19 đặc trưng và hiển thị 4 thẻ tổng hợp: "
            "tổng lượng cám cả lứa đạt 55.467 phẩy 4 ki lô gam, tương đương 55 phẩy 47 tấn, "
            "trung bình 1.232 phẩy 6 ki lô gam mỗi ngày và phát hiện 25 ngày có cảnh báo nhiệt ẩm. "
            "Trên biểu đồ 2 tầng, đợt nắng nóng từ ngày tuổi 29 đến 34 khiến chỉ số T H I vượt ngưỡng đỏ 84, "
            "kéo đường dự báo lượng ăn giảm xuống rõ rệt so với đường chuẩn. "
            "Phía dưới là bảng lịch trình chi tiết từng ngày kèm nút xuất báo cáo C S V."
        ),
    ),
    DemoScene(
        scene_id="05_tab5_test_kpi_shap",
        title="Phân đoạn 5: Tab 5 — KPI Tập Test độc lập, SHAP & Phân tích lỗi",
        narration=(
            "Chuyển sang Tab 5, Hiệu năng mô hình, Giải thích S H A P và Phân tích dữ liệu. "
            "Toàn bộ chỉ số ở đây được đọc trực tiếp từ kết quả đánh giá chính thức trên tập Test độc lập gồm 5 lứa cuối hoàn toàn chưa từng tham gia huấn luyện. "
            "Mô hình Random Forest đạt Test R M S E 49 phẩy 44 ki lô gam, Test M A E 36 phẩy 02 ki lô gam, "
            "M A P E chỉ 3 phẩy 30 phần trăm, R bình phương 0 phẩy 9 9 4 2 và không hề phát sinh dự báo âm như mô hình tuyến tính Ridge. "
            "Phía dưới là bảng xếp hạng S H A P Feature Importance và Top 10 sai số lớn nhất. "
            "Biểu đồ S H A P Summary cho thấy 4 đặc trưng hàng đầu gồm lượng ăn hôm qua, trung bình 3 ngày, tổng sinh khối đàn và tăng trọng ngày đóng góp gần 92 phần trăm quyết định. "
            "Đồng thời biểu đồ S H A P Dependence chứng minh khi chỉ số T H I vượt ngưỡng 78, tác động chuyển âm làm giảm lượng ăn dự báo."
        ),
    ),
    DemoScene(
        scene_id="06_pytest_closing",
        title="Phân đoạn 6: Kiểm thử tự động 46/46 Test Cases & Kết thúc",
        narration=(
            "Cuối cùng, toàn bộ quy trình từ làm sạch dữ liệu, chống rò rỉ tương lai, 10 kịch bản biên nắng nóng mùa đông, "
            "giao diện Streamlit 5 tab cho đến trình khởi chạy Desktop App đều được kiểm chứng qua 46 bài kiểm thử tự động pai tét với tỷ lệ đạt 100 phần trăm. "
            "Em xin chân thành cảm ơn quý thầy cô đã lắng nghe phần trình bày Demo của em."
        ),
    ),
]


def find_free_port(preferred: int = 8520) -> int:
    """Find an available localhost TCP port without conflicting with running demos."""
    for port in range(preferred, preferred + 40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_health(port: int, timeout_sec: float = 40.0) -> bool:
    """Poll Streamlit's health endpoint until ready."""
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


def get_media_duration(ffmpeg_exe: str, media_path: Path) -> float:
    """Return exact duration in seconds by parsing ffmpeg -i stderr output."""
    proc = subprocess.run(
        [ffmpeg_exe, "-i", str(media_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        raise RuntimeError(f"Could not read duration for {media_path}: {proc.stderr}")
    hrs, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return hrs * 3600.0 + mins * 60.0 + secs


def synthesize_scene_audio(ffmpeg_exe: str, scene: DemoScene, out_dir: Path) -> tuple[Path, float]:
    """Generate crisp Vietnamese narration WAV (tempo 1.12x) and return path + exact duration."""
    raw_mp3 = out_dir / f"{scene.scene_id}_raw.mp3"
    clean_wav = out_dir / f"{scene.scene_id}.wav"

    tts = gTTS(text=scene.narration, lang="vi", slow=False)
    tts.save(str(raw_mp3))

    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(raw_mp3),
            "-filter:a",
            "atempo=1.18,apad=pad_dur=0.5",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(clean_wav),
        ],
        check=True,
        capture_output=True,
    )
    dur = get_media_duration(ffmpeg_exe, clean_wav)
    return clean_wav, dur


def inject_cursor_and_badge(page: Page, caption_text: str) -> None:
    """Inject a smooth visual cursor dot and subtle bottom-right chapter badge."""
    page.evaluate(
        """(caption) => {
            if (!document.getElementById('demo-pointer-dot')) {
                const dot = document.createElement('div');
                dot.id = 'demo-pointer-dot';
                dot.style.cssText = [
                    'position: fixed',
                    'width: 22px',
                    'height: 22px',
                    'border-radius: 50%',
                    'background: rgba(231, 111, 81, 0.35)',
                    'border: 3px solid #E76F51',
                    'box-shadow: 0 0 12px rgba(231, 111, 81, 0.65)',
                    'pointer-events: none',
                    'z-index: 999999',
                    'transform: translate(-50%, -50%)',
                    'transition: left 0.14s ease-out, top 0.14s ease-out',
                    'left: 50%',
                    'top: 50%'
                ].join(';');
                document.body.appendChild(dot);
            }
            let badge = document.getElementById('demo-chapter-badge');
            if (!badge) {
                badge = document.createElement('div');
                badge.id = 'demo-chapter-badge';
                badge.style.cssText = [
                    'position: fixed',
                    'left: 18px',
                    'bottom: 14px',
                    'padding: 7px 14px',
                    'border-radius: 999px',
                    'background: rgba(27, 54, 93, 0.92)',
                    'color: #FFFFFF',
                    'font-family: "Segoe UI", sans-serif',
                    'font-size: 13px',
                    'font-weight: 600',
                    'border: 1.5px solid #2A9D8F',
                    'box-shadow: 0 4px 16px rgba(15, 23, 42, 0.28)',
                    'pointer-events: none',
                    'z-index: 999998'
                ].join(';');
                document.body.appendChild(badge);
            }
            badge.textContent = caption;
        }""",
        caption_text,
    )


def move_cursor_to_locator(page: Page, locator, wait_ms: int = 450) -> None:
    """Smoothly glide Playwright cursor and visual highlight onto a visible element."""
    locator.scroll_into_view_if_needed()
    box = locator.bounding_box()
    if box:
        cx = box["x"] + box["width"] * 0.5
        cy = box["y"] + box["height"] * 0.5
        page.mouse.move(cx, cy, steps=18)
        page.evaluate(
            """([x, y]) => {
                const dot = document.getElementById('demo-pointer-dot');
                if (dot) { dot.style.left = x + 'px'; dot.style.top = y + 'px'; }
            }""",
            [cx, cy],
        )
    page.wait_for_timeout(wait_ms)


def wait_streamlit_idle(page: Page, min_wait_ms: int = 700, timeout_ms: int = 25000) -> None:
    """Wait until Streamlit finishes any background rerun spinner."""
    page.wait_for_timeout(min_wait_ms)
    try:
        page.wait_for_function(
            """() => {
                const s = document.querySelector('[data-testid="stStatusWidget"]');
                return !s || window.getComputedStyle(s).display === 'none';
            }""",
            timeout=timeout_ms,
        )
    except Exception:
        pass
    page.wait_for_timeout(500)


def smooth_scroll_container(page: Page, delta_y: int, steps: int = 24, step_delay_ms: int = 35) -> None:
    """Scroll the active Streamlit scroll container smoothly."""
    per_step = delta_y / max(steps, 1)
    for _ in range(steps):
        page.evaluate(
            """(dy) => {
                const main = document.querySelector('[data-testid="stAppViewContainer"] section.main')
                    || document.querySelector('section.main')
                    || document.scrollingElement;
                if (main) { main.scrollBy(0, dy); }
                window.scrollBy(0, dy);
            }""",
            per_step,
        )
        page.wait_for_timeout(step_delay_ms)


def pad_to_target(page: Page, start_t: float, target_dur: float) -> None:
    """Wait peacefully so scene video matches or slightly exceeds narration duration."""
    remaining = (target_dur + 0.4) - (time.monotonic() - start_t)
    if remaining > 0.2:
        page.wait_for_timeout(int(remaining * 1000))


def build_intro_title_html() -> str:
    """Create a polished Full-HD opening title overlay that transitions onto the live app."""
    return """<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8">
<style>
  body { margin:0; height:100vh; display:flex; align-items:center; justify-content:center;
         background: linear-gradient(135deg, #0F172A 0%, #1B365D 55%, #1E5F63 100%);
         font-family: 'Segoe UI', sans-serif; color:#FFFFFF; overflow:hidden; }
  .card { width: 1180px; padding: 64px 72px; border-radius: 24px;
          background: rgba(255,255,255,0.07); border: 2px solid rgba(94,234,212,0.45);
          box-shadow: 0 24px 60px rgba(0,0,0,0.45); }
  .tag { display:inline-block; padding:8px 18px; border-radius:999px; background:#2A9D8F;
         font-size:18px; font-weight:700; letter-spacing:0.6px; margin-bottom:26px; }
  h1 { font-size:48px; line-height:1.25; margin:0 0 24px 0; color:#F8FAFC; }
  .meta { font-size:24px; color:#CBD5E1; line-height:1.7; margin-bottom:36px; }
  .kpis { display:grid; grid-template-columns: repeat(4, 1fr); gap:18px; }
  .kpi { background:rgba(15,23,42,0.55); border:1.5px solid rgba(203,213,225,0.25);
         border-radius:14px; padding:18px 20px; }
  .kpi .lbl { font-size:15px; color:#94A3B8; margin-bottom:6px; }
  .kpi .val { font-size:30px; font-weight:800; color:#5EEAD4; }
</style></head>
<body><div class="card">
  <div class="tag">VIDEO DEMO — ĐỒ ÁN CƠ SỞ 2</div>
  <h1>Xây Dựng Hệ Thống Dự Báo Lượng Thức Ăn<br>Tiêu Thụ Trong Trang Trại Gà</h1>
  <div class="meta">
    <b>Sinh viên thực hiện:</b> Nguyễn Tuấn Kiệt &nbsp;|&nbsp; <b>MSSV:</b> 234795<br>
    <b>Mô hình chính:</b> Random Forest (Optuna Tuned, 5-Fold GroupKFold) &nbsp;|&nbsp; <b>Kiểm thử:</b> 46/46 Pytest Passed
  </div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Test RMSE (225 mẫu)</div><div class="val">49,44 kg</div></div>
    <div class="kpi"><div class="lbl">Test MAE</div><div class="val">36,02 kg</div></div>
    <div class="kpi"><div class="lbl">Test MAPE</div><div class="val">3,30%</div></div>
    <div class="kpi"><div class="lbl">Test R²</div><div class="val">0,9942</div></div>
  </div>
</div></body></html>"""


def build_pytest_terminal_html(pytest_output: str) -> str:
    """Create a realistic dark PowerShell terminal screen showing live pytest 46/46 output and closing."""
    safe_lines = []
    for line in pytest_output.splitlines():
        esc = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if "PASSED" in esc:
            esc = esc.replace("PASSED", '<span style="color:#4ADE80;font-weight:700;">PASSED</span>')
        elif "passed in" in esc:
            esc = f'<span style="color:#4ADE80;font-weight:700;">{esc}</span>'
        safe_lines.append(esc)
    joined = "\n".join(safe_lines[-32:])
    return f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8">
<style>
  body {{ margin:0; height:100vh; display:flex; flex-direction:column; justify-content:center; align-items:center;
          background:#0B1120; font-family:'Segoe UI', sans-serif; color:#E2E8F0; }}
  .win {{ width:1460px; border-radius:14px; overflow:hidden; border:1.5px solid #334155;
          box-shadow:0 24px 55px rgba(0,0,0,0.65); background:#0F172A; }}
  .bar {{ background:#1E293B; padding:12px 20px; display:flex; align-items:center; gap:10px;
          font-size:15px; color:#CBD5E1; font-weight:600; }}
  .dot {{ width:12px; height:12px; border-radius:50%; display:inline-block; }}
  pre {{ margin:0; padding:22px 28px; font-family:'Consolas','Courier New',monospace; font-size:15.5px;
         line-height:1.38; color:#E2E8F0; white-space:pre-wrap; }}
  .thanks {{ margin-top:24px; padding:18px 34px; border-radius:14px; background:linear-gradient(90deg,#1B365D,#2A9D8F);
             font-size:24px; font-weight:700; color:#FFFFFF; box-shadow:0 10px 30px rgba(42,157,143,0.35); }}
</style></head>
<body>
  <div class="win">
    <div class="bar">
      <span class="dot" style="background:#EF4444;"></span>
      <span class="dot" style="background:#F59E0B;"></span>
      <span class="dot" style="background:#22C55E;"></span>
      <span style="margin-left:8px;">Windows PowerShell — C:\\Doancoso2_hethongdubaoluongthucan</span>
    </div>
    <pre><span style="color:#38BDF8;">PS C:\\Doancoso2_hethongdubaoluongthucan&gt;</span> .\\.venv\\Scripts\\python.exe -m pytest -v\n{joined}</pre>
  </div>
  <div class="thanks">🎉 CẢM ƠN QUÝ THẦY CÔ ĐÃ THEO DÕI — ĐỒ ÁN CƠ SỞ 2 (NGUYỄN TUẤN KIỆT - 234795)</div>
</body></html>"""


def record_scene_1(page: Page, base_url: str, target_dur: float, tmp_dir: Path) -> None:
    t0 = time.monotonic()
    intro_file = tmp_dir / "intro.html"
    intro_file.write_text(build_intro_title_html(), encoding="utf-8")
    page.goto(intro_file.as_uri(), wait_until="load")
    page.wait_for_timeout(5500)

    page.goto(base_url, wait_until="domcontentloaded")
    page.wait_for_selector("h1", timeout=30000)
    wait_streamlit_idle(page, min_wait_ms=1400)
    inject_cursor_and_badge(page, "Phân đoạn 1 • Trang chủ & Chỉ số Test chính thức")

    sidebar = page.locator('[data-testid="stSidebar"]')
    move_cursor_to_locator(page, sidebar.locator("h2").first, wait_ms=900)
    page.mouse.move(160, 460, steps=20)
    page.wait_for_timeout(1400)

    tabs = page.locator('[role="tab"]')
    for idx in range(min(tabs.count(), 5)):
        move_cursor_to_locator(page, tabs.nth(idx), wait_ms=700)

    pad_to_target(page, t0, target_dur)


def record_scene_2(page: Page, base_url: str, target_dur: float) -> None:
    t0 = time.monotonic()
    page.goto(base_url, wait_until="domcontentloaded")
    page.wait_for_selector("h1", timeout=30000)
    wait_streamlit_idle(page, min_wait_ms=1200)
    inject_cursor_and_badge(page, "Phân đoạn 2 • Tab 1: Dự báo đơn lẻ & Stress nhiệt 37°C")

    # 1. Chick 7d preset
    btn_chick = page.get_by_role("button", name=re.compile("Gà con 7 ngày"))
    move_cursor_to_locator(page, btn_chick, wait_ms=500)
    btn_chick.click()
    wait_streamlit_idle(page, min_wait_ms=1200)
    inject_cursor_and_badge(page, "Phân đoạn 2 • Tab 1: Kịch bản Gà con 7 ngày (Ross 308)")
    page.mouse.move(1120, 390, steps=18)
    page.wait_for_timeout(2500)

    # 2. Grower 35d preset
    btn_grower = page.get_by_role("button", name=re.compile("Gà trưởng thành 35 ngày"))
    move_cursor_to_locator(page, btn_grower, wait_ms=500)
    btn_grower.click()
    wait_streamlit_idle(page, min_wait_ms=1200)
    inject_cursor_and_badge(page, "Phân đoạn 2 • Tab 1: Gà trưởng thành 35 ngày (THI Bình thường)")
    page.mouse.move(1120, 410, steps=18)
    page.wait_for_timeout(2800)

    # 3. Heatwave 37C preset
    btn_heat = page.get_by_role("button", name=re.compile("Trời nắng nóng 37"))
    move_cursor_to_locator(page, btn_heat, wait_ms=500)
    btn_heat.click()
    wait_streamlit_idle(page, min_wait_ms=1400)
    inject_cursor_and_badge(page, "Phân đoạn 2 • Tab 1: Cảnh báo Đỏ THI > 93 ở 37°C (1.613,87 kg)")
    page.mouse.move(1120, 430, steps=18)
    page.wait_for_timeout(3200)

    smooth_scroll_container(page, 480, steps=26, step_delay_ms=40)
    page.wait_for_timeout(3200)

    # Open 19-feature consistency expander
    exp = page.locator("summary", has_text="Xem chi tiết 19 đặc trưng")
    if exp.count() > 0:
        move_cursor_to_locator(page, exp.first, wait_ms=500)
        exp.first.click()
        wait_streamlit_idle(page, min_wait_ms=900)
        smooth_scroll_container(page, 260, steps=18, step_delay_ms=35)
        page.wait_for_timeout(2500)

    pad_to_target(page, t0, target_dur)


def record_scene_3(page: Page, base_url: str, target_dur: float) -> None:
    t0 = time.monotonic()
    page.goto(base_url, wait_until="domcontentloaded")
    page.wait_for_selector("h1", timeout=30000)
    wait_streamlit_idle(page, min_wait_ms=1000)
    inject_cursor_and_badge(page, "Phân đoạn 3 • Tab 2: Tổng quan Đa chuồng (BARN_A → BARN_E)")

    tab2 = page.get_by_role("tab", name=re.compile("Tổng quan Đa chuồng"))
    move_cursor_to_locator(page, tab2, wait_ms=450)
    tab2.click()
    wait_streamlit_idle(page, min_wait_ms=1400)
    smooth_scroll_container(page, 420, steps=22, step_delay_ms=40)
    page.wait_for_timeout(2500)

    # Return to top and switch to Tab 4
    smooth_scroll_container(page, -500, steps=12, step_delay_ms=25)
    tab4 = page.get_by_role("tab", name=re.compile("Kho cám, Kinh tế"))
    move_cursor_to_locator(page, tab4, wait_ms=450)
    tab4.click()
    wait_streamlit_idle(page, min_wait_ms=1400)
    inject_cursor_and_badge(page, "Phân đoạn 3 • Tab 4: Kho cám, Silo 7 ngày, Kinh tế FCR & What-If")
    smooth_scroll_container(page, 380, steps=20, step_delay_ms=40)

    pad_to_target(page, t0, target_dur)


def record_scene_4(page: Page, base_url: str, target_dur: float) -> None:
    t0 = time.monotonic()
    page.goto(base_url, wait_until="domcontentloaded")
    page.wait_for_selector("h1", timeout=30000)
    wait_streamlit_idle(page, min_wait_ms=1000)
    inject_cursor_and_badge(page, "Phân đoạn 4 • Tab 3: Dự báo hàng loạt từ CSV 45 ngày")

    tab3 = page.get_by_role("tab", name=re.compile("Dự báo hàng loạt"))
    move_cursor_to_locator(page, tab3, wait_ms=450)
    tab3.click()
    wait_streamlit_idle(page, min_wait_ms=1100)

    # Upload sample_demo_upload.csv cleanly into the Batch CSV file input
    uploader_box = page.locator('[data-testid="stFileUploader"]').first
    move_cursor_to_locator(page, uploader_box, wait_ms=600)
    file_input = uploader_box.locator('input[type="file"]')
    file_input.set_input_files(str(SAMPLE_CSV_PATH))
    page.get_by_text("Tổng lượng cám cần chuẩn bị").wait_for(timeout=30000)
    wait_streamlit_idle(page, min_wait_ms=1600)
    inject_cursor_and_badge(page, "Phân đoạn 4 • Kết quả lứa DEMO_BATCH_01 (55.467,4 kg / 45 ngày)")

    page.wait_for_timeout(3000)
    smooth_scroll_container(page, 420, steps=24, step_delay_ms=40)
    page.wait_for_timeout(4500)
    smooth_scroll_container(page, 520, steps=26, step_delay_ms=40)
    page.wait_for_timeout(3500)

    pad_to_target(page, t0, target_dur)


def record_scene_5(page: Page, base_url: str, target_dur: float) -> None:
    t0 = time.monotonic()
    page.goto(base_url, wait_until="domcontentloaded")
    page.wait_for_selector("h1", timeout=30000)
    wait_streamlit_idle(page, min_wait_ms=1000)
    inject_cursor_and_badge(page, "Phân đoạn 5 • Tab 5: KPI Tập Test độc lập (G4.1)")

    tab5 = page.get_by_role("tab", name=re.compile("Hiệu năng mô hình"))
    move_cursor_to_locator(page, tab5, wait_ms=450)
    tab5.click()
    wait_streamlit_idle(page, min_wait_ms=1600)
    page.mouse.move(900, 320, steps=18)
    page.wait_for_timeout(3500)

    # Scroll cleanly through Validation vs Test table + SHAP/Top Errors
    smooth_scroll_container(page, 620, steps=28, step_delay_ms=40)
    page.wait_for_timeout(3500)
    smooth_scroll_container(page, 680, steps=28, step_delay_ms=40)
    inject_cursor_and_badge(page, "Phân đoạn 5 • SHAP Feature Importance & Top 10 Sai số")
    page.wait_for_timeout(3500)

    # Scroll to 300 dpi figure gallery and switch to SHAP Dependence plot
    smooth_scroll_container(page, 650, steps=28, step_delay_ms=40)
    page.wait_for_timeout(3500)
    sel = page.locator('[role="tabpanel"]:visible [data-testid="stSelectbox"]').last
    if sel.count() > 0:
        move_cursor_to_locator(page, sel, wait_ms=500)
        sel.click()
        page.wait_for_timeout(600)
        opt = page.get_by_role("option", name=re.compile("SHAP Dependence"))
        if opt.count() > 0:
            move_cursor_to_locator(page, opt.first, wait_ms=450)
            opt.first.click()
            wait_streamlit_idle(page, min_wait_ms=1500)
            inject_cursor_and_badge(page, "Phân đoạn 5 • Biểu đồ SHAP Dependence (Sinh khối & Stress nhiệt)")
            smooth_scroll_container(page, 260, steps=14, step_delay_ms=35)

    pad_to_target(page, t0, target_dur)


def record_scene_6(page: Page, pytest_output: str, target_dur: float, tmp_dir: Path) -> None:
    t0 = time.monotonic()
    term_file = tmp_dir / "terminal_pytest.html"
    term_file.write_text(build_pytest_terminal_html(pytest_output), encoding="utf-8")
    page.goto(term_file.as_uri(), wait_until="load")
    pad_to_target(page, t0, target_dur)


def mux_scene_av(
    ffmpeg_exe: str,
    raw_webm: Path,
    audio_wav: Path,
    audio_dur: float,
    out_mp4: Path,
) -> None:
    """Scale recorded 1600x900 clip cleanly to 1920x1080 30fps and align length with audio."""
    trim_start = 0.65
    vid_dur = max(0.5, get_media_duration(ffmpeg_exe, raw_webm) - trim_start)
    target_dur = max(audio_dur, 4.0)
    pad_sec = max(0.0, target_dur - vid_dur + 0.5)

    vf = (
        f"scale=1920:1080:flags=lanczos,"
        f"fps=30,"
        f"tpad=stop_mode=clone:stop_duration={pad_sec:.3f},"
        f"format=yuv420p"
    )
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-ss",
            f"{trim_start:.2f}",
            "-i",
            str(raw_webm),
            "-i",
            str(audio_wav),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{target_dur:.3f}",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
    )


def generate_demo_video(output_path: Path = OUTPUT_VIDEO_PATH) -> Path:
    """Run full narrated video capture and compile into an MP4 deliverable."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    py_exe = Path(sys.executable)

    # Capture genuine live pytest summary for Scene 6 before opening browser
    print("[1/5] Running pytest -v for genuine live test proof in Scene 6...")
    pytest_res = subprocess.run(
        [str(py_exe), "-m", "pytest", "-v"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
        check=True,
    )
    pytest_output = pytest_res.stdout.strip()

    with tempfile.TemporaryDirectory(prefix="poultry_demo_rec_") as tmp_str:
        tmp_dir = Path(tmp_str)
        audio_dir = tmp_dir / "audio"
        video_dir = tmp_dir / "video"
        muxed_dir = tmp_dir / "muxed"
        audio_dir.mkdir()
        video_dir.mkdir()
        muxed_dir.mkdir()

        print("[2/5] Synthesizing Vietnamese narration audio via gTTS...")
        audio_info = {}
        total_audio_sec = 0.0
        for scene in SCENES:
            wav_path, dur = synthesize_scene_audio(ffmpeg_exe, scene, audio_dir)
            audio_info[scene.scene_id] = (wav_path, dur)
            total_audio_sec += dur
            print(f"      - {scene.scene_id}: {dur:.2f}s")
        print(f"      Total spoken timeline: {total_audio_sec:.1f}s ({total_audio_sec / 60:.2f} min)")

        port = find_free_port(preferred=8520)
        base_url = f"http://127.0.0.1:{port}"
        no_window_flag = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        print(f"[3/5] Starting Streamlit headless server at {base_url}...")
        server_proc = subprocess.Popen(
            [
                str(py_exe),
                "-m",
                "streamlit",
                "run",
                str(APP_SCRIPT),
                "--server.headless=true",
                "--server.address=127.0.0.1",
                f"--server.port={port}",
                "--browser.gatherUsageStats=false",
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=no_window_flag,
        )

        muxed_parts: List[Path] = []
        try:
            if not wait_for_health(port, timeout_sec=40.0):
                raise RuntimeError(f"Streamlit server failed to start on port {port}")

            print("[4/5] Recording 6 interactive Edge scenes via Playwright...")
            with sync_playwright() as p:
                browser = p.chromium.launch(channel="msedge", headless=True)
                recorders: dict[str, Callable[[Page, float], None]] = {
                    "01_intro_overview": lambda pg, d: record_scene_1(pg, base_url, d, tmp_dir),
                    "02_tab1_single_heatwave": lambda pg, d: record_scene_2(pg, base_url, d),
                    "03_tab2_tab4_farm_ops": lambda pg, d: record_scene_3(pg, base_url, d),
                    "04_tab3_batch_csv": lambda pg, d: record_scene_4(pg, base_url, d),
                    "05_tab5_test_kpi_shap": lambda pg, d: record_scene_5(pg, base_url, d),
                    "06_pytest_closing": lambda pg, d: record_scene_6(pg, pytest_output, d, tmp_dir),
                }

                for scene in SCENES:
                    wav_path, dur = audio_info[scene.scene_id]
                    scene_vid_dir = video_dir / scene.scene_id
                    scene_vid_dir.mkdir(parents=True, exist_ok=True)
                    ctx = browser.new_context(
                        viewport={"width": 1600, "height": 900},
                        record_video_dir=str(scene_vid_dir),
                        record_video_size={"width": 1600, "height": 900},
                    )
                    page = ctx.new_page()
                    recorders[scene.scene_id](page, dur)
                    vid_handle = page.video
                    ctx.close()
                    raw_webm = Path(vid_handle.path())
                    out_part = muxed_dir / f"{scene.scene_id}.mp4"
                    mux_scene_av(ffmpeg_exe, raw_webm, wav_path, dur, out_part)
                    part_dur = get_media_duration(ffmpeg_exe, out_part)
                    print(f"      - Recorded & muxed {scene.scene_id}: {part_dur:.2f}s")
                    muxed_parts.append(out_part)

                browser.close()
        finally:
            if server_proc.poll() is None:
                server_proc.terminate()
                try:
                    server_proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    server_proc.kill()

        print(f"[5/5] Concatenating into {output_path}...")
        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in muxed_parts),
            encoding="utf-8",
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        final_tmp = tmp_dir / "final_demo.mp4"
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(final_tmp),
            ],
            check=True,
            capture_output=True,
        )
        shutil.copy2(final_tmp, output_path)

    final_dur = get_media_duration(ffmpeg_exe, output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[DONE] Saved {output_path} ({final_dur:.1f}s = {final_dur / 60:.2f} min, {size_mb:.2f} MB)")
    return output_path


if __name__ == "__main__":
    generate_demo_video()
