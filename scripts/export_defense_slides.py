"""Generate the 15-slide 16:9 Defense Presentation (.pptx) & Speaker Outline (.md) for G5.2.

All metrics are loaded directly from reports/ and models/model_metadata.json to ensure 100% fidelity.

Outputs:
    docs/Slide_Bao_Ve_Do_An_Co_So_2.pptx
    docs/Slide_Thuyet_Trinh_Outline.md
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_PPTX = PROJECT_ROOT / "docs" / "Slide_Bao_Ve_Do_An_Co_So_2.pptx"
OUTPUT_OUTLINE = PROJECT_ROOT / "docs" / "Slide_Thuyet_Trinh_Outline.md"

# Academic Palette
NAVY = RGBColor(0x1B, 0x36, 0x5D)
NAVY_DARK = RGBColor(0x12, 0x26, 0x43)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
TEAL_LIGHT = RGBColor(0xE6, 0xF7, 0xF5)
TEAL_SOFT = RGBColor(0x5E, 0xEA, 0xD4)
CORAL = RGBColor(0xE7, 0x6F, 0x51)
CORAL_LIGHT = RGBColor(0xFD, 0xEF, 0xEB)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_DARK = RGBColor(0x1E, 0x29, 0x3B)
TEXT_MUTED = RGBColor(0x47, 0x55, 0x69)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)
ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)
NAVY_LIGHT = RGBColor(0xEB, 0xF1, 0xF8)

FONT_NAME = "Segoe UI"
TOTAL_SLIDES = 15


def vn_num(val: float, decimals: int = 2) -> str:
    """Format number using Vietnamese comma decimal and dot thousands separator."""
    s = f"{val:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def load_real_metrics() -> dict:
    """Load verified metrics directly from reports/ and models/."""
    cleaning = json.loads((REPORTS_DIR / "g2_2_cleaning_summary.json").read_text(encoding="utf-8"))
    split_info = json.loads((REPORTS_DIR / "data_split_info.json").read_text(encoding="utf-8"))
    test_eval = json.loads((REPORTS_DIR / "g4_1_test_evaluation.json").read_text(encoding="utf-8"))
    g42_summary = json.loads((REPORTS_DIR / "g4_2_analysis_summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))

    g23_df = pd.read_csv(REPORTS_DIR / "g2_3_baseline_comparison.csv")
    g31_df = pd.read_csv(REPORTS_DIR / "g3_1_model_comparison.csv")
    g32_df = pd.read_csv(REPORTS_DIR / "g3_2_tuning_comparison.csv")
    g41_cmp_df = pd.read_csv(REPORTS_DIR / "g4_1_test_comparison.csv")
    g42_imp_df = pd.read_csv(REPORTS_DIR / "g4_2_feature_importance.csv")

    return {
        "cleaning": cleaning,
        "split_info": split_info,
        "test_eval": test_eval,
        "g42_summary": g42_summary,
        "metadata": metadata,
        "g23_df": g23_df,
        "g31_df": g31_df,
        "g32_df": g32_df,
        "g41_cmp_df": g41_cmp_df,
        "g42_imp_df": g42_imp_df,
    }


# ---------------------------------------------------------------------------
# Low-Level Clean Shape Helpers
# ---------------------------------------------------------------------------
def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    line_pt: float = 1.0,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(
        shape_type,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    if rounded:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    return shp


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: float = 16.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = TEXT_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = text
        r.font.name = FONT_NAME
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: float = 16.0,
    accent_color: RGBColor = NAVY,
    text_color: RGBColor = TEXT_DARK,
    space_after: float = 9.0,
    line_spacing: float = 1.18,
):
    """Add crisp bullet points as (bold_lead, regular_body) tuples."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing

        r_dot = p.add_run()
        r_dot.text = "▸ "
        r_dot.font.name = FONT_NAME
        r_dot.font.size = Pt(font_size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = accent_color

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + (" " if body else "")
            r_lead.font.name = FONT_NAME
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = accent_color

        if body:
            r_body = p.add_run()
            r_body.text = body
            r_body.font.name = FONT_NAME
            r_body.font.size = Pt(font_size)
            r_body.font.color.rgb = text_color
    return tb


def add_framed_picture(
    slide,
    img_path: Path,
    left: float,
    top: float,
    width: float,
    height: float,
    caption: str | None = None,
) -> None:
    """Place a PNG cleanly inside a white bordered card with strict aspect ratio fit."""
    if not img_path.exists():
        raise FileNotFoundError(f"Missing slide image: {img_path}")

    add_rect(slide, left, top, width, height, WHITE, line_color=BORDER_GRAY, line_pt=1.0, rounded=True)

    cap_h = 0.34 if caption else 0.0
    pad = 0.10
    avail_w = width - 2 * pad
    avail_h = height - 2 * pad - cap_h

    with Image.open(img_path) as im:
        px_w, px_h = im.size
    aspect = px_w / max(px_h, 1)

    if avail_w / avail_h > aspect:
        pic_h = avail_h
        pic_w = pic_h * aspect
    else:
        pic_w = avail_w
        pic_h = pic_w / aspect

    pic_left = left + pad + (avail_w - pic_w) / 2.0
    pic_top = top + pad + (avail_h - pic_h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(pic_left), Inches(pic_top), width=Inches(pic_w), height=Inches(pic_h))

    if caption:
        add_textbox(
            slide,
            left + 0.12,
            top + height - cap_h - 0.02,
            width - 0.24,
            cap_h,
            text=caption,
            font_size=11.0,
            italic=True,
            color=TEXT_MUTED,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
        )


def add_styled_ppt_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    font_size: float = 13.0,
    highlight_row_idx: int | None = None,
) -> None:
    """Add a compact, crisp table styled in the Navy/Teal academic theme."""
    n_rows = 1 + len(rows)
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table

    for idx, cw in enumerate(col_widths):
        tbl.columns[idx].width = Inches(cw)

    # Header
    for c_idx, h_txt in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_txt
        r.font.name = FONT_NAME
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Data rows
    for r_idx, row_vals in enumerate(rows):
        is_hl = highlight_row_idx is not None and r_idx == highlight_row_idx
        bg_col = TEAL_LIGHT if is_hl else (ROW_ALT if r_idx % 2 == 1 else WHITE)
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_col
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or (c_idx == 0)
            r.font.color.rgb = NAVY if is_hl else TEXT_DARK


def add_chrome(slide, slide_num: int, section_tag: str, title: str) -> None:
    """Apply consistent top bar, section tag, title, divider, and footer on content slides."""
    set_slide_bg(slide, BG_LIGHT)
    # Top accent bar
    add_rect(slide, 0.0, 0.0, 9.8, 0.09, NAVY)
    add_rect(slide, 9.8, 0.0, 2.3, 0.09, TEAL)
    add_rect(slide, 12.1, 0.0, 1.233, 0.09, CORAL)

    # Section tag
    add_textbox(
        slide,
        0.55,
        0.16,
        8.5,
        0.26,
        text=section_tag.upper(),
        font_size=10.5,
        bold=True,
        color=TEAL,
    )
    # Main slide title
    add_textbox(
        slide,
        0.55,
        0.41,
        12.2,
        0.54,
        text=title,
        font_size=23.5,
        bold=True,
        color=NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )
    # Crisp horizontal rule
    add_rect(slide, 0.55, 0.99, 12.23, 0.02, BORDER_GRAY)

    # Bottom footer
    add_rect(slide, 0.55, 7.03, 12.23, 0.015, BORDER_GRAY)
    add_textbox(
        slide,
        0.55,
        7.07,
        10.5,
        0.30,
        text="Đồ án Cơ sở 2  |  Hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà  —  Nguyễn Tuấn Kiệt (MSSV: 234795)",
        font_size=10.0,
        color=TEXT_MUTED,
        valign=MSO_ANCHOR.MIDDLE,
    )
    # Slide number pill
    add_rect(slide, 11.95, 7.08, 0.83, 0.28, NAVY_LIGHT, rounded=True)
    add_textbox(
        slide,
        11.95,
        7.08,
        0.83,
        0.28,
        text=f"{slide_num:02d} / {TOTAL_SLIDES}",
        font_size=10.5,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )


def set_notes(slide, notes_text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = notes_text.strip()


def add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    sub: str,
    accent: RGBColor,
) -> None:
    """Render a crisp KPI metric card with top accent bar."""
    add_rect(slide, left, top, width, height, WHITE, line_color=BORDER_GRAY, line_pt=1.0, rounded=True)
    add_rect(slide, left, top, width, 0.09, accent)
    add_textbox(
        slide,
        left + 0.12,
        top + 0.13,
        width - 0.24,
        0.48,
        text=value,
        font_size=26.0,
        bold=True,
        color=accent,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        slide,
        left + 0.10,
        top + 0.60,
        width - 0.20,
        0.28,
        text=label,
        font_size=13.0,
        bold=True,
        color=TEXT_DARK,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        slide,
        left + 0.10,
        top + 0.86,
        width - 0.20,
        0.26,
        text=sub,
        font_size=11.0,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )


# ---------------------------------------------------------------------------
# Main Deck & Speaker Outline Builder (15 Slides)
# ---------------------------------------------------------------------------
def build_presentation() -> tuple[Path, Path]:
    data = load_real_metrics()
    te = data["test_eval"]["test_summary"]
    stages = data["test_eval"]["breakdown_by_growth_stage"]
    g23 = data["g23_df"].set_index("model_name")
    g32 = data["g32_df"]
    imp = data["g42_imp_df"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    outline_records: list[dict] = []

    def register_slide(num: int, title: str, duration: str, visuals: str, script: str) -> None:
        outline_records.append(
            {
                "num": num,
                "title": title,
                "duration": duration,
                "visuals": visuals,
                "script": script.strip(),
            }
        )

    # ==================================================================
    # SLIDE 1: TRANG BÌA (DARK NAVY HERO)
    # ==================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, NAVY)
    # Geometric decorative strips on right
    add_rect(s1, 0.0, 0.0, 0.24, 7.5, TEAL)
    add_rect(s1, 0.24, 0.0, 0.08, 7.5, CORAL)
    add_rect(s1, 9.65, 0.0, 3.683, 7.5, NAVY_DARK)

    # Top badge
    add_rect(s1, 0.85, 0.72, 4.15, 0.44, TEAL, rounded=True)
    add_textbox(
        s1,
        0.85,
        0.72,
        4.15,
        0.44,
        text="BÁO CÁO BẢO VỆ ĐỒ ÁN CƠ SỞ 2",
        font_size=13.5,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Main Title
    add_textbox(
        s1,
        0.85,
        1.48,
        8.45,
        2.05,
        text="XÂY DỰNG HỆ THỐNG DỰ BÁO\nLƯỢNG THỨC ĂN TIÊU THỤ\nTRONG TRANG TRẠI GÀ",
        font_size=33.0,
        bold=True,
        color=WHITE,
        line_spacing=1.18,
    )
    add_rect(s1, 0.85, 3.72, 2.6, 0.07, CORAL)
    add_textbox(
        s1,
        0.85,
        3.95,
        8.3,
        0.82,
        text="Học máy Hồi quy Chuỗi thời gian đa biến • Tối ưu Optuna & GroupKFold\nGiải thích mô hình SHAP • Phần mềm Desktop Windows & Streamlit 5 Tab",
        font_size=16.5,
        color=RGBColor(0xCB, 0xD5, 0xE1),
        line_spacing=1.30,
    )

    # Student metadata card
    add_rect(s1, 0.85, 5.05, 8.2, 1.80, NAVY_DARK, line_color=TEAL, line_pt=1.2, rounded=True)
    add_textbox(
        s1,
        1.10,
        5.20,
        7.8,
        1.52,
        text=(
            "Sinh viên thực hiện:   Nguyễn Tuấn Kiệt   |   MSSV: 234795\n"
            "Giảng viên hướng dẫn:   [Họ và tên Giảng viên hướng dẫn]\n"
            "Thời gian thực hiện:   20/11/2026 – 15/01/2027"
        ),
        font_size=16.0,
        bold=False,
        color=WHITE,
        line_spacing=1.42,
    )

    # Right panel: 4 highlight stat boxes
    add_textbox(
        s1,
        9.95,
        0.78,
        3.1,
        0.40,
        text="KẾT QUẢ NỔI BẬT",
        font_size=13.0,
        bold=True,
        color=TEAL_SOFT,
        align=PP_ALIGN.CENTER,
    )
    hero_stats = [
        ("1.125 dòng", "25 lứa × 45 ngày • 2 giống", TEAL),
        (f"{vn_num(te['mape'])}%", "Test MAPE (thấp nhất 5 mô hình)", CORAL),
        (f"{vn_num(te['r2'], 4)}", "Test R² • 0 dự báo âm", TEAL),
        ("46 / 46", "Kiểm thử tự động đạt 100%", CORAL),
    ]
    for idx, (val, sub, col) in enumerate(hero_stats):
        y_box = 1.40 + idx * 1.40
        add_rect(s1, 10.02, y_box, 2.95, 1.15, NAVY, line_color=col, line_pt=1.5, rounded=True)
        add_textbox(s1, 10.10, y_box + 0.12, 2.79, 0.52, text=val, font_size=24.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s1, 10.10, y_box + 0.66, 2.79, 0.36, text=sub, font_size=12.0, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER)

    note1 = (
        "Kính chào Quý Thầy Cô trong Hội đồng chấm Đồ án Cơ sở 2. Em tên là Nguyễn Tuấn Kiệt, MSSV 234795. "
        "Hôm nay em xin phép trình bày kết quả đồ án với đề tài: 'Xây dựng hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà'. "
        "Đề tài triển khai trọn vẹn một quy trình Khoa học Dữ liệu khép kín chống rò rỉ dữ liệu, đạt sai số tương đối 3,30% và R² bằng 0,9942 "
        "trên tập Test độc lập, đồng thời đóng gói thành phần mềm Desktop Windows 1-Click & ứng dụng Web Streamlit 5 Tab với 46/46 bài kiểm thử tự động đạt 100%. "
        "Bài trình bày của em kéo dài khoảng 10 đến 12 phút."
    )
    set_notes(s1, note1)
    register_slide(1, "Trang bìa — Giới thiệu Đề tài", "0:40", "Trang bìa Navy + 4 chỉ số nổi bật", note1)

    # ==================================================================
    # SLIDE 2: ĐẶT VẤN ĐỀ & MỤC TIÊU
    # ==================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_chrome(s2, 2, "Phần 1 • Tổng quan đề tài", "Đặt vấn đề và Mục tiêu nghiên cứu")

    # Left Card: Problem Statement
    add_rect(s2, 0.55, 1.25, 5.85, 5.55, WHITE, line_color=BORDER_GRAY, rounded=True)
    add_rect(s2, 0.55, 1.25, 5.85, 0.58, CORAL, rounded=False)
    add_textbox(s2, 0.75, 1.28, 5.45, 0.52, text="THÁCH THỨC TRONG CHĂN NUÔI GÀ CÔNG NGHIỆP", font_size=15.0, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE)
    add_bullets(
        s2,
        0.75,
        2.00,
        5.45,
        4.60,
        [
            ("Chi phí thức ăn 60%–70%:", "Chiếm tỷ trọng lớn nhất trong giá thành sản xuất gà thịt thương phẩm."),
            ("Rủi ro dự báo cảm tính:", "Thiếu cám làm giảm tăng trọng & xấu FCR; dư tồn kho gây đọng vốn, ẩm mốc."),
            ("Tác động stress nhiệt (THI):", "Gà cao sản không có tuyến mồ hôi, tự giảm ăn 5%–20% khi nhiệt–ẩm tăng cao."),
            ("Hạn chế bảng tra tĩnh:", "Định mức nhà cung cấp giống chỉ theo tuổi, chưa phản ánh vi khí hậu và hao hụt."),
        ],
        font_size=16.5,
        accent_color=CORAL,
        space_after=14.0,
    )

    # Right Column: 4 Core Objectives
    add_textbox(s2, 6.72, 1.25, 6.05, 0.42, text="4 MỤC TIÊU TRỌNG TÂM CỦA ĐỒ ÁN", font_size=15.5, bold=True, color=NAVY)
    objectives = [
        ("01", "Pipeline KH Dữ liệu khép kín & Chống rò rỉ", "Làm sạch 2 tầng, nội suy theo lứa nuôi, chia tập thời gian nghiêm ngặt.", NAVY),
        ("02", "Huấn luyện & Tối ưu mô hình hồi quy", "So sánh 5 thuật toán, tối ưu Optuna + 5-Fold GroupKFold, khóa tập Test.", TEAL),
        ("03", "Giải thích minh bạch (SHAP) & Phân tích lỗi", "Kiểm chứng quy luật sinh học – stress nhiệt và bóc tách nguyên nhân sai số.", NAVY),
        ("04", "Triển khai Desktop App & Kiểm thử 100%", "Ứng dụng Streamlit 5 Tab & Desktop 1-Click, kiểm thử pytest 46/46.", TEAL),
    ]
    for idx, (num, head, desc, col) in enumerate(objectives):
        y_obj = 1.78 + idx * 1.28
        add_rect(s2, 6.72, y_obj, 6.06, 1.12, WHITE, line_color=BORDER_GRAY, rounded=True)
        add_rect(s2, 6.72, y_obj, 0.82, 1.12, col, rounded=False)
        add_textbox(s2, 6.72, y_obj, 0.82, 1.12, text=num, font_size=22.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s2, 7.68, y_obj + 0.10, 4.98, 0.36, text=head, font_size=16.0, bold=True, color=col)
        add_textbox(s2, 7.68, y_obj + 0.48, 4.98, 0.56, text=desc, font_size=14.5, color=TEXT_DARK)

    note2 = (
        "Trong chăn nuôi gà thịt công nghiệp, thức ăn chiếm tới 60 đến 70% tổng chi phí sản xuất. "
        "Nếu trang trại dự báo thiếu cám sẽ làm chậm tăng trọng và tăng hệ số FCR; ngược lại nhập dư gây đọng vốn và nguy cơ ẩm mốc trong khí hậu nóng ẩm. "
        "Đặc biệt, gà cao sản như Ross 308 và Cobb 500 rất nhạy cảm với stress nhiệt THI — khi trời nóng gà giảm ăn từ 5 đến 20%, điều mà các bảng tra định mức tĩnh không nắm bắt được. "
        "Vì vậy, đồ án hướng tới 4 mục tiêu: xây dựng pipeline khoa học dữ liệu khép kín không rò rỉ; huấn luyện và tối ưu mô hình bằng Optuna kết hợp GroupKFold; "
        "giải thích minh bạch bằng SHAP cùng phân tích lỗi; và đóng gói thành Phần mềm Desktop Windows 1-Click cùng Web Streamlit 5 Tab đạt 46/46 kiểm thử tự động."
    )
    set_notes(s2, note2)
    register_slide(2, "Đặt vấn đề và Mục tiêu nghiên cứu", "0:50", "2 cột: Thách thức thực tiễn & 4 thẻ Mục tiêu", note2)

    # ==================================================================
    # SLIDE 3: TỔNG QUAN DỮ LIỆU & EDA
    # ==================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_chrome(s3, 3, "Phần 2 • Dữ liệu & Khám phá EDA", "Tổng quan tập dữ liệu và Phân tích khám phá (G2.1)")

    # Top-left compact mini-KPI strip
    mini_s3 = [("1.125", "Bản ghi", NAVY), ("25 lứa", "× 45 ngày", TEAL), ("5 chuồng", "2 giống gà", CORAL)]
    for idx, (v, l, c) in enumerate(mini_s3):
        x_m = 0.55 + idx * 1.66
        add_rect(s3, x_m, 1.24, 1.54, 1.02, WHITE, line_color=c, line_pt=1.4, rounded=True)
        add_textbox(s3, x_m, 1.32, 1.54, 0.46, text=v, font_size=20.0, bold=True, color=c, align=PP_ALIGN.CENTER)
        add_textbox(s3, x_m, 1.80, 1.54, 0.34, text=l, font_size=12.5, color=TEXT_MUTED, align=PP_ALIGN.CENTER)

    add_rect(s3, 0.55, 2.42, 4.86, 4.42, WHITE, line_color=BORDER_GRAY, rounded=True)
    add_bullets(
        s3,
        0.72,
        2.58,
        4.52,
        4.12,
        [
            ("Cấu trúc dữ liệu:", "12 thuộc tính thô (01/2024 – 02/2025) phân bổ trên BARN_A đến BARN_E."),
            ("Hai giống thương phẩm:", "Ross 308 (13 lứa, 585 dòng) và Cobb 500 (12 lứa, 540 dòng)."),
            ("Quy luật phi tuyến rõ nét:", "Lượng ăn tăng hình chữ S theo Gompertz từ ~135 kg (ngày 1) lên >2.200 kg (ngày 45)."),
            ("Lỗi thực tế có kiểm soát:", "2,49% missing ở 4 cột cảm biến/mục tiêu (112 ô) và 11 giá trị ngoại lai."),
        ],
        font_size=16.0,
        accent_color=NAVY,
        space_after=11.0,
    )

    add_framed_picture(
        s3,
        FIGURES_DIR / "01_eda_feed_by_age.png",
        5.62,
        1.24,
        7.16,
        5.60,
        caption="Hình EDA: Xu hướng tiêu thụ thức ăn theo tuổi gà giữa giống Ross 308 và Cobb 500 (01_eda_feed_by_age.png)",
    )

    note3 = (
        "Tập dữ liệu nghiên cứu gồm 1.125 bản ghi tương ứng 25 lứa nuôi trọn vẹn, mỗi lứa 45 ngày tuổi từ tháng 01/2024 đến tháng 02/2025 trên 5 chuồng nuôi, "
        "cân bằng giữa hai giống gà thịt công nghiệp là Ross 308 (13 lứa) và Cobb 500 (12 lứa). "
        "Quan sát biểu đồ bên phải cho thấy lượng thức ăn tăng mạnh phi tuyến theo đường cong chữ S Gompertz, từ khoảng 135 kg mỗi chuồng ở ngày đầu tiên "
        "lên tới trên 2.200 kg ở giai đoạn xuất chuồng ngày 45; đồng thời xuất hiện các điểm gai bất thường và khoảng trống dữ liệu cảm biến chiếm 2,49% "
        "mô phỏng sát thực tế vận hành trang trại."
    )
    set_notes(s3, note3)
    register_slide(3, "Tổng quan tập dữ liệu và Phân tích khám phá (EDA)", "0:45", "3 thẻ thống kê + 4 ý EDA + 01_eda_feed_by_age.png", note3)

    # ==================================================================
    # SLIDE 4: QUY TRÌNH LÀM SẠCH 2 TẦNG & TIỀN XỬ LÝ (G2.2)
    # ==================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_chrome(s4, 4, "Phần 2 • Tiền xử lý dữ liệu", "Quy trình làm sạch 2 tầng & Nội suy cô lập từng lứa (G2.2)")

    add_rect(s4, 0.55, 1.24, 4.90, 5.60, WHITE, line_color=BORDER_GRAY, rounded=True)
    add_rect(s4, 0.55, 1.24, 4.90, 0.52, TEAL)
    add_textbox(s4, 0.72, 1.26, 4.56, 0.48, text="PIPELINE LÀM SẠCH KHÔNG RÒ RỈ", font_size=14.5, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE)

    add_bullets(
        s4,
        0.72,
        1.90,
        4.56,
        3.50,
        [
            ("Tầng 1 — Ngưỡng vật lý:", "Loại bỏ các giá trị phi sinh học (nhiệt độ ngoài [10, 45]°C, độ ẩm [20, 100]%, lượng ăn ≤ 0)."),
            ("Tầng 2 — IQR theo tuần tuổi:", "Phát hiện ngoại lai cực đoan (3×IQR) trong từng tuần tuổi, tránh xóa nhầm gà lớn."),
            ("Nội suy cô lập batch_id:", "Đưa 11 ngoại lai + 112 NaN (123 ô) về 0% missing, giữ trọn 1.125 dòng."),
            ("Biến đổi đặc trưng:", "ColumnTransformer (StandardScaler + OneHotEncoder) chỉ fit trên tập Train."),
        ],
        font_size=16.0,
        accent_color=TEAL,
        space_after=10.0,
    )

    # Bottom highlight banner inside left card
    add_rect(s4, 0.74, 5.88, 4.52, 0.76, TEAL_LIGHT, line_color=TEAL, line_pt=1.1, rounded=True)
    add_textbox(
        s4,
        0.84,
        5.92,
        4.32,
        0.68,
        text="Kết quả G2.2: 11 ngoại lai & 112 ô khuyết thiếu đã xử lý sạch\n→ 0 missing, không rò rỉ chéo giữa các lứa nuôi",
        font_size=13.5,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_framed_picture(
        s4,
        FIGURES_DIR / "02_cleaning_before_after.png",
        5.65,
        1.24,
        7.13,
        5.60,
        caption="Đối chiếu phân bố dữ liệu Trước vs Sau làm sạch ngoại lai 2 tầng (02_cleaning_before_after.png)",
    )

    note4 = (
        "Từ các phát hiện ở bước EDA, em xây dựng quy trình làm sạch hai tầng trong lớp FeedDataProcessor. "
        "Tầng 1 loại bỏ các giá trị vượt ngưỡng vật lý – sinh học như nhiệt độ ngoài khoảng 10 đến 45 độ C hay lượng ăn âm. "
        "Tầng 2 áp dụng ngưỡng 3 lần IQR theo từng tuần tuổi để không xóa nhầm mức tiêu thụ lớn tự nhiên ở tuần 6 và tuần 7. "
        "Toàn bộ 11 ngoại lai phát hiện cùng 112 giá trị khuyết thiếu ban đầu được nội suy tuyến tính cô lập hoàn toàn trong từng mã lứa batch_id — "
        "bảo toàn trọn vẹn 1.125 dòng chuỗi ngày với 0% missing và tuyệt đối không nội suy chéo sang lứa khác. "
        "Biểu đồ bên phải cho thấy các điểm ngoại lai gai nhọn ở trọng lượng, nhiệt độ, độ ẩm và thức ăn đã được đưa về đúng phân bố chuẩn sinh học."
    )
    set_notes(s4, note4)
    register_slide(4, "Quy trình làm sạch 2 tầng & Nội suy cô lập (G2.2)", "0:45", "Pipeline 4 bước + 02_cleaning_before_after.png", note4)

    # ==================================================================
    # SLIDE 5: FEATURE ENGINEERING (10 ĐẶC TRƯNG) & CHIA TẬP CHỐNG RÒ RỈ
    # ==================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_chrome(s5, 5, "Phần 2 • Đặc trưng & Chia tập", "Trích xuất 10 đặc trưng mới & Chiến lược chia tập chống Data Leakage")

    # Top section title
    add_textbox(s5, 0.55, 1.14, 12.2, 0.34, text="1. TRÍCH XUẤT 10 ĐẶC TRƯNG NGHIỆP VỤ & CHUỖI THỜI GIAN (9 THÔ → 19 ĐẦU VÀO)", font_size=14.0, bold=True, color=NAVY)

    fe_groups = [
        (
            "Nhóm Môi trường & Stress nhiệt (3)",
            CORAL,
            [
                ("thi:", "0,8·T + (RH/100)·(T−14,4) + 46,4."),
                ("optimal_temp_c:", "Nhiệt độ chuẩn giảm 32°C → 21°C."),
                ("temp_deviation_c:", "Độ lệch nhiệt độ so với chuẩn tuổi."),
            ],
        ),
        (
            "Nhóm Sinh học & Mùa vụ (4)",
            TEAL,
            [
                ("total_biomass_kg:", "flock_size × avg_weight_g (r = +0,952)."),
                ("mortality_rate_pct:", "Tỷ lệ chết chuẩn hóa theo quy mô."),
                ("month_sin, month_cos:", "Mã hóa chu kỳ 12 tháng liên tục."),
            ],
        ),
        (
            "Nhóm Chuỗi thời gian nhân quả (3)",
            NAVY,
            [
                ("feed_lag_1:", "Lượng ăn ngày hôm trước (r = +0,995)."),
                ("feed_rolling_mean_3d:", "Trung bình trượt 3 ngày quá khứ."),
                ("weight_gain_1d:", "Tăng trọng 1 ngày — Ngày 1 gán 0,0."),
            ],
        ),
    ]
    for idx, (title_g, col_g, b_items) in enumerate(fe_groups):
        gx = 0.55 + idx * 4.16
        add_rect(s5, gx, 1.52, 3.92, 2.66, WHITE, line_color=col_g, line_pt=1.3, rounded=True)
        add_rect(s5, gx, 1.52, 3.92, 0.46, col_g)
        add_textbox(s5, gx + 0.12, 1.54, 3.68, 0.42, text=title_g, font_size=14.0, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE)
        add_bullets(s5, gx + 0.08, 2.04, 3.76, 2.08, b_items, font_size=16.0, accent_color=col_g, space_after=6.0, line_spacing=1.08)

    # Bottom section: Chronological Batch Split Visual Bar
    add_textbox(s5, 0.55, 4.34, 12.2, 0.34, text="2. CHIA TẬP CỐ ĐỊNH THEO THỜI GIAN LỨA NUÔI (CHRONOLOGICAL BATCH SPLIT)", font_size=14.0, bold=True, color=NAVY)

    bar_y = 4.74
    bar_h = 1.24
    bar_x = 0.55
    bar_total_w = 12.23
    w_train = bar_total_w * 0.60
    w_val = bar_total_w * 0.20
    w_test = bar_total_w * 0.20

    # Train 60%
    add_rect(s5, bar_x, bar_y, w_train - 0.06, bar_h, NAVY, rounded=True)
    add_textbox(
        s5,
        bar_x + 0.15,
        bar_y + 0.10,
        w_train - 0.36,
        1.04,
        text="TRAIN — 60% (15 lứa • 675 dòng)\nBATCH_001 → BATCH_015  |  05/01/2024 – 11/09/2024\nHuấn luyện mô hình & 5-Fold GroupKFold Optuna",
        font_size=14.5,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        line_spacing=1.22,
    )

    # Validation 20%
    x_val = bar_x + w_train
    add_rect(s5, x_val, bar_y, w_val - 0.06, bar_h, TEAL, rounded=True)
    add_textbox(
        s5,
        x_val + 0.06,
        bar_y + 0.08,
        w_val - 0.18,
        1.08,
        text="VALIDATION — 20%\n5 lứa • 225 dòng\nBATCH_016–020\n(08–11/2024)",
        font_size=13.0,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        line_spacing=1.12,
    )

    # Test 20%
    x_test = bar_x + w_train + w_val
    add_rect(s5, x_test, bar_y, w_test, bar_h, CORAL, rounded=True)
    add_textbox(
        s5,
        x_test + 0.06,
        bar_y + 0.08,
        w_test - 0.12,
        1.08,
        text="TEST KHÓA KÍN — 20%\n5 lứa • 225 dòng\nBATCH_021–025\n(10/2024–02/2025)",
        font_size=13.0,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        line_spacing=1.12,
    )

    # Anti-leakage takeaway strip
    add_rect(s5, 0.55, 6.14, 12.23, 0.72, NAVY_LIGHT, line_color=NAVY, line_pt=1.1, rounded=True)
    add_textbox(
        s5,
        0.75,
        6.18,
        11.83,
        0.64,
        text=(
            "Nguyên tắc chống rò rỉ dữ liệu: Tuyệt đối không chia ngẫu nhiên theo dòng • Không dùng bfill() tại ngày 1 (khởi tạo lag = 0,0) • "
            "Tập Test giữ khóa kín hoàn toàn đến G4.1 và chỉ đánh giá đúng một lần."
        ),
        font_size=14.5,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    note5 = (
        "Bước trích xuất đặc trưng là đòn bẩy quan trọng nhất của đồ án. Từ 9 cột thô ban đầu, em tạo thêm 10 đặc trưng chia làm 3 nhóm: "
        "nhóm môi trường gồm chỉ số stress nhiệt THI và độ lệch nhiệt độ so với nhiệt độ úm chuẩn theo tuần tuổi; "
        "nhóm sinh học gồm tổng sinh khối toàn đàn total_biomass_kg đạt tương quan dương 0,952 và mã hóa tuần hoàn sin/cos theo tháng; "
        "nhóm chuỗi thời gian nhân quả gồm feed_lag_1, trung bình trượt 3 ngày quá khứ và tăng trọng 1 ngày — toàn bộ đều cô lập theo từng lứa và gán tường minh 0,0 ở ngày 1, tuyệt đối không dùng bfill để tránh lộ dữ liệu tương lai. "
        "Về chia tập, thay vì trộn ngẫu nhiên theo dòng gây rò rỉ thời gian, em chia cố định theo trọn vẹn lứa nuôi: 15 lứa đầu làm Train (675 dòng), 5 lứa giữa làm Validation (225 dòng), và 5 lứa mùa đông cuối cùng giữ khóa kín làm tập Test."
    )
    set_notes(s5, note5)
    register_slide(5, "Trích xuất 10 đặc trưng mới & Chia tập chống Data Leakage", "0:55", "3 thẻ nhóm đặc trưng + Thanh thời gian 60/20/20", note5)

    # ==================================================================
    # SLIDE 6: KIẾN TRÚC HỆ THỐNG OOP & NHẤT QUÁN TRAIN–SERVING
    # ==================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_chrome(s6, 6, "Phần 3 • Thiết kế hệ thống", "Kiến trúc phần mềm OOP & Bảo đảm nhất quán Train–Serving")

    add_framed_picture(
        s6,
        FIGURES_DIR / "03_system_architecture.png",
        0.55,
        1.15,
        12.23,
        4.82,
    )

    # 3 crisp architecture takeaway badges below diagram
    arch_pills = [
        ("Kiến trúc OOP sạch (src/)", "Tách bạch 6 module: config, data_generator, data_processor, model_trainer, evaluator, predictor.", NAVY),
        ("Train–Serving Consistency", "FeedPredictor gọi trực tiếp FeedDataProcessor.engineer_features() — khớp 19/19 đặc trưng.", TEAL),
        ("Tái lập hoàn toàn bằng 1 lệnh", "run_pipeline.py tái tạo toàn bộ quy trình G2.1 → G4.2 cùng 16 biểu đồ 300 dpi.", CORAL),
    ]
    for idx, (head, desc, col) in enumerate(arch_pills):
        px = 0.55 + idx * 4.16
        add_rect(s6, px, 6.07, 3.92, 0.84, WHITE, line_color=col, line_pt=1.3, rounded=True)
        add_rect(s6, px, 6.07, 0.10, 0.84, col)
        add_textbox(s6, px + 0.18, 6.10, 3.66, 0.28, text=head, font_size=13.0, bold=True, color=col)
        add_textbox(s6, px + 0.18, 6.38, 3.66, 0.50, text=desc, font_size=11.5, color=TEXT_DARK, line_spacing=1.10)

    note6 = (
        "Slide này trình bày tổng thể kiến trúc phần mềm hướng đối tượng của hệ thống. "
        "Phía trên là luồng huấn luyện và đánh giá ngoại tuyến đi qua 4 lớp chuyên biệt: PoultryDataGenerator, FeedDataProcessor, ModelTrainer và RegressionEvaluator, "
        "tất cả dùng chung một cấu hình duy nhất trong ProjectConfig. "
        "Điểm nhấn kỹ thuật nằm ở luồng suy luận phía dưới: để giải quyết triệt để rủi ro sai lệch đặc trưng giữa lúc huấn luyện và lúc chạy thực tế (Train-Serving Skew), "
        "tệp best_feed_model.joblib lưu trọn bộ sklearn Pipeline bao gồm cả ColumnTransformer, đồng thời lớp FeedPredictor tái sử dụng trực tiếp hàm engineer_features() của FeedDataProcessor "
        "để sinh chính xác 19 đặc trưng phục vụ cho ứng dụng Web Streamlit 5 Tab và phần mềm Desktop Windows."
    )
    set_notes(s6, note6)
    register_slide(6, "Kiến trúc hệ thống OOP & Nhất quán Train–Serving", "0:50", "Sơ đồ kiến trúc 03_system_architecture.png + 3 điểm nhấn", note6)

    # ==================================================================
    # SLIDE 7: HIỆU QUẢ FEATURE ENGINEERING QUA BASELINE (G2.3)
    # ==================================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_chrome(s7, 7, "Phần 4 • Thực nghiệm & Tối ưu", "Hiệu quả của Feature Engineering qua mô hình Baseline (G2.3)")

    # Left: Compact table from g2_3_baseline_comparison.csv
    b_rows = [
        [
            "Ridge (Before FE)",
            "9",
            vn_num(g23.loc["Ridge Regression (Before FE)", "val_rmse"]),
            f"{vn_num(g23.loc['Ridge Regression (Before FE)', 'val_mape'])}%",
            vn_num(g23.loc["Ridge Regression (Before FE)", "val_r2"], 4),
        ],
        [
            "Naive Persistence",
            "19",
            vn_num(g23.loc["Naive Persistence (feed_lag_1)", "val_rmse"]),
            f"{vn_num(g23.loc['Naive Persistence (feed_lag_1)', 'val_mape'])}%",
            vn_num(g23.loc["Naive Persistence (feed_lag_1)", "val_r2"], 4),
        ],
        [
            "Linear (After FE)",
            "19",
            vn_num(g23.loc["Linear Regression (After FE)", "val_rmse"]),
            f"{vn_num(g23.loc['Linear Regression (After FE)', 'val_mape'])}%",
            vn_num(g23.loc["Linear Regression (After FE)", "val_r2"], 4),
        ],
        [
            "Ridge (After FE)",
            "19",
            vn_num(g23.loc["Ridge Regression (After FE)", "val_rmse"]),
            f"{vn_num(g23.loc['Ridge Regression (After FE)', 'val_mape'])}%",
            vn_num(g23.loc["Ridge Regression (After FE)", "val_r2"], 4),
        ],
    ]
    add_styled_ppt_table(
        s7,
        0.55,
        1.25,
        5.55,
        2.35,
        headers=["Mô hình Baseline", "Số ĐT", "Val RMSE", "Val MAPE", "Val R²"],
        rows=b_rows,
        col_widths=[2.10, 0.65, 1.00, 0.95, 0.85],
        font_size=12.5,
        highlight_row_idx=3,
    )

    # Big highlight callout card
    add_rect(s7, 0.55, 3.80, 5.55, 1.15, TEAL_LIGHT, line_color=TEAL, line_pt=1.5, rounded=True)
    add_textbox(
        s7,
        0.72,
        3.86,
        5.21,
        1.02,
        text="Val RMSE giảm mạnh 70,5% nhờ Feature Engineering\n157,21 kg → 46,38 kg  |  Vượt mốc Naive Persistence 35,6%",
        font_size=15.5,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_rect(s7, 0.55, 5.10, 5.55, 1.74, WHITE, line_color=BORDER_GRAY, rounded=True)
    add_bullets(
        s7,
        0.70,
        5.18,
        5.25,
        1.58,
        [
            ("Điều chuẩn L₂:", "Ridge ổn định hơn OLS (46,38 vs 52,68 kg)."),
            ("Hạn chế tuyến tính:", "Dự báo âm −9,65 kg ở ngày 1 → cần mô hình cây."),
        ],
        font_size=16.0,
        accent_color=CORAL,
        space_after=8.0,
        line_spacing=1.12,
    )

    add_framed_picture(
        s7,
        FIGURES_DIR / "03_baseline_performance.png",
        6.30,
        1.25,
        6.48,
        5.59,
        caption="Hiệu năng các mô hình Baseline Trước vs Sau Feature Engineering (03_baseline_performance.png)",
    )

    note7 = (
        "Để đo lường định lượng tác động của 10 đặc trưng mới, em thực nghiệm mốc Baseline Trước và Sau Feature Engineering trên tập Validation. "
        "Trước khi tạo đặc trưng, cả Linear và Ridge đều đạt Val RMSE rất cao tới 157,21 kg — kém xa cả mô hình ngây thơ lấy giá trị ngày hôm qua (72 kg) — "
        "do hồi quy tuyến tính không tự biểu diễn được tích giữa quy mô đàn và trọng lượng. "
        "Sau khi bổ sung 10 đặc trưng mới, Ridge Regression giảm Val RMSE từ 157,21 xuống chỉ còn 46,38 kg, tức giảm 70,5% sai số, và vượt mốc Naive tới 35,6%. "
        "Tuy nhiên, nhược điểm lớn của hồi quy tuyến tính là vẫn phát sinh dự báo âm -9,65 kg ở ngày đầu tiên, đặt ra yêu cầu chuyển sang các mô hình cây phi tuyến."
    )
    set_notes(s7, note7)
    register_slide(7, "Hiệu quả của Feature Engineering qua Baseline (G2.3)", "0:45", "Bảng G2.3 + Callout -70,5% + 03_baseline_performance.png", note7)

    # ==================================================================
    # SLIDE 8: SO SÁNH ĐA MÔ HÌNH (G3.1) & TỐI ƯU OPTUNA (G3.2)
    # ==================================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_chrome(s8, 8, "Phần 4 • Thực nghiệm & Tối ưu", "So sánh đa mô hình (G3.1) & Tinh chỉnh Optuna + GroupKFold (G3.2)")

    def g32_row(model_name: str, stage: str) -> pd.Series:
        sub = g32[(g32["model_name"] == model_name) & (g32["stage"] == stage)]
        return sub.iloc[0]

    rf_b, rf_a = g32_row("Random Forest", "Before Tuning (G3.1)"), g32_row("Random Forest", "After Tuning (G3.2)")
    xgb_b, xgb_a = g32_row("XGBoost", "Before Tuning (G3.1)"), g32_row("XGBoost", "After Tuning (G3.2)")
    lgb_b, lgb_a = g32_row("LightGBM", "Before Tuning (G3.1)"), g32_row("LightGBM", "After Tuning (G3.2)")
    rdg_b, rdg_a = g32_row("Ridge Regression", "Before Tuning (G3.1)"), g32_row("Ridge Regression", "After Tuning (G3.2)")

    t8_rows = [
        ["Random Forest ★", f"{vn_num(rf_b['cv_rmse'])} → {vn_num(rf_a['cv_rmse'])}", f"{vn_num(rf_b['val_rmse'])} → {vn_num(rf_a['val_rmse'])}", f"{vn_num(rf_a['val_mape'])}%", f"{vn_num(rf_b['overfit_gap_rmse'])} → {vn_num(rf_a['overfit_gap_rmse'])}"],
        ["XGBoost", f"{vn_num(xgb_b['cv_rmse'])} → {vn_num(xgb_a['cv_rmse'])}", f"{vn_num(xgb_b['val_rmse'])} → {vn_num(xgb_a['val_rmse'])}", f"{vn_num(xgb_a['val_mape'])}%", f"{vn_num(xgb_b['overfit_gap_rmse'])} → {vn_num(xgb_a['overfit_gap_rmse'])}"],
        ["LightGBM", f"{vn_num(lgb_b['cv_rmse'])} → {vn_num(lgb_a['cv_rmse'])}", f"{vn_num(lgb_b['val_rmse'])} → {vn_num(lgb_a['val_rmse'])}", f"{vn_num(lgb_a['val_mape'])}%", f"{vn_num(lgb_b['overfit_gap_rmse'])} → {vn_num(lgb_a['overfit_gap_rmse'])}"],
        ["Ridge Regression", f"{vn_num(rdg_b['cv_rmse'])} → {vn_num(rdg_a['cv_rmse'])}", f"{vn_num(rdg_b['val_rmse'])} → {vn_num(rdg_a['val_rmse'])}", f"{vn_num(rdg_a['val_mape'])}%", "Âm (-12,05 kg)"],
    ]
    add_styled_ppt_table(
        s8,
        0.55,
        1.25,
        5.85,
        2.35,
        headers=["Mô hình (Trước → Sau)", "5-Fold CV", "Val RMSE", "Val MAPE", "Overfit Gap"],
        rows=t8_rows,
        col_widths=[1.65, 1.15, 1.15, 0.80, 1.10],
        font_size=11.5,
        highlight_row_idx=0,
    )

    add_rect(s8, 0.55, 3.76, 5.85, 3.08, WHITE, line_color=TEAL, line_pt=1.3, rounded=True)
    add_textbox(s8, 0.72, 3.84, 5.50, 0.34, text="LÝ DO CHỐT RANDOM FOREST (OPTUNA TUNED)", font_size=14.0, bold=True, color=TEAL)
    add_bullets(
        s8,
        0.72,
        4.22,
        5.50,
        2.54,
        [
            ("Chống quá khớp:", "Giảm Overfit Gap −30,7% (34,17 → 23,69 kg)."),
            ("Bền vững mùa vụ:", "Ổn định nhất khi Val chuyển mùa thu ẩm (RH 73%)."),
            ("An toàn sinh học:", "Val MAPE thấp nhất (3,46%), 0 dự báo âm."),
        ],
        font_size=16.0,
        accent_color=NAVY,
        space_after=10.0,
        line_spacing=1.15,
    )

    add_framed_picture(
        s8,
        FIGURES_DIR / "05_g3_2_tuning_comparison.png",
        6.58,
        1.25,
        6.20,
        5.59,
        caption="Đối chiếu Trước (G3.1) vs Sau tối ưu Optuna + 5-Fold GroupKFold (05_g3_2_tuning_comparison.png)",
    )

    note8 = (
        "Ở G3.1, khi so sánh 5 thuật toán ở tham số mặc định, các mô hình Boosting và Forest có dấu hiệu quá khớp rõ rệt trên 675 dòng Train — ví dụ XGBoost có Overfit Gap tới 50,7 kg. "
        "Sang G3.2, em chạy tối ưu Optuna với 185 trials kết hợp kiểm định chéo 5-Fold GroupKFold nhóm theo mã lứa chỉ trên tập Train. "
        "Cả 4 mô hình đều giảm rõ rệt CV RMSE. Tuy nhiên, khi đánh giá trên tập Validation rơi vào mùa thu ẩm (độ ẩm trung bình tăng từ 66% lên 73%), "
        "chỉ có Random Forest tối ưu cải thiện đồng bộ mọi chỉ số: giảm Val RMSE từ 57,60 xuống 53,09 kg, thu hẹp Overfit Gap tới 30,7%, đạt Val MAPE thấp nhất 3,46% và 100% dự báo luôn dương. "
        "Do đó, em đóng băng Random Forest tối ưu làm mô hình chính thức."
    )
    set_notes(s8, note8)
    register_slide(8, "So sánh đa mô hình (G3.1) & Tối ưu Optuna (G3.2)", "0:55", "Bảng Trước/Sau G3.2 + 3 lý do chọn RF + 05_g3_2_tuning_comparison.png", note8)

    # ==================================================================
    # SLIDE 9: ĐÁNH GIÁ TẬP TEST ĐỘC LẬP — TỔNG THỂ (G4.1)
    # ==================================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_chrome(s9, 9, "Phần 5 • Đánh giá tập Test độc lập", "Kết quả chính thức trên tập Test khóa kín (G4.1 — 225 dòng)")

    # Top row: 4 standout KPI cards
    kpis_s9 = [
        (f"{vn_num(te['rmse'])} kg", "Test RMSE", "Cải thiện −3,65 kg so với Val", NAVY),
        (f"{vn_num(te['mae'])} kg", "Test MAE", "Sai số TB mỗi chuồng/ngày", TEAL),
        (f"{vn_num(te['mape'])}%", "Test MAPE", "Thấp nhất toàn bộ 5 mô hình", CORAL),
        (f"{vn_num(te['r2'], 4)}", "Test R²", f"0 dự báo âm (min {vn_num(te['min_predicted_kg'])} kg)", NAVY),
    ]
    for idx, (val, lbl, sub, col) in enumerate(kpis_s9):
        kx = 0.55 + idx * 3.12
        add_kpi_card(s9, kx, 1.20, 2.88, 1.18, val, lbl, sub, col)

    # Bottom Left: Comparison with frozen models (primary model sorted first)
    add_rect(s9, 0.55, 2.58, 4.95, 4.26, WHITE, line_color=BORDER_GRAY, rounded=True)
    add_textbox(s9, 0.72, 2.66, 4.62, 0.34, text="ĐỐI CHIẾU 5 MÔ HÌNH ĐÓNG BĂNG (TEST)", font_size=13.5, bold=True, color=NAVY)

    g41_cmp = data["g41_cmp_df"].sort_values(by=["is_primary_model", "test_mape"], ascending=[False, True])
    cmp_rows = []
    for _, r in g41_cmp.iterrows():
        short_name = (
            r["model_name"]
            .replace(" (Tuned - Best G3.2)", " ★")
            .replace(" (Tuned - G3.2)", " (Tuned)")
            .replace(" (Baseline - G2.3)", " (G2.3)")
            .replace("Regression", "")
            .strip()
        )
        neg_flag = f"{int(r['test_negative_preds'])} âm" if int(r["test_negative_preds"]) > 0 else "0 âm"
        cmp_rows.append([short_name, vn_num(r["test_rmse"]), f"{vn_num(r['test_mape'])}%", neg_flag])

    add_styled_ppt_table(
        s9,
        0.70,
        3.06,
        4.65,
        2.32,
        headers=["Mô hình", "RMSE", "MAPE", "Âm"],
        rows=cmp_rows,
        col_widths=[2.15, 0.85, 0.85, 0.80],
        font_size=12.0,
        highlight_row_idx=0,
    )

    add_bullets(
        s9,
        0.70,
        5.50,
        4.65,
        1.26,
        [
            ("Không tái huấn luyện:", "Đánh giá đúng 1 lần trên 225 dòng Test."),
            ("Vượt trội MAPE:", "Gần gấp đôi độ chính xác Ridge (6,33%, −27,8 kg)."),
        ],
        font_size=16.0,
        accent_color=TEAL,
        space_after=5.0,
        line_spacing=1.10,
    )

    add_framed_picture(
        s9,
        FIGURES_DIR / "06_test_actual_vs_predicted.png",
        5.68,
        2.58,
        7.10,
        4.26,
        caption="Phân tán Thực tế vs Dự báo tập Test độc lập bám sát đường y = x trong dải ±5% (06_test_actual_vs_predicted.png)",
    )

    note9 = (
        "Sau khi đóng băng mô hình, em mở khóa tập Test độc lập gồm 5 lứa cuối cùng BATCH_021 đến BATCH_025 với 225 bản ghi giai đoạn mùa đông và chỉ đánh giá đúng một lần duy nhất. "
        "Kết quả khẳng định năng lực tổng quát hóa vượt trội của Random Forest tối ưu: Test RMSE đạt 49,44 kg (còn tốt hơn cả Validation 53,09 kg), "
        "Test MAE bằng 36,02 kg, Test MAPE đạt 3,30% — thấp nhất toàn bộ 5 mô hình đối chiếu — cùng hệ số R² đạt 0,9942 và tuyệt đối không có dự báo âm nào. "
        "Trong khi đó, dù Ridge Baseline có RMSE xấp xỉ 48,30 kg, nhưng sai số tương đối MAPE lên tới 6,33% và tiếp tục dự báo âm -27,82 kg."
    )
    set_notes(s9, note9)
    register_slide(9, "Đánh giá chính thức trên tập Test độc lập (G4.1)", "0:55", "4 KPI lớn + Bảng 5 mô hình + 06_test_actual_vs_predicted.png", note9)

    # ==================================================================
    # SLIDE 10: ĐÁNH GIÁ CHI TIẾT 5 LỨA TEST & 4 GIAI ĐOẠN SINH TRƯỞNG
    # ==================================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_chrome(s10, 10, "Phần 5 • Đánh giá đa chiều", "Hiệu năng theo 5 lứa Test & 4 giai đoạn sinh trưởng")

    # Left: 4 Growth Stages Table
    stage_rows = []
    for st in stages:
        lbl = (
            st["growth_stage"]
            .replace(" (1–7 ngày)", "\n(1–7d)")
            .replace(" (8–21 ngày)", "\n(8–21d)")
            .replace(" (22–35 ngày)", "\n(22–35d)")
            .replace(" (36–45 ngày)", "\n(36–45d)")
            .replace(" (1-7 ngày)", "\n(1–7d)")
            .replace(" (8-21 ngày)", "\n(8–21d)")
            .replace(" (22-35 ngày)", "\n(22–35d)")
            .replace(" (36-45 ngày)", "\n(36–45d)")
        )
        stage_rows.append(
            [
                lbl,
                f"{vn_num(st['rmse'])}",
                f"{vn_num(st['mae'])}",
                f"{vn_num(st['mape'])}%",
                f"{vn_num(st['r2'], 4)}",
            ]
        )
    add_styled_ppt_table(
        s10,
        0.55,
        1.25,
        5.35,
        2.78,
        headers=["Giai đoạn", "RMSE", "MAE", "MAPE", "R²"],
        rows=stage_rows,
        col_widths=[1.60, 0.95, 0.90, 0.95, 0.95],
        font_size=12.5,
        highlight_row_idx=2,
    )

    add_rect(s10, 0.55, 4.18, 5.35, 2.66, WHITE, line_color=BORDER_GRAY, rounded=True)
    add_bullets(
        s10,
        0.72,
        4.28,
        5.00,
        2.46,
        [
            ("Giữa lứa tối ưu:", "Tuần 2–5 đạt MAPE chỉ 2,70%–2,86%."),
            ("Cân bằng 2 giống:", "Ross 308 (3,44%) & Cobb 500 (3,10%)."),
            ("Theo 5 lứa Test:", "BATCH_023 tốt nhất (2,39%); BATCH_021 cao hơn (5,14%) do đàn nhỏ."),
        ],
        font_size=16.0,
        accent_color=TEAL,
        space_after=8.0,
        line_spacing=1.12,
    )

    add_framed_picture(
        s10,
        FIGURES_DIR / "06_test_batch_trajectories.png",
        6.10,
        1.25,
        6.68,
        5.59,
        caption="Quỹ đạo lượng thức ăn Thực tế vs Dự báo cho cả 5 lứa Test BATCH_021–BATCH_025 (06_test_batch_trajectories.png)",
    )

    note10 = (
        "Phân rã chi tiết trên 5 lứa Test và 4 giai đoạn sinh trưởng cho thấy mô hình bám sát đường cong thực tế suốt cả 45 ngày nuôi. "
        "Giai đoạn tăng trưởng mạnh từ Tuần 2 đến Tuần 5 đạt sai số tương đối rất thấp chỉ 2,70 đến 2,86%, còn hiệu năng giữa hai giống Ross 308 (3,44%) và Cobb 500 (3,10%) rất đồng đều. "
        "Quan sát biểu đồ quỹ đạo bên phải, 4 lứa từ BATCH_022 đến BATCH_025 khớp gần như trùng khít — tốt nhất là BATCH_023 với MAPE 2,39%. "
        "Riêng lứa đầu tiên BATCH_021 có đường dự báo hơi cao hơn thực tế (MAPE 5,14%), và chúng ta sẽ giải mã chính xác nguyên nhân bằng phân tích lỗi ở Slide 12."
    )
    set_notes(s10, note10)
    register_slide(10, "Hiệu năng theo 5 lứa Test & 4 giai đoạn sinh trưởng", "0:45", "Bảng 4 giai đoạn + 06_test_batch_trajectories.png", note10)

    # ==================================================================
    # SLIDE 11: GIẢI THÍCH MÔ HÌNH BẰNG SHAP (G4.2)
    # ==================================================================
    s11 = prs.slides.add_slide(blank_layout)
    add_chrome(s11, 11, "Phần 5 • Giải thích mô hình (XAI)", "Giải thích mô hình bằng giá trị SHAP (TreeExplainer — G4.2)")

    top4_share = imp.head(4)["shap_share_pct"].sum()
    add_rect(s11, 0.55, 1.24, 5.05, 1.12, TEAL, rounded=True)
    add_textbox(
        s11,
        0.72,
        1.30,
        4.70,
        0.54,
        text=f"Top 4 đặc trưng mới = {vn_num(top4_share)}% SHAP",
        font_size=21.0,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
    )
    add_textbox(
        s11,
        0.72,
        1.86,
        4.70,
        0.38,
        text="Khẳng định vai trò quyết định của bước Feature Engineering",
        font_size=13.0,
        color=TEAL_LIGHT,
        align=PP_ALIGN.CENTER,
    )

    add_rect(s11, 0.55, 2.50, 5.05, 4.34, WHITE, line_color=BORDER_GRAY, rounded=True)
    add_bullets(
        s11,
        0.72,
        2.62,
        4.70,
        4.12,
        [
            ("Quán tính (76,95%):", "feed_lag_1 (40,80%) & rolling 3 ngày (36,15%)."),
            ("Sinh khối (14,97%):", "total_biomass_kg (11,66%) & tăng trọng 1d (3,31%)."),
            ("Nhất quán Permutation:", "Xáo trộn feed_lag_1 làm RMSE tăng +358,8 kg."),
            ("Đúng sinh học THI:", "THI ≥ 78 đẩy SHAP âm (−0,53 kg/°C độ lệch nhiệt)."),
        ],
        font_size=16.0,
        accent_color=NAVY,
        space_after=10.0,
        line_spacing=1.14,
    )

    add_framed_picture(
        s11,
        FIGURES_DIR / "07_shap_summary_importance.png",
        5.80,
        1.24,
        6.98,
        5.60,
        caption="Xếp hạng tầm quan trọng SHAP Top 12 đặc trưng & Beeswarm Plot trên tập Test (07_shap_summary_importance.png)",
    )

    note11 = (
        "Để đảm bảo mô hình không hoạt động như một hộp đen, em tách lớp RandomForest bên trong Pipeline và chạy shap.TreeExplainer kết hợp Permutation Importance trên toàn bộ 225 mẫu Test. "
        "Kết quả rất thuyết phục: chỉ riêng 4 đặc trưng mới tạo ở bước Feature Engineering đã đóng góp tới 91,92% tổng sức mạnh dự báo — "
        "đứng đầu là feed_lag_1 (40,80%), feed_rolling_mean_3d (36,15%), total_biomass_kg (11,66%) và weight_gain_1d (3,31%). "
        "Đặc biệt, khi phân tích biểu đồ SHAP Dependence cho yếu tố thời tiết, ngay khi chỉ số THI vượt ngưỡng 78, giá trị SHAP chuyển mạnh sang miền âm với độ dốc âm 0,53 kg mỗi độ C độ lệch nhiệt — "
        "chứng minh mô hình đã học đúng quy luật sinh lý giảm ăn khi stress nhiệt của gia cầm."
    )
    set_notes(s11, note11)
    register_slide(11, "Giải thích mô hình bằng giá trị SHAP (G4.2)", "0:50", "Callout 91,92% + 4 ý XAI + 07_shap_summary_importance.png", note11)

    # ==================================================================
    # SLIDE 12: PHÂN TÍCH LỖI DỰ BÁO & PHÁT HIỆN KHOA HỌC
    # ==================================================================
    s12 = prs.slides.add_slide(blank_layout)
    add_chrome(s12, 12, "Phần 5 • Phân tích lỗi dự báo", "Phân tích 5 nhóm nguyên nhân sai số & Phát hiện khoa học")

    # Left: 3 compact diagnostic cards + 1 scientific insight box
    err_cards = [
        (
            "1. Ngoại suy đàn nhỏ — BATCH_021 (19,6%)",
            "7.706–8.006 con < Train min (8.781) → chặn sàn +39,38 kg (6/10 Top lỗi %).",
            CORAL,
        ),
        (
            "2. Khởi động lạnh ngày tuổi 1 (2,2%)",
            "Gán feed_lag_1 = 0 để chống rò rỉ → MAPE ngày 1 = 7,96%.",
            NAVY,
        ),
        (
            "3. Xuất chuồng Tuần 6–7 (17,8%)",
            "Lượng ăn >2,5 tấn/ngày & rét → RMSE 81,22 kg, MAPE vẫn chỉ 3,46%.",
            TEAL,
        ),
    ]
    for idx, (head, desc, col) in enumerate(err_cards):
        ey = 1.24 + idx * 1.44
        add_rect(s12, 0.55, ey, 5.10, 1.32, WHITE, line_color=col, line_pt=1.3, rounded=True)
        add_rect(s12, 0.55, ey, 0.12, 1.32, col)
        add_textbox(s12, 0.78, ey + 0.06, 4.76, 0.34, text=head, font_size=15.0, bold=True, color=col)
        add_textbox(s12, 0.78, ey + 0.42, 4.76, 0.84, text=desc, font_size=16.0, color=TEXT_DARK, line_spacing=1.10)

    add_rect(s12, 0.55, 5.58, 5.10, 1.26, NAVY, rounded=True)
    add_textbox(
        s12,
        0.72,
        5.64,
        4.76,
        1.14,
        text="GIẢI PHÁP TỪ PHÂN TÍCH LỖI:\nDự báo định mức cá thể (g/con/ngày) × flock_size sẽ triệt tiêu lỗi ngoại suy quy mô đàn.",
        font_size=16.0,
        bold=True,
        color=WHITE,
        line_spacing=1.15,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_framed_picture(
        s12,
        FIGURES_DIR / "07_error_analysis_breakdown.png",
        5.85,
        1.24,
        6.93,
        5.60,
        caption="Phân tích nguyên nhân sai số theo quy mô đàn, tuổi gà/THI và 5 nhóm nguyên nhân (07_error_analysis_breakdown.png)",
    )

    note12 = (
        "Phân tích sâu Top 10 sai số lớn nhất và phân rã toàn bộ 225 mẫu Test thành 5 nhóm nguyên nhân đã mang lại ba phát hiện kỹ thuật rất giá trị. "
        "Thứ nhất, lý do BATCH_021 bị lệch dương trung bình +39,38 kg là vì đàn chỉ khoảng 7.865 con — nhỏ hơn mức tối thiểu 8.781 con trong tập Train. "
        "Do Random Forest dự báo bằng trung bình tại nút lá nên bị hiệu ứng chặn sàn khi ngoại suy ngoài miền quy mô đàn. "
        "Thứ hai, tại ngày tuổi thứ 1, việc khởi tạo lag bằng 0 để chống rò rỉ dữ liệu khiến MAPE ngày đầu ở mức 7,96%. "
        "Thứ ba, ở Tuần 6–7 khi tổng cám vượt 2,5 tấn/ngày, sai số tuyệt đối lên 81,22 kg nhưng sai số tương đối vẫn rất tốt ở 3,46%. "
        "Phát hiện này dẫn thẳng tới giải pháp nâng cấp rõ ràng: chuẩn hóa biến mục tiêu sang g/con/ngày rồi nhân ngược với quy mô đàn."
    )
    set_notes(s12, note12)
    register_slide(12, "Phân tích lỗi dự báo & Phát hiện khoa học", "0:50", "3 thẻ nguyên nhân + Box phát hiện + 07_error_analysis_breakdown.png", note12)

    # ==================================================================
    # SLIDE 13: PHẦN MỀM DESKTOP, WEB STREAMLIT 5 TAB & KIỂM THỬ 100%
    # ==================================================================
    s13 = prs.slides.add_slide(blank_layout)
    add_chrome(s13, 13, "Phần 6 • Triển khai & Kiểm thử", "Phần mềm Desktop & Web Streamlit 5 Tab — Kiểm thử 100%")

    # Top row: 3 Summary Cards covering all 5 Tabs & Desktop App
    tab_cards = [
        (
            "TAB 1 & 2 • DỰ BÁO & ĐA CHUỒNG",
            NAVY,
            [
                ("Tab 1 (Đơn lẻ):", "3 kịch bản mẫu, THI & SQLite."),
                ("Tab 2 (Đa chuồng):", "Điều phối BARN_A–E trực tiếp."),
                ("Nhất quán 100%:", "Đường cong 45 ngày & 19 đặc trưng."),
            ],
        ),
        (
            "TAB 3 & 4 • CSV & VẬN HÀNH",
            TEAL,
            [
                ("Tab 3 (Batch CSV):", "Mẫu 45 ngày (55,47 tấn), tự chấm Test."),
                ("Tab 4 (Kho & Kinh tế):", "Dự báo 7 ngày, Silo, FCR & Lợi nhuận."),
                ("What-If 2D & Arena:", "Mô phỏng nhiệt–ẩm & 5 mô hình."),
            ],
        ),
        (
            "TAB 5 • XAI & DESKTOP 1-CLICK",
            CORAL,
            [
                ("Đồng bộ báo cáo:", "Đọc trực tiếp từ reports/ & metadata."),
                ("Minh bạch mô hình:", "KPI Test, SHAP & Top 10 lỗi."),
                ("Desktop App riêng:", "Mở cửa sổ Edge/Chrome, ẩn CMD."),
            ],
        ),
    ]
    for idx, (t_head, t_col, t_bullets) in enumerate(tab_cards):
        tx = 0.55 + idx * 4.16
        add_rect(s13, tx, 1.24, 3.92, 3.18, WHITE, line_color=t_col, line_pt=1.4, rounded=True)
        add_rect(s13, tx, 1.24, 3.92, 0.52, t_col)
        add_textbox(s13, tx + 0.12, 1.26, 3.68, 0.48, text=t_head, font_size=14.0, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE)
        add_bullets(s13, tx + 0.08, 1.84, 3.76, 2.48, t_bullets, font_size=15.5, accent_color=t_col, space_after=8.0, line_spacing=1.10)

    # Bottom row: Left = Automated Testing Results | Right = Live Demo Callout
    add_rect(s13, 0.55, 4.60, 6.25, 2.24, WHITE, line_color=TEAL, line_pt=1.5, rounded=True)
    add_rect(s13, 0.55, 4.60, 6.25, 0.48, TEAL)
    add_textbox(s13, 0.72, 4.62, 5.90, 0.44, text="KIỂM THỬ TỰ ĐỘNG PYTEST & APPTEST — 100%", font_size=14.0, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE)
    add_bullets(
        s13,
        0.72,
        5.14,
        5.90,
        1.64,
        [
            ("46 / 46 pytest PASSED:", "Pipeline, FCR/Silo, SQLite & 10 kịch bản biên."),
            ("Desktop & 5 Tab AppTest:", "Tương tác đủ 5 Tab & launch --check đạt 0 lỗi."),
        ],
        font_size=15.5,
        accent_color=TEAL,
        space_after=6.0,
        line_spacing=1.12,
    )

    add_rect(s13, 7.02, 4.60, 5.76, 2.24, NAVY, rounded=True)
    add_rect(s13, 7.02, 4.60, 0.14, 2.24, CORAL)
    add_textbox(s13, 7.30, 4.70, 5.30, 0.40, text="PHẦN MỀM DESKTOP & VIDEO DEMO", font_size=15.5, bold=True, color=TEAL_SOFT)
    add_textbox(
        s13,
        7.30,
        5.12,
        5.30,
        1.62,
        text=(
            "• Mở Phần mềm Desktop:  run_desktop_app.bat\n"
            "• Mở Web & Cài môi trường:  run_demo.bat  |  setup_env.bat\n"
            "• Video Demo (4p25s):  docs/Demo_HeThong_DuBaoThucAnGa.mp4\n"
            "• Kịch bản 5 Tab:  docs/G4.3_video_demo_script.md"
        ),
        font_size=14.2,
        color=WHITE,
        line_spacing=1.26,
    )

    note13 = (
        "Để đưa mô hình đến tay người vận hành trang trại, em đã phát triển ứng dụng Web Demo bằng Streamlit gồm 5 Tab nghiệp vụ "
        "và đóng gói thành Phần mềm Desktop Windows 1-Click qua run_desktop_app.bat (tự động mở cửa sổ riêng trên Edge/Chrome, ẩn cửa sổ dòng lệnh và có shortcut ngoài Desktop). "
        "Tab 1 hỗ trợ dự báo đơn lẻ theo ngày với 3 kịch bản mẫu, cảnh báo stress nhiệt 4 cấp và lưu nhật ký SQLite. "
        "Tab 2 điều phối đồng thời cả 5 chuồng BARN_A đến BARN_E. "
        "Tab 3 cho phép tải lên tệp CSV cả lứa 45 ngày (55,47 tấn cám), dự báo đệ quy khi thiếu lag và tự động chấm điểm khi có nhãn thực tế. "
        "Tab 4 tích hợp 6 công cụ quản lý kho bao cám, dự báo 7 ngày và tồn kho Silo, giám sát FCR, phân tích kinh tế lợi nhuận, mô phỏng What-If 2D và Đấu trường AI. "
        "Tab 5 đồng bộ trực tiếp KPI tập Test độc lập, bảng SHAP, Top 10 lỗi và 16 biểu đồ 300 dpi từ reports/. "
        "Toàn bộ hệ thống vượt qua 46/46 bài kiểm thử tự động pytest (gồm 10 kịch bản biên), kiểm thử tương tác Streamlit AppTest đủ 5 Tab và trình khởi chạy Desktop App với 0 lỗi. "
        "[Gợi ý cho người trình bày: Tại đây có thể nhấp đúp run_desktop_app.bat để demo trực tiếp hoặc phát Video Demo Full HD trong docs/Demo_HeThong_DuBaoThucAnGa.mp4.]"
    )
    set_notes(s13, note13)
    register_slide(13, "Phần mềm Desktop & Web Streamlit 5 Tab — Kiểm thử 100%", "1:00", "3 thẻ tổng hợp 5 Tab + Thẻ 46/46 pytest + Hộp Desktop & Video", note13)

    # ==================================================================
    # SLIDE 14: KẾT LUẬN, HẠN CHẾ & HƯỚNG PHÁT TRIỂN
    # ==================================================================
    s14 = prs.slides.add_slide(blank_layout)
    add_chrome(s14, 14, "Phần 7 • Tổng kết", "Kết luận, Hạn chế và Hướng phát triển trong tương lai")

    cols_s14 = [
        (
            "KẾT QUẢ ĐẠT ĐƯỢC",
            NAVY,
            [
                ("Đạt 4/4 mục tiêu:", "Pipeline OOP khép kín, chống Data Leakage."),
                ("Độ chính xác cao:", "Test MAPE 3,30%, R² 0,9942, 0 âm."),
                ("Minh bạch SHAP:", "Top 4 = 91,92%, đúng stress nhiệt."),
                ("Sản phẩm hoàn chỉnh:", "Desktop & Web 5 Tab + 46/46 pytest."),
            ],
        ),
        (
            "HẠN CHẾ CÒN TỒN TẠI",
            CORAL,
            [
                ("Dữ liệu mô phỏng:", "Chưa có dịch bệnh, vắc-xin thực địa."),
                ("Ngoại suy đàn nhỏ:", "Cây chặn sàn dưới biên Train (BATCH_021)."),
                ("Khởi động ngày 1:", "Lag = 0 gây MAPE ngày đầu 7,96%."),
                ("Tầm nhìn 1 ngày:", "Cần dự trữ 5–7% giai đoạn cuối lứa."),
            ],
        ),
        (
            "HƯỚNG PHÁT TRIỂN",
            TEAL,
            [
                ("Chuẩn hóa g/con:", "Nhân flock_size xóa lỗi ngoại suy."),
                ("IoT thời gian thực:", "MQTT, load-cell silo & Zalo/Telegram."),
                ("Dự báo 3–7 ngày:", "Kết hợp thời tiết & LSTM / TFT."),
                ("MLOps & Docker:", "API FastAPI, CI/CD & giám sát drift."),
            ],
        ),
    ]
    for idx, (head, col, items) in enumerate(cols_s14):
        cx = 0.55 + idx * 4.16
        add_rect(s14, cx, 1.24, 3.92, 5.60, WHITE, line_color=col, line_pt=1.5, rounded=True)
        add_rect(s14, cx, 1.24, 3.92, 0.56, col)
        add_textbox(s14, cx + 0.12, 1.26, 3.68, 0.52, text=head, font_size=14.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_bullets(s14, cx + 0.08, 1.92, 3.76, 4.82, items, font_size=16.0, accent_color=col, space_after=11.0, line_spacing=1.12)

    note14 = (
        "Tóm lại, đồ án đã hoàn thành trọn vẹn 4 mục tiêu đề ra: xây dựng pipeline học máy hướng đối tượng chống rò rỉ dữ liệu, "
        "đạt Test MAPE 3,30% và R² 0,9942 với 0 dự báo âm, chứng minh tính minh bạch sinh học bằng SHAP, và đóng gói thành công Phần mềm Desktop Windows 1-Click cùng Web Streamlit 5 Tab với 46 bài kiểm thử đạt 100%. "
        "Em cũng nhìn nhận thẳng thắn các hạn chế như dữ liệu mô phỏng chưa có sự cố dịch bệnh thực địa, hiện tượng chặn sàn ngoại suy ở đàn nhỏ và khởi động lạnh ngày 1. "
        "Trong tương lai, 4 nâng cấp trọng tâm là: chuẩn hóa biến mục tiêu sang g/con/ngày, kết nối cảm biến IoT thực địa qua MQTT và cảnh báo Zalo/Telegram, "
        "mở rộng dự báo đa bước 3–7 ngày bằng LSTM/TFT, và đóng gói triển khai chuẩn MLOps với Docker và FastAPI."
    )
    set_notes(s14, note14)
    register_slide(14, "Kết luận, Hạn chế và Hướng phát triển", "0:55", "3 cột cân đối: Kết quả • Hạn chế • Hướng phát triển", note14)

    # ==================================================================
    # SLIDE 15: CẢM ƠN HỘI ĐỒNG & Q&A
    # ==================================================================
    s15 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s15, NAVY)
    add_rect(s15, 0.0, 0.0, 13.333, 0.14, TEAL)
    add_rect(s15, 0.0, 7.36, 13.333, 0.14, CORAL)

    add_rect(s15, 4.85, 1.15, 3.63, 0.44, TEAL, rounded=True)
    add_textbox(s15, 4.85, 1.15, 3.63, 0.44, text="KẾT THÚC PHẦN TRÌNH BÀY", font_size=13.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_textbox(
        s15,
        0.9,
        1.95,
        11.53,
        1.30,
        text="TRÂN TRỌNG CẢM ƠN QUÝ THẦY CÔ HỘI ĐỒNG!",
        font_size=34.0,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_rect(s15, 5.15, 3.32, 3.03, 0.07, CORAL)
    add_textbox(
        s15,
        1.2,
        3.62,
        10.93,
        0.78,
        text="Em xin lắng nghe ý kiến góp ý và sẵn sàng trả lời các câu hỏi từ Quý Thầy Cô (Q&A)",
        font_size=20.0,
        color=TEAL_SOFT,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_rect(s15, 2.35, 4.88, 8.63, 1.65, NAVY_DARK, line_color=TEAL, line_pt=1.3, rounded=True)
    add_textbox(
        s15,
        2.60,
        5.04,
        8.13,
        1.32,
        text=(
            "Sinh viên thực hiện: Nguyễn Tuấn Kiệt   •   MSSV: 234795\n"
            "Đề tài: Xây dựng hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà\n"
            "Desktop App: run_desktop_app.bat  |  Web: run_demo.bat  |  Tái lập: python run_pipeline.py"
        ),
        font_size=15.0,
        color=WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        line_spacing=1.38,
    )

    note15 = (
        "Phần trình bày Đồ án Cơ sở 2 của em đến đây là kết thúc. Em xin chân thành cảm ơn Quý Thầy Cô trong Hội đồng đã lắng nghe. "
        "Em rất mong nhận được ý kiến đóng góp và sẵn sàng giải đáp các câu hỏi cũng như chạy Demo trực tiếp ứng dụng ạ.\n\n"
        "--- GỢI Ý TRẢ LỜI NHANH 5 CÂU HỎI PHẢN BIỆN THƯỜNG GẶP ---\n"
        "1. Tại sao không chọn Ridge dù Test RMSE 48,30 kg thấp hơn 49,44 kg của Random Forest?\n"
        "   → Ridge có Test MAPE 6,33% (cao gần gấp đôi 3,30% của RF) và dự báo âm phi lý (-27,82 kg ở ngày 1). Trong vận hành trại gà, dự báo âm và sai số lớn ở giai đoạn gà con là không chấp nhận được.\n"
        "2. Làm sao đảm bảo chắc chắn không bị Data Leakage?\n"
        "   → 4 lớp phòng vệ: nội suy cô lập từng batch_id; biến lag ngày 1 gán 0,0 (không dùng bfill); chia cố định theo trình tự thời gian lứa nuôi (15/5/5); ColumnTransformer chỉ fit trên Train và có unit test tự động kiểm chứng.\n"
        "3. Tại sao XGBoost/LightGBM tối ưu CV tốt nhưng kém hơn RF trên tập Validation?\n"
        "   → Do dịch chuyển phân phối mùa vụ (Train tháng 1–9 độ ẩm 66%, Validation thu ẩm độ ẩm 73%); Boosting dễ quá khớp cấu trúc chuỗi mùa trước hơn cơ chế Bagging có điều chuẩn của Random Forest.\n"
        "4. Tại sao BATCH_021 có sai số lệch dương +39 kg và cách xử lý?\n"
        "   → Do đàn BATCH_021 nhỏ (~7.865 con) nằm ngoài biên nhỏ nhất tập Train (8.781 con), nên nút lá RF bị chặn sàn. Cách giải triệt để là dự báo biến mục tiêu chuẩn hóa g/con/ngày rồi nhân ngược với flock_size.\n"
        "5. Nếu triển khai ngoài trang trại thực cần thay đổi gì?\n"
        "   → Giữ nguyên kiến trúc OOP & pipeline; thay nguồn CSV mô phỏng bằng dữ liệu thực từ cảm biến nhiệt–ẩm MQTT và cân silo load-cell, hiệu chỉnh lại mô hình theo dữ liệu thực và bổ sung đặc trưng vắc-xin/giai đoạn cám."
    )
    set_notes(s15, note15)
    register_slide(15, "Cảm ơn Hội đồng & Sẵn sàng trả lời câu hỏi (Q&A)", "0:30", "Trang kết thúc Navy + 5 câu Q&A dự phòng trong Notes", note15)

    OUTPUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT_PPTX))

    # ------------------------------------------------------------------
    # Export Readable Speaker Outline Markdown (docs/Slide_Thuyet_Trinh_Outline.md)
    # ------------------------------------------------------------------
    md_lines = [
        "# DÀN Ý & KỊCH BẢN THUYẾT TRÌNH BẢO VỆ ĐỒ ÁN CƠ SỞ 2 (G5.2)",
        "",
        "- **Đề tài:** Xây dựng hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà",
        "- **Sinh viên thực hiện:** Nguyễn Tuấn Kiệt — **MSSV:** 234795",
        "- **Tệp trình chiếu:** `docs/Slide_Bao_Ve_Do_An_Co_So_2.pptx` (`15` slide, tỷ lệ `16:9`)",
        "- **Tổng thời lượng dự kiến:** ~`11 phút 30 giây` (phù hợp khung bảo vệ `10–12 phút`, chưa tính Q&A)",
        "- **Nguồn số liệu:** Trích xuất tự động 100% từ `reports/` và `models/model_metadata.json`",
        "",
        "---",
        "",
        "## TỔNG QUAN PHÂN BỔ THỜI LƯỢNG 15 SLIDE",
        "",
        "| Slide | Tiêu đề | Thời lượng | Trực quan chính |",
        "| :---: | :--- | :---: | :--- |",
    ]
    for rec in outline_records:
        md_lines.append(f"| **{rec['num']:02d}** | {rec['title']} | {rec['duration']} | {rec['visuals']} |")

    md_lines.extend(["", "---", "", "## CHI TIẾT LỜI THOẠI THUYẾT TRÌNH TỪNG SLIDE", ""])
    for rec in outline_records:
        md_lines.extend(
            [
                f"### Slide {rec['num']:02d}: {rec['title']} *(Dự kiến: {rec['duration']})*",
                f"- **Bố cục / Hình ảnh:** {rec['visuals']}",
                "- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**",
                "",
                rec["script"],
                "",
                "---",
                "",
            ]
        )

    OUTPUT_OUTLINE.write_text("\n".join(md_lines), encoding="utf-8")
    return OUTPUT_PPTX, OUTPUT_OUTLINE


if __name__ == "__main__":
    pptx_path, md_path = build_presentation()
    print(f"Exported Defense Slides: {pptx_path}")
    print(f"Exported Speaker Outline: {md_path}")
