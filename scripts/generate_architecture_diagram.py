"""Generate high-resolution (300 dpi) OOP System Architecture & End-to-End Pipeline diagram.

Outputs:
    reports/figures/03_system_architecture.png
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "reports" / "figures" / "03_system_architecture.png"


def draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    header_h: float,
    header_color: str,
    title: str,
    subtitle: str,
    bullets: list[str],
    border_color: str | None = None,
    body_bg: str = "#FFFFFF",
    bullet_fontsize: float = 8.4,
) -> None:
    """Draw a rounded card with colored header strip and crisp bullet list."""
    edge = border_color or header_color

    # Subtle drop shadow
    shadow = FancyBboxPatch(
        (x + 0.35, y - 0.35),
        w,
        h,
        boxstyle="round,pad=0.15,rounding_size=0.9",
        facecolor="#CBD5E1",
        edgecolor="none",
        alpha=0.45,
        zorder=1,
    )
    ax.add_patch(shadow)

    # Outer card container
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.15,rounding_size=0.9",
        facecolor=body_bg,
        edgecolor=edge,
        linewidth=1.5,
        zorder=2,
    )
    ax.add_patch(card)

    # Colored header strip
    header_y = y + h - header_h
    header = FancyBboxPatch(
        (x + 0.08, header_y),
        w - 0.16,
        header_h - 0.06,
        boxstyle="round,pad=0.08,rounding_size=0.75",
        facecolor=header_color,
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(header)

    # Square off bottom edge of header nicely
    rect_cover = FancyBboxPatch(
        (x + 0.08, header_y),
        w - 0.16,
        header_h * 0.35,
        boxstyle="square,pad=0.0",
        facecolor=header_color,
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(rect_cover)

    # Title & subtitle inside header
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx,
            header_y + header_h * 0.66,
            title,
            ha="center",
            va="center",
            fontsize=9.6,
            fontweight="bold",
            color="#FFFFFF",
            zorder=4,
        )
        ax.text(
            cx,
            header_y + header_h * 0.27,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.1,
            style="italic",
            color="#E2E8F0",
            zorder=4,
        )
    else:
        ax.text(
            cx,
            header_y + header_h * 0.50,
            title,
            ha="center",
            va="center",
            fontsize=9.8,
            fontweight="bold",
            color="#FFFFFF",
            zorder=4,
        )

    # Bullet text inside body
    body_top = header_y - 1.15
    body_bottom = y + 0.9
    n = len(bullets)
    step = (body_top - body_bottom) / max(n, 1)
    for idx, line in enumerate(bullets):
        ty = body_top - idx * step
        ax.text(
            x + 0.85,
            ty,
            line,
            ha="left",
            va="top",
            fontsize=bullet_fontsize,
            color="#1E293B",
            zorder=4,
        )


def draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#334155",
    linestyle: str = "-",
    lw: float = 1.9,
    rad: float = 0.0,
) -> None:
    """Draw a sleek arrow patch between two points."""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        color=color,
        linestyle=linestyle,
        linewidth=lw,
        connectionstyle=f"arc3,rad={rad}",
        zorder=5,
    )
    ax.add_patch(arrow)


def draw_badge(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    bg: str = "#FFFFFF",
    edge: str = "#94A3B8",
    color: str = "#1E293B",
    fontsize: float = 7.7,
) -> None:
    """Draw a compact pill label on an arrow."""
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        bbox=dict(
            boxstyle="round,pad=0.28,rounding_size=0.4",
            facecolor=bg,
            edgecolor=edge,
            linewidth=0.9,
        ),
        zorder=6,
    )


def build_diagram() -> Path:
    """Create and save the 300 dpi system architecture diagram."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]

    fig, ax = plt.subplots(figsize=(16, 9.6), dpi=300)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    # ------------------------------------------------------------------
    # Title Header
    # ------------------------------------------------------------------
    ax.text(
        50,
        61.6,
        "KIẾN TRÚC HỆ THỐNG HƯỚNG ĐỐI TƯỢNG (OOP) & PIPELINE DỮ LIỆU END-TO-END",
        ha="center",
        va="center",
        fontsize=15.0,
        fontweight="bold",
        color="#1B365D",
    )
    ax.text(
        50,
        59.1,
        "Hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà — Chống rò rỉ dữ liệu & Nhất quán Train–Serving",
        ha="center",
        va="center",
        fontsize=10.2,
        color="#475569",
    )

    # ------------------------------------------------------------------
    # Top Shared Configuration & Orchestration Bar
    # ------------------------------------------------------------------
    top_bar = FancyBboxPatch(
        (2.2, 52.0),
        95.6,
        5.0,
        boxstyle="round,pad=0.12,rounding_size=0.7",
        facecolor="#EBF1F8",
        edgecolor="#1B365D",
        linewidth=1.3,
        zorder=2,
    )
    ax.add_patch(top_bar)

    ax.text(
        4.0,
        55.25,
        "Lớp Cấu hình tập trung: ProjectConfig (src/config.py)",
        ha="left",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color="#1B365D",
        zorder=3,
    )
    ax.text(
        4.0,
        53.25,
        "Đường dẫn chuẩn | 19 đặc trưng đầu vào | Ngưỡng vật lý (physical_bounds) | Thang cảnh báo 4 cấp THI",
        ha="left",
        va="center",
        fontsize=8.2,
        color="#334155",
        zorder=3,
    )

    # Vertical divider inside top bar
    ax.plot([57.5, 57.5], [52.6, 56.4], color="#94A3B8", linewidth=1.1, linestyle="--", zorder=3)

    ax.text(
        59.2,
        55.25,
        "Điều phối & Kiểm thử tự động: run_pipeline.py | tests/",
        ha="left",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color="#0F766E",
        zorder=3,
    )
    ax.text(
        59.2,
        53.25,
        "Tái lập 1 lệnh (G2.1 → G4.2) | 33/33 pytest PASSED (100%) gồm 10 kịch bản biên",
        ha="left",
        va="center",
        fontsize=8.2,
        color="#334155",
        zorder=3,
    )

    # Subtle group frame for Row 1 (Offline Training & Evaluation Pipeline)
    row1_bg = FancyBboxPatch(
        (1.4, 28.0),
        97.2,
        22.6,
        boxstyle="round,pad=0.1,rounding_size=1.0",
        facecolor="#F1F5F9",
        edgecolor="#CBD5E1",
        linewidth=1.0,
        linestyle="--",
        zorder=0,
    )
    ax.add_patch(row1_bg)
    ax.text(
        2.5,
        49.65,
        "LUỒNG HUẤN LUYỆN, TỐI ƯU & ĐÁNH GIÁ NGOẠI TUYẾN (OFFLINE ML PIPELINE)",
        ha="left",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#475569",
    )

    # ------------------------------------------------------------------
    # Row 1: 4 Pipeline Cards (Left -> Right) with generous 4.4-unit gaps
    # ------------------------------------------------------------------
    card_y = 29.1
    card_h = 19.3
    hdr_h = 4.5
    card_w = 20.4
    xs = [2.2, 27.1, 52.0, 76.9]

    draw_card(
        ax,
        xs[0],
        card_y,
        card_w,
        card_h,
        hdr_h,
        "#1B365D",
        "1. Dữ liệu & EDA (G2.1)",
        "PoultryDataGenerator (data_generator.py)",
        [
            "• 25 lứa × 45 ngày = 1.125 dòng",
            "• 5 chuồng (BARN_A–E), 2 giống:",
            "  Ross 308 (13 lứa), Cobb 500 (12 lứa)",
            "• Sinh trưởng Gompertz + Stress THI",
            "• Tích hợp 2,49% missing & 11 outlier",
            "• Xuất: data/raw/poultry_feed_raw.csv",
        ],
        bullet_fontsize=8.0,
    )

    draw_card(
        ax,
        xs[1],
        card_y,
        card_w,
        card_h,
        hdr_h,
        "#2A9D8F",
        "2. Tiền xử lý & FE (G2.2–G2.3)",
        "FeedDataProcessor (data_processor.py)",
        [
            "• Làm sạch 2 tầng: Vật lý + IQR tuổi",
            "• Nội suy cô lập batch_id (0 missing)",
            "• Tạo 10 đặc trưng mới (THI, sinh khối,",
            "  lag 1d, rolling 3d; ngày 1 = 0,0)",
            "• Chia cố định: 15 Train / 5 Val / 5 Test",
            "• ColumnTransformer chỉ fit trên Train",
        ],
        bullet_fontsize=8.0,
    )

    draw_card(
        ax,
        xs[2],
        card_y,
        card_w,
        card_h,
        hdr_h,
        "#1D4ED8",
        "3. Huấn luyện & Tối ưu (G3.1–G3.2)",
        "ModelTrainer (model_trainer.py)",
        [
            "• Benchmark Baseline & 5 mô hình",
            "• Đóng gói Pipeline(Preproc + Model)",
            "• Optuna (TPE) + 5-Fold GroupKFold",
            "  (185 trials, nhóm theo batch_id)",
            "• Giảm Overfit Gap -30,7% (34,2→23,7)",
            "• Chốt: Random Forest (Optuna Tuned)",
        ],
        bullet_fontsize=8.0,
    )

    draw_card(
        ax,
        xs[3],
        card_y,
        card_w,
        card_h,
        hdr_h,
        "#6D28D9",
        "4. Test độc lập & XAI (G4.1–G4.2)",
        "RegressionEvaluator (evaluator.py)",
        [
            "• Mở khóa 5 lứa Test (225 dòng đông)",
            "• RMSE = 49,44 kg | MAE = 36,02 kg",
            "• MAPE = 3,30% | R² = 0,9942 | 0 âm",
            "• SHAP TreeExplainer: Top 4 = 91,92%",
            "• Phân nhóm 5 nguyên nhân lỗi dự báo",
            "• Xuất 16 biểu đồ 300 dpi & báo cáo",
        ],
        bullet_fontsize=8.0,
    )

    # Arrows between Row 1 cards (clean 2-line badges fit strictly inside 4.5-unit gaps)
    arrow_y1 = card_y + (card_h - hdr_h) / 2.0 + 0.6
    draw_arrow(ax, (xs[0] + card_w + 0.25, arrow_y1), (xs[1] - 0.25, arrow_y1), color="#1B365D")
    draw_badge(ax, (xs[0] + card_w + xs[1]) / 2.0, arrow_y1 + 2.9, "Raw\nCSV", bg="#EEF2F7", edge="#1B365D", color="#1B365D", fontsize=7.1)

    draw_arrow(ax, (xs[1] + card_w + 0.25, arrow_y1), (xs[2] - 0.25, arrow_y1), color="#2A9D8F")
    draw_badge(ax, (xs[1] + card_w + xs[2]) / 2.0, arrow_y1 + 2.9, "19 đặc\ntrưng", bg="#ECFDF5", edge="#2A9D8F", color="#0F766E", fontsize=7.1)

    draw_arrow(ax, (xs[2] + card_w + 0.25, arrow_y1), (xs[3] - 0.25, arrow_y1), color="#1D4ED8")
    draw_badge(ax, (xs[2] + card_w + xs[3]) / 2.0, arrow_y1 + 2.9, "Best\nPipeline", bg="#EFF6FF", edge="#1D4ED8", color="#1D4ED8", fontsize=7.1)

    # ------------------------------------------------------------------
    # Subtle group frame for Row 2 (Artifact Store & Online Serving)
    # ------------------------------------------------------------------
    row2_bg = FancyBboxPatch(
        (1.4, 1.4),
        97.2,
        20.8,
        boxstyle="round,pad=0.1,rounding_size=1.0",
        facecolor="#FFFDF9",
        edgecolor="#CBD5E1",
        linewidth=1.0,
        linestyle="--",
        zorder=0,
    )
    ax.add_patch(row2_bg)
    ax.text(
        2.5,
        21.25,
        "LUỒNG LƯU TRỮ, SUY LUẬN & WEB DEMO (ONLINE SERVING)",
        ha="left",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#475569",
    )

    # ------------------------------------------------------------------
    # Row 2: 3 Cards arranged Right -> Left (Planar S-flow, generous 5.7-unit gaps)
    #   Left:   Web Demo Streamlit (x=2.2 .. 29.4, w=27.2)
    #   Center: FeedPredictor       (x=35.4 .. 64.6, w=29.2)
    #   Right:  Artifact Store      (x=70.6 .. 97.8, w=27.2)
    # ------------------------------------------------------------------
    r2_y = 4.3
    r2_h = 15.6
    r2_hdr = 4.1

    draw_card(
        ax,
        2.2,
        r2_y,
        27.2,
        r2_h,
        r2_hdr,
        "#E76F51",
        "6. Ứng dụng Web Demo (G3.3 & G4.3)",
        "Streamlit App (app/streamlit_app.py)",
        [
            "• Tab 1: Dự báo đơn lẻ, 3 kịch bản & THI",
            "• Tab 2: Upload CSV dự báo cả lứa 45 ngày",
            "• Tab 3: KPI Test, SHAP, Top lỗi & 16 biểu đồ",
            "• Đóng gói nhanh: setup_env.bat & run_demo.bat",
            "• Kiểm thử AppTest: 0 lỗi, 0 ngoại lệ",
        ],
        bullet_fontsize=8.1,
    )

    draw_card(
        ax,
        35.4,
        r2_y,
        29.2,
        r2_h,
        r2_hdr,
        "#0F766E",
        "5. Suy luận — Train–Serving Consistency",
        "FeedPredictor (src/predictor.py)",
        [
            "• Tải nguyên bản best_feed_model.joblib",
            "• Tái sử dụng FeedDataProcessor.engineer_features()",
            "• Kiểm tra biên vật lý & phân loại 4 cấp THI",
            "• Hỗ trợ predict_single() & predict_batch()",
            "• Dự báo đệ quy tự động khi CSV thiếu cột lag",
        ],
        bullet_fontsize=8.1,
    )

    draw_card(
        ax,
        70.6,
        r2_y,
        27.2,
        r2_h,
        r2_hdr,
        "#B45309",
        "Kho Lưu trữ Mô hình & Báo cáo",
        "models/  &  reports/",
        [
            "• models/best_feed_model.joblib (Pipeline)",
            "• models/model_metadata.json (19 đặc trưng)",
            "• reports/data_split_info.json (chia tập cố định)",
            "• reports/g4_1_*.json, g4_2_*.csv (SHAP & lỗi)",
            "• reports/figures/*.png (16 biểu đồ 300 dpi)",
        ],
        bullet_fontsize=8.1,
    )

    # ------------------------------------------------------------------
    # Clean Planar Arrows connecting Row 1 <-> Row 2 (Zero Crossings / Zero Collisions)
    # ------------------------------------------------------------------
    # 1. Card 2 (FeedDataProcessor) -> FeedPredictor (straight vertical at x=43.8, clear of row2 label!)
    draw_arrow(ax, (43.8, card_y - 0.15), (43.8, r2_y + r2_h + 0.2), color="#0F766E", lw=2.0)
    draw_badge(
        ax,
        43.8,
        25.1,
        "Tái sử dụng engineer_features() — Nhất quán 19/19 đặc trưng",
        bg="#ECFDF5",
        edge="#0F766E",
        color="#0F766E",
        fontsize=7.6,
    )

    # 2. Card 3 (ModelTrainer) -> Artifact Store (clean orthogonal bend)
    ax.plot([66.0, 66.0, 74.5], [card_y - 0.15, 25.1, 25.1], color="#B45309", lw=1.9, zorder=5)
    draw_arrow(ax, (74.5, 25.1), (74.5, r2_y + r2_h + 0.2), color="#B45309", lw=1.9)
    draw_badge(
        ax,
        70.2,
        25.1,
        "Lưu .joblib & metadata",
        bg="#FFFBEB",
        edge="#B45309",
        color="#92400E",
        fontsize=7.4,
    )

    # 3. Card 4 (RegressionEvaluator) -> Artifact Store (straight vertical at x=87.5)
    draw_arrow(ax, (87.5, card_y - 0.15), (87.5, r2_y + r2_h + 0.2), color="#6D28D9", lw=1.9)
    draw_badge(
        ax,
        87.5,
        25.1,
        "Xuất báo cáo & 16 biểu đồ",
        bg="#F5F3FF",
        edge="#6D28D9",
        color="#5B21B6",
        fontsize=7.4,
    )

    # 4. Artifact Store -> FeedPredictor (horizontal left inside 6.0-unit gap)
    mid_r2_y = r2_y + (r2_h - r2_hdr) / 2.0 + 0.4
    draw_arrow(ax, (70.35, mid_r2_y), (64.85, mid_r2_y), color="#B45309", lw=2.0)
    draw_badge(
        ax,
        67.6,
        mid_r2_y + 2.8,
        "Tải\nPipeline",
        bg="#FFFBEB",
        edge="#B45309",
        color="#92400E",
        fontsize=7.2,
    )

    # 5. FeedPredictor -> Web Demo Streamlit (horizontal left inside 6.0-unit gap)
    draw_arrow(ax, (35.15, mid_r2_y), (29.65, mid_r2_y), color="#E76F51", lw=2.0)
    draw_badge(
        ax,
        32.4,
        mid_r2_y + 2.8,
        "Dự báo\n+ THI",
        bg="#FFF7ED",
        edge="#E76F51",
        color="#C2410C",
        fontsize=7.2,
    )

    # 6. Bottom dashed sync rail: Artifact Store -> Web Demo Tab 3
    rail_y = 2.45
    ax.plot([84.2, 84.2, 15.8], [r2_y - 0.15, rail_y, rail_y], color="#475569", lw=1.5, linestyle="--", zorder=4)
    draw_arrow(ax, (15.8, rail_y), (15.8, r2_y - 0.15), color="#475569", linestyle="--", lw=1.5)
    draw_badge(
        ax,
        50.0,
        rail_y,
        "Tab 3 đọc trực tiếp KPI Test, bảng SHAP/lỗi và 16 biểu đồ 300 dpi từ reports/ (không hard-code)",
        bg="#F8FAFC",
        edge="#64748B",
        color="#334155",
        fontsize=7.6,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.15, facecolor=fig.get_facecolor())
    plt.close(fig)
    return OUTPUT_PATH


if __name__ == "__main__":
    out = build_diagram()
    print(f"Saved system architecture diagram to: {out}")
