"""Streamlit Web Demo for the Chicken Farm Feed Consumption Forecasting System (G3.3)."""

from datetime import date
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is importable regardless of launch working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ProjectConfig
from src.data_generator import BREED_PROFILES, PoultryDataGenerator
from src.predictor import FeedPredictor

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "chick_7d": {
        "label": "🐣 Gà con 7 ngày",
        "breed": "Ross 308",
        "barn_id": "BARN_A",
        "date": date(2025, 3, 15),
        "age_days": 7,
        "flock_size": 11500,
        "mortality_count": 12,
        "avg_weight_g": 178.0,
        "prev_avg_weight_g": 150.0,
        "temperature_c": 29.5,
        "humidity_pct": 62.0,
        "lighting_hours": 23.0,
        "feed_lag_1": 365.0,
        "feed_rolling_mean_3d": 335.0,
    },
    "grower_35d": {
        "label": "🐔 Gà trưởng thành 35 ngày",
        "breed": "Ross 308",
        "barn_id": "BARN_B",
        "date": date(2025, 4, 15),
        "age_days": 35,
        "flock_size": 11100,
        "mortality_count": 8,
        "avg_weight_g": 2280.0,
        "prev_avg_weight_g": 2182.0,
        "temperature_c": 23.5,
        "humidity_pct": 66.0,
        "lighting_hours": 18.5,
        "feed_lag_1": 1910.0,
        "feed_rolling_mean_3d": 1885.0,
    },
    "heat_37c": {
        "label": "🔥 Trời nắng nóng 37°C",
        "breed": "Cobb 500",
        "barn_id": "BARN_C",
        "date": date(2025, 7, 10),
        "age_days": 35,
        "flock_size": 11100,
        "mortality_count": 22,
        "avg_weight_g": 2240.0,
        "prev_avg_weight_g": 2170.0,
        "temperature_c": 37.0,
        "humidity_pct": 78.0,
        "lighting_hours": 18.5,
        "feed_lag_1": 1620.0,
        "feed_rolling_mean_3d": 1710.0,
    },
}

THI_ALERT_STYLES: Dict[str, Tuple[str, str, str]] = {
    "green": ("#ecfdf5", "#047857", "✅"),
    "yellow": ("#fefce8", "#a16207", "⚠️"),
    "orange": ("#fff7ed", "#c2410c", "🟠"),
    "red": ("#fef2f2", "#b91c1c", "🚨"),
}

REPORT_FIGURES: List[Tuple[str, str, str]] = [
    ("G3.2 — Tinh chỉnh Optuna & Chống Overfitting", "05_g3_2_tuning_comparison.png", "Đối chiếu Train/Val/CV RMSE trước và sau Optuna (5-fold GroupKFold)."),
    ("G3.1 — So sánh 5 thuật toán (Mặc định)", "04_g3_1_model_comparison.png", "So sánh hiệu năng Ridge, Random Forest, XGBoost, LightGBM và Gradient Boosting."),
    ("G2.3 — Hiệu năng Baseline & Feature Engineering", "03_baseline_performance.png", "So sánh Trước vs Sau Feature Engineering và đường dự báo Baseline."),
    ("G2.2 — Đối chiếu Trước vs Sau làm sạch dữ liệu", "02_cleaning_before_after.png", "Boxplot đối chiếu loại bỏ ngoại lai cảm biến và lỗi nhập liệu."),
    ("G2.1 — Xu hướng tiêu thụ thức ăn theo tuổi gà", "01_eda_feed_by_age.png", "So sánh đường cong tiêu thụ thức ăn giữa Ross 308 và Cobb 500."),
    ("G2.1 — Tác động Trọng lượng & Stress nhiệt", "01_eda_scatter_relationships.png", "Phân tích tương tác sinh khối và hiện tượng giảm ăn do stress nhiệt."),
    ("G2.1 — Ma trận tương quan Pearson", "01_eda_correlation_heatmap.png", "Hệ số tương quan giữa các yếu tố sinh học, môi trường và lượng thức ăn."),
    ("G2.1 — Phân phối biến mục tiêu & đặc trưng", "01_eda_distribution.png", "Histogram + KDE các biến chính sau khi tạm lọc lỗi cảm biến."),
    ("G2.1 — Phát hiện ngoại lai trên dữ liệu thô", "01_eda_outliers_boxplot.png", "Boxplot nhận diện các điểm bất thường trên tập dữ liệu thô ban đầu."),
]


@st.cache_resource
def load_predictor() -> FeedPredictor:
    """Load and cache the trained FeedPredictor once per app session."""
    return FeedPredictor(config=ProjectConfig())


@st.cache_data
def load_csv_report(path_str: str) -> pd.DataFrame:
    """Load a CSV report file if present."""
    path = Path(path_str)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def get_sample_batch_csv() -> Tuple[pd.DataFrame, bytes]:
    """Generate and cache a 45-day realistic demo batch DataFrame and UTF-8 CSV bytes."""
    sample_df = FeedPredictor.create_sample_batch_df()
    csv_bytes = sample_df.to_csv(index=False).encode("utf-8-sig")
    return sample_df, csv_bytes


def _apply_scenario(scenario_key: str) -> None:
    """Populate Tab 1 widget state from a preset scenario."""
    preset = SCENARIOS[scenario_key]
    for field_name, val in preset.items():
        if field_name != "label":
            st.session_state[f"single_{field_name}"] = val


def _init_single_form_state() -> None:
    """Initialize default Tab 1 form values once."""
    if "single_age_days" not in st.session_state:
        _apply_scenario("grower_35d")


def _render_thi_alert_box(result: Dict[str, Any]) -> None:
    """Render a color-coded THI heat-stress alert card with operational guidance."""
    color_key = result["thi_color"]
    bg_color, text_color, icon = THI_ALERT_STYLES.get(color_key, ("#f8fafc", "#334155", "ℹ️"))
    st.markdown(
        f"""
        <div style="
            background-color: {bg_color};
            border-left: 6px solid {text_color};
            padding: 14px 16px;
            border-radius: 8px;
            margin: 8px 0 14px 0;
        ">
            <div style="font-size: 1.05rem; font-weight: 700; color: {text_color}; margin-bottom: 4px;">
                {icon} Mức cảnh báo Stress nhiệt: {result['thi_level']} (THI = {result['thi']:.2f})
            </div>
            <div style="font-size: 0.94rem; color: #1f2937; line-height: 1.45;">
                <strong>Khuyến nghị vận hành:</strong> {result['thi_recommendation']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _plot_single_reference_curve(
    predictor: FeedPredictor,
    breed: str,
    flock_size: int,
    age_days: int,
    predicted_kg: float,
) -> plt.Figure:
    """Plot the 45-day biological feed reference curve with today's forecast marker."""
    curve_df = predictor.get_reference_curve(breed=breed, flock_size=flock_size, days=max(45, age_days))
    ref_today = predictor.get_reference_feed(breed=breed, age_days=age_days, flock_size=flock_size)

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.plot(
        curve_df["age_days"],
        curve_df["reference_feed_kg"],
        color="#264653",
        linewidth=2.3,
        label=f"Định mức chuẩn {breed} ({flock_size:,} con)",
    )
    ax.fill_between(
        curve_df["age_days"],
        curve_df["reference_feed_kg"] * 0.92,
        curve_df["reference_feed_kg"] * 1.08,
        color="#2a9d8f",
        alpha=0.14,
        label="Vùng dao động bình thường (±8%)",
    )
    ax.scatter(
        [age_days],
        [ref_today["reference_feed_kg"]],
        color="#457b9d",
        s=70,
        zorder=4,
        label=f"Chuẩn ngày {age_days}: {ref_today['reference_feed_kg']:,.1f} kg",
    )
    ax.scatter(
        [age_days],
        [predicted_kg],
        color="#e63946",
        marker="*",
        s=220,
        zorder=5,
        label=f"Dự báo mô hình: {predicted_kg:,.1f} kg",
    )
    ax.axvline(age_days, color="#94a3b8", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.set_title(f"Đối chiếu điểm dự báo trên đường cong chuẩn 45 ngày ({breed})", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Tuổi gà (ngày)")
    ax.set_ylabel("Lượng thức ăn tiêu thụ (kg/ngày)")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.8)
    fig.tight_layout()
    return fig


def _plot_batch_forecast(batch_df: pd.DataFrame, batch_id: str) -> plt.Figure:
    """Plot predicted vs reference feed intake and temperature/THI profile for a batch."""
    ordered = batch_df.sort_values("age_days")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True)

    # Top subplot: Feed forecast vs biological reference
    ax1.plot(
        ordered["age_days"],
        ordered["predicted_feed_kg"],
        color="#2a9d8f",
        linewidth=2.4,
        marker="o",
        markersize=3.8,
        label="Lượng thức ăn dự báo (kg/ngày)",
    )
    ax1.plot(
        ordered["age_days"],
        ordered["reference_feed_kg"],
        color="#264653",
        linestyle="--",
        linewidth=1.8,
        label="Định mức chuẩn theo giống & quy mô đàn (kg/ngày)",
    )
    if "feed_consumption_kg" in ordered.columns:
        ax1.plot(
            ordered["age_days"],
            ordered["feed_consumption_kg"],
            color="#e76f51",
            linestyle=":",
            linewidth=2.0,
            label="Thực tế ghi nhận (kg/ngày)",
        )
    ax1.set_title(f"Dự báo nhu cầu thức ăn & diễn biến vi khí hậu — Lứa {batch_id}", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Thức ăn (kg/ngày)")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=9)

    # Bottom subplot: Temperature & THI with alert thresholds
    ax2.plot(
        ordered["age_days"],
        ordered["thi"],
        color="#e63946",
        linewidth=2.2,
        marker="s",
        markersize=3.5,
        label="Chỉ số THI",
    )
    ax2.axhline(72.0, color="#d97706", linestyle="--", linewidth=1.2, label="Ngưỡng Stress nhẹ (THI = 72)")
    ax2.axhline(78.0, color="#ea580c", linestyle="--", linewidth=1.2, label="Ngưỡng Stress TB (THI = 78)")
    ax2.axhline(84.0, color="#b91c1c", linestyle=":", linewidth=1.3, label="Ngưỡng Nguy hiểm (THI = 84)")
    ax2.set_xlabel("Tuổi gà (ngày)")
    ax2.set_ylabel("Chỉ số THI", color="#e63946")
    ax2.tick_params(axis="y", labelcolor="#e63946")
    ax2.grid(True, linestyle="--", alpha=0.45)

    ax2_temp = ax2.twinx()
    ax2_temp.plot(
        ordered["age_days"],
        ordered["temperature_c"],
        color="#457b9d",
        linestyle="-.",
        linewidth=1.8,
        label="Nhiệt độ chuồng (°C)",
    )
    ax2_temp.set_ylabel("Nhiệt độ (°C)", color="#457b9d")
    ax2_temp.tick_params(axis="y", labelcolor="#457b9d")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_temp.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=8.2)
    fig.tight_layout()
    return fig


def render_sidebar(predictor: FeedPredictor) -> None:
    """Render sidebar with system overview, active model metrics, and quick guide."""
    meta = predictor.metadata
    metrics = meta.get("metrics", {})
    model_name = meta.get("best_model_name", "Random Forest")

    with st.sidebar:
        st.header("🐔 Hệ thống Dự báo Thức ăn")
        st.caption("Đồ án Cơ sở 2 — Machine Learning Regression / Time-Series Forecasting")
        st.divider()

        st.subheader("📌 Mô hình đang vận hành")
        st.markdown(f"**Thuật toán:** `{model_name} (Optuna Tuned)`")
        st.markdown(f"**Chiến lược CV:** `{meta.get('cv_strategy', 'GroupKFold(5)')}`")
        col_a, col_b = st.columns(2)
        col_a.metric("Val MAPE", f"{metrics.get('val_mape', 0.0):.2f}%")
        col_b.metric("Val R²", f"{metrics.get('val_r2', 0.0):.4f}")
        col_c, col_d = st.columns(2)
        col_c.metric("Val RMSE", f"{metrics.get('val_rmse', 0.0):.2f} kg")
        col_d.metric("Val MAE", f"{metrics.get('val_mae', 0.0):.2f} kg")

        st.divider()
        st.subheader("🌡️ Ngưỡng cảnh báo THI")
        st.markdown(
            """
            - 🟢 **< 72:** Bình thường
            - 🟡 **72 – <78:** Stress nhẹ
            - 🟠 **78 – <84:** Stress trung bình
            - 🔴 **≥ 84:** Nguy hiểm (khẩn cấp)
            """
        )

        st.divider()
        st.subheader("📖 Hướng dẫn nhanh")
        st.markdown(
            """
            1. **Tab 1 (Đơn lẻ):** Chọn kịch bản mẫu hoặc nhập thông số ngày hiện tại để xem dự báo & cảnh báo THI ngay.
            2. **Tab 2 (Hàng loạt):** Tải file CSV mẫu hoặc upload tệp CSV dữ liệu nhiều ngày/lứa nuôi để lập kế hoạch cám.
            3. **Tab 3 (Hiệu năng):** Xem bảng so sánh G3.1–G3.2, siêu tham số tối ưu và các biểu đồ phân tích 300 dpi.
            """
        )


def render_tab_single(predictor: FeedPredictor) -> None:
    """Render Tab 1: Single-day & single-barn interactive prediction."""
    _init_single_form_state()

    st.subheader("🎯 Dự báo lượng thức ăn tiêu thụ theo ngày & chuồng nuôi")
    st.markdown("Chọn nhanh kịch bản mẫu hoặc điều chỉnh thông số chuồng nuôi bên trái để nhận dự báo tức thì.")

    preset_cols = st.columns(3)
    for col, (key, preset) in zip(preset_cols, SCENARIOS.items()):
        col.button(
            preset["label"],
            key=f"btn_{key}",
            on_click=_apply_scenario,
            args=(key,),
            width="stretch",
        )

    st.write("")
    left_col, right_col = st.columns([1.05, 1.35], gap="large")

    with left_col:
        st.markdown("#### 📝 Thông số đàn gà & môi trường")
        r1c1, r1c2, r1c3 = st.columns(3)
        breed = r1c1.selectbox("Giống gà", options=list(BREED_PROFILES.keys()), key="single_breed")
        barn_id = r1c2.selectbox("Chuồng nuôi", options=list(PoultryDataGenerator.BARNS), key="single_barn_id")
        forecast_date = r1c3.date_input("Ngày dự báo", key="single_date")

        r2c1, r2c2, r2c3 = st.columns(3)
        age_days = r2c1.slider("Tuổi gà (ngày)", min_value=1, max_value=45, key="single_age_days")
        flock_size = r2c2.number_input("Số lượng đàn (con)", min_value=100, max_value=50000, step=100, key="single_flock_size")
        mortality_count = r2c3.number_input("Hao hụt trong ngày (con)", min_value=0, max_value=5000, step=1, key="single_mortality_count")

        r3c1, r3c2 = st.columns(2)
        avg_weight_g = r3c1.number_input("Trọng lượng TB hôm nay (g)", min_value=35.0, max_value=4500.0, step=10.0, key="single_avg_weight_g")
        prev_avg_weight_g = r3c2.number_input("Trọng lượng TB hôm qua (g)", min_value=30.0, max_value=4500.0, step=10.0, key="single_prev_avg_weight_g")

        r4c1, r4c2, r4c3 = st.columns(3)
        temperature_c = r4c1.number_input("Nhiệt độ chuồng (°C)", min_value=10.0, max_value=45.0, step=0.5, key="single_temperature_c")
        humidity_pct = r4c2.number_input("Độ ẩm (%)", min_value=20.0, max_value=100.0, step=1.0, key="single_humidity_pct")
        lighting_hours = r4c3.number_input("Giờ chiếu sáng (h)", min_value=0.0, max_value=24.0, step=0.5, key="single_lighting_hours")

        r5c1, r5c2 = st.columns(2)
        feed_lag_1 = r5c1.number_input(
            "Lượng cám hôm qua (kg)",
            min_value=0.0,
            max_value=5000.0,
            step=10.0,
            key="single_feed_lag_1",
            help="Với ngày tuổi thứ 1 (chưa có lịch sử hôm qua), nhập 0.0.",
        )
        feed_rolling_mean_3d = r5c2.number_input(
            "Lượng cám TB 3 ngày trước (kg)",
            min_value=0.0,
            max_value=5000.0,
            step=10.0,
            key="single_feed_rolling_mean_3d",
            help="Trung bình lượng thức ăn tiêu thụ tối đa 3 ngày liền trước.",
        )

    record = {
        "date": pd.Timestamp(forecast_date),
        "barn_id": barn_id,
        "breed": breed,
        "age_days": int(age_days),
        "flock_size": int(flock_size),
        "mortality_count": int(mortality_count),
        "avg_weight_g": float(avg_weight_g),
        "prev_avg_weight_g": float(prev_avg_weight_g),
        "temperature_c": float(temperature_c),
        "humidity_pct": float(humidity_pct),
        "lighting_hours": float(lighting_hours),
        "feed_lag_1": float(feed_lag_1),
        "feed_rolling_mean_3d": float(feed_rolling_mean_3d),
    }

    result = predictor.predict_single(record)

    with right_col:
        st.markdown("#### 📈 Kết quả dự báo & Cảnh báo vi khí hậu")
        k1, k2, k3 = st.columns(3)
        k1.metric(
            "Lượng thức ăn dự báo",
            f"{result['predicted_feed_kg']:,.2f} kg",
            delta=f"{result['diff_vs_reference_pct']:+.1f}% vs chuẩn ({result['reference_feed_kg']:,.1f} kg)",
        )
        k2.metric(
            "Định mức / con",
            f"{result['feed_per_bird_g']:.1f} g/con",
            delta=f"Chuẩn: {result['reference_feed_per_bird_g']:.1f} g",
            delta_color="off",
        )
        k3.metric(
            "Chỉ số THI",
            f"{result['thi']:.2f}",
            delta=f"Lệch nhiệt: {result['temp_deviation_c']:+.1f}°C (chuẩn {result['optimal_temp_c']:.1f}°C)",
            delta_color="inverse",
        )

        _render_thi_alert_box(result)

        fig = _plot_single_reference_curve(
            predictor=predictor,
            breed=breed,
            flock_size=int(flock_size),
            age_days=int(age_days),
            predicted_kg=result["predicted_feed_kg"],
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        with st.expander("🔍 Xem chi tiết 19 đặc trưng đầu vào đã trích xuất (Train-Serving Consistency)"):
            feat_df = pd.DataFrame(
                [{"Đặc trưng": k, "Giá trị": str(v)} for k, v in result["engineered_features"].items()]
            )
            st.dataframe(feat_df, width="stretch", hide_index=True)


def render_tab_batch(predictor: FeedPredictor) -> None:
    """Render Tab 2: Batch CSV upload & multi-day forecasting."""
    st.subheader("📂 Dự báo hàng loạt từ tệp CSV (Theo lứa / Nhiều chuồng)")
    sample_df, sample_csv_bytes = get_sample_batch_csv()

    top_left, top_right = st.columns([1.4, 1.0])
    with top_left:
        st.markdown(
            "**Các cột bắt buộc:** `date`, `barn_id`, `breed`, `age_days`, `flock_size`, "
            "`mortality_count`, `avg_weight_g`, `temperature_c`, `humidity_pct`, `lighting_hours`.\n\n"
            "**Cột tùy chọn (khuyến nghị):** `batch_id`, `feed_lag_1`, `feed_rolling_mean_3d` "
            "*(nếu thiếu cột lag, hệ thống sẽ tự động dự báo đệ quy theo từng ngày trong mỗi lứa)*."
        )
    with top_right:
        st.download_button(
            label="📥 Tải file CSV mẫu (1 lứa 45 ngày)",
            data=sample_csv_bytes,
            file_name="demo_poultry_batch_45d.csv",
            mime="text/csv",
            width="stretch",
        )
        use_demo = st.checkbox("Dùng ngay dữ liệu mẫu 45 ngày để chạy thử", value=False)

    uploaded_file = st.file_uploader("Tải lên tệp CSV dữ liệu trang trại gà", type=["csv"])

    input_df: pd.DataFrame | None = None
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            st.success(f"Đã nạp tệp `{uploaded_file.name}` gồm **{len(input_df):,}** bản ghi.")
        except Exception as exc:
            st.error(f"Không thể đọc tệp CSV: {exc}")
            return
    elif use_demo:
        input_df = sample_df.copy()
        st.info("Đang chạy thử nghiệm trên dữ liệu mẫu 45 ngày (`DEMO_BATCH_01`, có đợt nắng nóng ngày 29–34).")

    if input_df is None:
        return

    try:
        predictor.validate_batch_input(input_df)
        result_df = predictor.predict_batch(input_df)
    except ValueError as exc:
        st.error(f"Dữ liệu chưa hợp lệ: {exc}")
        return
    except Exception as exc:
        st.error(f"Lỗi khi chạy dự báo hàng loạt: {exc}")
        return

    total_feed_kg = float(result_df["predicted_feed_kg"].sum())
    avg_daily_feed = float(result_df["predicted_feed_kg"].mean())
    avg_per_bird = float(result_df["feed_per_bird_g"].mean())
    stress_days = int((result_df["thi"] >= float(predictor.config.thi_thresholds["normal_max"])).sum())
    high_stress_days = int((result_df["thi"] >= float(predictor.config.thi_thresholds["alert_max"])).sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tổng lượng cám cần chuẩn bị", f"{total_feed_kg:,.1f} kg", delta=f"{total_feed_kg / 1000.0:.2f} tấn")
    m2.metric("Trung bình / ngày", f"{avg_daily_feed:,.1f} kg/ngày")
    m3.metric("Định mức TB / con", f"{avg_per_bird:.1f} g/con/ngày")
    m4.metric(
        "Số ngày cảnh báo THI (≥72)",
        f"{stress_days} / {len(result_df)} ngày",
        delta=f"{high_stress_days} ngày Stress TB/Nguy hiểm (≥78)",
        delta_color="inverse",
    )

    batches = result_df["batch_id"].unique().tolist()
    selected_batch = st.selectbox("Chọn lứa nuôi để xem biểu đồ chi tiết:", options=batches)
    batch_slice = result_df[result_df["batch_id"] == selected_batch]

    fig = _plot_batch_forecast(batch_slice, batch_id=str(selected_batch))
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    display_cols = [
        "date",
        "batch_id",
        "barn_id",
        "breed",
        "age_days",
        "flock_size",
        "avg_weight_g",
        "temperature_c",
        "humidity_pct",
        "thi",
        "thi_level",
        "predicted_feed_kg",
        "reference_feed_kg",
        "diff_vs_reference_pct",
        "feed_per_bird_g",
    ]
    existing_display_cols = [c for c in display_cols if c in result_df.columns]
    st.markdown("#### 📋 Bảng kết quả dự báo chi tiết")
    st.dataframe(result_df[existing_display_cols], width="stretch", hide_index=True)

    output_csv = result_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="📤 Tải kết quả dự báo (.csv)",
        data=output_csv,
        file_name="feed_predictions_output.csv",
        mime="text/csv",
        type="primary",
    )


def render_tab_analytics(predictor: FeedPredictor) -> None:
    """Render Tab 3: Model performance reports, hyperparameters, and 300-dpi figures."""
    config = predictor.config
    meta = predictor.metadata

    st.subheader("📊 Hiệu năng mô hình & Trực quan hóa phân tích dữ liệu")

    c1, c2 = st.columns([1.0, 1.3], gap="large")
    with c1:
        st.markdown("#### 🏆 Thông số mô hình tối ưu (`model_metadata.json`)")
        st.markdown(f"- **Mô hình được chọn:** `{meta.get('best_model_name', 'N/A')}`")
        st.markdown(f"- **Tiêu chí lựa chọn:** {meta.get('selection_criteria', 'N/A')}")
        st.markdown(f"- **Chiến lược CV:** `{meta.get('cv_strategy', 'N/A')}`")

        best_params = meta.get("best_params", {})
        if best_params:
            params_df = pd.DataFrame(
                [{"Siêu tham số": k, "Giá trị tối ưu": str(v)} for k, v in best_params.items()]
            )
            st.dataframe(params_df, width="stretch", hide_index=True)

    with c2:
        st.markdown("#### 📈 Các chỉ số đánh giá (Train / 5-Fold CV / Validation)")
        metrics = meta.get("metrics", {})
        if metrics:
            metric_table = pd.DataFrame(
                [
                    {"Chỉ số": "5-Fold GroupKFold CV RMSE (kg)", "Giá trị": metrics.get("cv_rmse")},
                    {"Chỉ số": "Train RMSE (kg)", "Giá trị": metrics.get("train_rmse")},
                    {"Chỉ số": "Validation RMSE (kg)", "Giá trị": metrics.get("val_rmse")},
                    {"Chỉ số": "Validation MAE (kg)", "Giá trị": metrics.get("val_mae")},
                    {"Chỉ số": "Validation MAPE (%)", "Giá trị": metrics.get("val_mape")},
                    {"Chỉ số": "Validation R²", "Giá trị": metrics.get("val_r2")},
                    {"Chỉ số": "Overfit Gap = Val - Train RMSE (kg)", "Giá trị": metrics.get("overfit_gap_rmse")},
                    {"Chỉ số": "Dự báo nhỏ nhất trên Validation (kg)", "Giá trị": metrics.get("min_val_pred")},
                ]
            )
            st.dataframe(metric_table, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### ⚖️ Bảng so sánh 5 mô hình ở tham số mặc định (G3.1)")
    g3_1_df = load_csv_report(str(config.g3_1_comparison_csv_path))
    if not g3_1_df.empty:
        st.dataframe(g3_1_df, width="stretch", hide_index=True)
    else:
        st.warning("Chưa tìm thấy tệp `reports/g3_1_model_comparison.csv`.")

    st.markdown("#### 🔧 Bảng so sánh Trước (G3.1) vs Sau tối ưu Optuna (G3.2)")
    g3_2_df = load_csv_report(str(config.g3_2_comparison_csv_path))
    if not g3_2_df.empty:
        cols_to_show = [c for c in g3_2_df.columns if c != "best_params_json"]
        st.dataframe(g3_2_df[cols_to_show], width="stretch", hide_index=True)
    else:
        st.warning("Chưa tìm thấy tệp `reports/g3_2_tuning_comparison.csv`.")

    st.divider()
    st.markdown("#### 🖼️ Thư viện biểu đồ phân tích & đánh giá (300 dpi)")
    available_figs = [
        (title, config.reports_figures_dir / fname, caption)
        for title, fname, caption in REPORT_FIGURES
        if (config.reports_figures_dir / fname).exists()
    ]
    if not available_figs:
        st.info("Chưa có biểu đồ nào trong `reports/figures/`.")
        return

    selected_title = st.selectbox(
        "Chọn biểu đồ để phóng lớn chi tiết:",
        options=[item[0] for item in available_figs],
    )
    for title, path, caption in available_figs:
        if title == selected_title:
            st.image(str(path), caption=f"{title} — {caption}", width="stretch")
            break

    with st.expander("🗂️ Xem toàn bộ thư viện biểu đồ theo dạng lưới"):
        for idx in range(0, len(available_figs), 2):
            cols = st.columns(2)
            for col, (title, path, caption) in zip(cols, available_figs[idx : idx + 2]):
                col.markdown(f"**{title}**")
                col.image(str(path), caption=caption, width="stretch")


def main() -> None:
    """Launch the Chicken Feed Consumption Forecasting Streamlit application."""
    st.set_page_config(
        page_title="Dự báo Lượng Thức Ăn Trang Trại Gà",
        page_icon="🐔",
        layout="wide",
    )

    try:
        predictor = load_predictor()
    except FileNotFoundError as exc:
        st.error(
            f"Không tìm thấy tệp mô hình đã huấn luyện: {exc}. "
            "Vui lòng chạy `python -m src.model_trainer` để huấn luyện mô hình trước."
        )
        return

    render_sidebar(predictor)

    st.title("🐔 Hệ Thống Dự Báo Lượng Thức Ăn Tiêu Thụ Trong Trang Trại Gà")
    st.caption(
        "Ứng dụng Machine Learning hỗ trợ lập kế hoạch cấp cám hằng ngày, đối chiếu định mức Ross 308 / Cobb 500 "
        "và cảnh báo sớm stress nhiệt (THI) cho chuồng trại chăn nuôi công nghiệp."
    )

    tab_single, tab_batch, tab_analytics = st.tabs(
        [
            "🎯 Dự báo đơn lẻ",
            "📂 Dự báo hàng loạt (CSV)",
            "📊 Hiệu năng mô hình & EDA",
        ]
    )

    with tab_single:
        render_tab_single(predictor)
    with tab_batch:
        render_tab_batch(predictor)
    with tab_analytics:
        render_tab_analytics(predictor)


if __name__ == "__main__":
    main()
