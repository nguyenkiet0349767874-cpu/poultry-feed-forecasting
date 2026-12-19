"""Streamlit Web Demo for the Chicken Farm Feed Consumption Forecasting System (G3.3, G4.3 & Smart Farm Ops)."""

from datetime import date
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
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
from src.predictor import FarmHistoryStore, FeedPredictor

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
    ("G4.2 — Giải thích mô hình bằng SHAP (Bar & Beeswarm)", "07_shap_summary_importance.png", "Top 12 đặc trưng theo Mean |SHAP| và chiều tác động dương/âm lên dự báo."),
    ("G4.2 — SHAP Dependence (Sinh khối, THI & Độ lệch nhiệt)", "07_shap_dependence_analysis.png", "Tác động phi tuyến của tổng sinh khối và hiện tượng giảm ăn khi stress nhiệt tăng."),
    ("G4.2 — Phân tích nguyên nhân sai số dự báo", "07_error_analysis_breakdown.png", "Sai số theo quy mô đàn (biên ngoại suy BATCH_021), tuổi gà/THI và 5 nhóm nguyên nhân."),
    ("G4.1 — Tập Test độc lập: Thực tế vs Dự báo", "06_test_actual_vs_predicted.png", "Scatter Thực tế vs Dự báo (225 mẫu Test, 5 lứa cuối) kèm dải ±5% và hộp chỉ số."),
    ("G4.1 — Quỹ đạo dự báo 5 lứa Test (BATCH_021–025)", "06_test_batch_trajectories.png", "So sánh đường tiêu thụ thức ăn Thực tế vs Dự báo cho từng lứa trong tập Test."),
    ("G4.1 — Phân phối phần dư & Sai số theo 4 giai đoạn", "06_test_residuals_and_stages.png", "Histogram phần dư, Residual vs Predicted và RMSE/MAPE theo 4 giai đoạn sinh trưởng."),
    ("G3.2 — Tinh chỉnh Optuna & Chống Overfitting", "05_g3_2_tuning_comparison.png", "Đối chiếu Train/Val/CV RMSE trước và sau Optuna (5-fold GroupKFold)."),
    ("G3.1 — So sánh 5 thuật toán (Mặc định)", "04_g3_1_model_comparison.png", "So sánh hiệu năng Ridge, Random Forest, XGBoost, LightGBM và Gradient Boosting."),
    ("G2.3 — Hiệu năng Baseline & Feature Engineering", "03_baseline_performance.png", "So sánh Trước vs Sau Feature Engineering và đường dự báo Baseline."),
    ("G2.2 — Đối chiếu Trước vs Sau làm sạch dữ liệu", "02_cleaning_before_after.png", "Boxplot đối chiếu loại bỏ ngoại lai cảm biến và lỗi nhập liệu."),
    ("G2.1 — Biến động nhiệt độ & độ ẩm theo mùa vụ", "01_eda_seasonal_climate.png", "Diễn biến nhiệt độ và độ ẩm chuồng nuôi qua các tháng 2024–2025."),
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


@st.cache_resource
def load_history_store() -> FarmHistoryStore:
    """Initialize and cache the local SQLite logbook store."""
    return FarmHistoryStore(config=ProjectConfig())


@st.cache_data
def load_csv_report(path_str: str) -> pd.DataFrame:
    """Load a CSV report file if present."""
    path = Path(path_str)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_json_report(path_str: str) -> Dict[str, Any]:
    """Load a JSON report file if present."""
    path = Path(path_str)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def get_sample_batch_csv() -> Tuple[pd.DataFrame, bytes]:
    """Generate and cache a 45-day realistic demo batch DataFrame and UTF-8 CSV bytes."""
    sample_df = FeedPredictor.create_sample_batch_df()
    csv_bytes = sample_df.to_csv(index=False).encode("utf-8-sig")
    return sample_df, csv_bytes


@st.cache_data
def get_default_sample_batch_forecast() -> pd.DataFrame:
    """Cache predictions on the built-in 45-day sample batch for Tab 4 planning & economics."""
    predictor = load_predictor()
    sample_df, _ = get_sample_batch_csv()
    return predictor.predict_batch(sample_df)


@st.cache_data
def get_sample_test_batch_actuals(batch_id: str = "BATCH_023") -> pd.DataFrame:
    """Load one held-out Test batch (with ground-truth feed_consumption_kg) for CSV backtest demo."""
    feat_path = ProjectConfig().features_data_path
    if not feat_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(feat_path)
    sub = df[df["batch_id"] == batch_id].sort_values("age_days").copy()
    keep_cols = [
        c
        for c in (
            "date",
            "batch_id",
            "barn_id",
            "breed",
            "age_days",
            "flock_size",
            "mortality_count",
            "avg_weight_g",
            "temperature_c",
            "humidity_pct",
            "lighting_hours",
            "feed_lag_1",
            "feed_rolling_mean_3d",
            "feed_consumption_kg",
        )
        if c in sub.columns
    ]
    return sub[keep_cols].reset_index(drop=True)


@st.cache_data
def run_cached_what_if(
    record_items: Tuple[Tuple[str, Any], ...],
    vary_param: str,
    values: Tuple[float, ...],
) -> pd.DataFrame:
    """Run and cache 1D What-If sensitivity sweeps."""
    predictor = load_predictor()
    return predictor.simulate_what_if(base_record=dict(record_items), vary_param=vary_param, values=list(values))


@st.cache_data
def run_cached_2d_climate_grid(
    record_items: Tuple[Tuple[str, Any], ...],
    temperatures: Tuple[float, ...],
    humidities: Tuple[float, ...],
) -> pd.DataFrame:
    """Run and cache 2D Temperature x Humidity sensitivity heatmap."""
    predictor = load_predictor()
    return predictor.simulate_2d_climate_grid(
        base_record=dict(record_items),
        temperatures=temperatures,
        humidities=humidities,
    )


@st.cache_data
def run_cached_next_days(
    record_items: Tuple[Tuple[str, Any], ...],
    horizon_days: int,
    temp_delta_c: float,
    humidity_delta_pct: float,
) -> pd.DataFrame:
    """Run and cache multi-day recursive forward projection."""
    predictor = load_predictor()
    return predictor.forecast_next_days(
        base_record=dict(record_items),
        horizon_days=horizon_days,
        temp_delta_c=temp_delta_c,
        humidity_delta_pct=humidity_delta_pct,
    )


def _apply_scenario(scenario_key: str) -> None:
    """Populate Tab 1 widget state from a preset scenario."""
    preset = SCENARIOS[scenario_key]
    for field_name, val in preset.items():
        if field_name != "label":
            st.session_state[f"single_{field_name}"] = val


def _init_app_state() -> None:
    """Initialize default Tab 1 form values and session state once."""
    if "single_age_days" not in st.session_state:
        _apply_scenario("grower_35d")
    if "forecast_history" not in st.session_state:
        st.session_state["forecast_history"] = []
    if "multi_barn_ver" not in st.session_state:
        st.session_state["multi_barn_ver"] = 0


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


def _render_diagnostic_alert(anomaly: Dict[str, Any]) -> None:
    """Render color-coded farm intake anomaly alert using native Streamlit alerts."""
    color = anomaly["status_color"]
    title = f"{anomaly['status_level']} (Độ lệch: {anomaly['deviation_pct']:+.1f}%)"
    body = anomaly["diagnosis"]
    if color == "green":
        st.success(body, icon=":material/check_circle:")
    elif color == "yellow":
        st.warning(f"**{title}** — {body}", icon=":material/warning:")
    elif color == "orange":
        st.warning(f"**{title}** — {body}", icon=":material/thermostat:")
    else:
        st.error(f"**{title}** — {body}", icon=":material/report:")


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
    """Render sidebar with system overview, full-width Test/Val metrics (no truncation), and quick guide."""
    config = predictor.config
    meta = predictor.metadata
    val_metrics = meta.get("metrics", {})
    test_report = load_json_report(str(config.g4_1_evaluation_json_path))
    test_summary = test_report.get("test_summary", {})
    model_name = meta.get("best_model_name", "Random Forest")

    with st.sidebar:
        st.header("🐔 Hệ thống Dự báo Thức ăn")
        st.caption("Đồ án Cơ sở 2 — SV: Nguyễn Tuấn Kiệt (MSSV: 234795)")
        st.divider()

        st.subheader("📌 Mô hình đang vận hành")
        st.markdown(f"**Thuật toán:** `{model_name} (Optuna Tuned)`")
        st.markdown(f"**Chiến lược CV:** `{meta.get('cv_strategy', 'GroupKFold(5)')}`")

        if test_summary:
            st.caption(f"Kết quả chính thức tập Test độc lập ({test_summary.get('num_samples', 225)} dòng, 5 lứa):")
            col_a, col_b = st.columns(2)
            col_a.metric("Test RMSE (kg)", f"{test_summary.get('rmse', 0.0):.2f}", border=True, height="stretch")
            col_b.metric("Test MAE (kg)", f"{test_summary.get('mae', 0.0):.2f}", border=True, height="stretch")
            col_c, col_d = st.columns(2)
            col_c.metric("Test MAPE (%)", f"{test_summary.get('mape', 0.0):.2f}%", border=True, height="stretch")
            col_d.metric("Test R²", f"{test_summary.get('r2', 0.0):.4f}", border=True, height="stretch")
            st.caption(
                f"Validation (5 lứa): RMSE {val_metrics.get('val_rmse', 0.0):.2f} kg | "
                f"MAPE {val_metrics.get('val_mape', 0.0):.2f}% | R² {val_metrics.get('val_r2', 0.0):.4f}"
            )
        else:
            col_a, col_b = st.columns(2)
            col_a.metric("Val MAPE (%)", f"{val_metrics.get('val_mape', 0.0):.2f}%", border=True, height="stretch")
            col_b.metric("Val R²", f"{val_metrics.get('val_r2', 0.0):.4f}", border=True, height="stretch")
            col_c, col_d = st.columns(2)
            col_c.metric("Val RMSE (kg)", f"{val_metrics.get('val_rmse', 0.0):.2f}", border=True, height="stretch")
            col_d.metric("Val MAE (kg)", f"{val_metrics.get('val_mae', 0.0):.2f}", border=True, height="stretch")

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
        st.subheader("📖 Hướng dẫn nhanh (5 Tab)")
        st.markdown(
            """
            1. **Đơn lẻ:** Dự báo ngày, xuất phiếu lệnh & lưu nhật ký SQLite.
            2. **Đa chuồng:** Sửa trực tiếp 5 chuồng `BARN_A–E` cùng lúc.
            3. **Hàng loạt CSV:** Upload file dự báo trọn lứa 45 ngày.
            4. **Kho, Kinh tế & What-If:** Kế hoạch bao cám, Dự báo 7d + Silo, Giám sát FCR, Lợi nhuận & Heatmap 2D.
            5. **Hiệu năng & EDA:** Chỉ số Test (G4.1), SHAP & 16 biểu đồ 300 dpi.
            """
        )


def render_tab_single(predictor: FeedPredictor, history_store: FarmHistoryStore) -> None:
    """Render Tab 1: Single-day forecast, printable directive, and persistent SQLite logbook."""
    _init_app_state()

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

    st.space("small")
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
    st.session_state["last_single_record"] = record
    st.session_state["last_single_result"] = result

    phase_info = predictor.classify_feed_phase(int(age_days))
    quick_logistics = predictor.plan_feed_logistics(
        total_feed_kg=result["predicted_feed_kg"],
        flock_size=int(flock_size),
        bag_weight_kg=25.0,
        price_per_kg_vnd=phase_info["default_price_vnd"],
        safety_buffer_pct=5.0,
    )
    shap_exp = predictor.explain_single_prediction(record)
    feed_water = predictor.compute_feeding_and_water_schedule(
        predicted_feed_kg=result["predicted_feed_kg"],
        flock_size=int(flock_size),
        temperature_c=float(temperature_c),
        thi=result["thi"],
    )

    with right_col:
        st.markdown("#### 📈 Kết quả dự báo & Cảnh báo vi khí hậu")
        k1, k2, k3 = st.columns(3)
        k1.metric(
            "Lượng thức ăn dự báo",
            f"{result['predicted_feed_kg']:,.2f} kg",
            delta=f"{result['diff_vs_reference_pct']:+.1f}% vs chuẩn ({result['reference_feed_kg']:,.1f} kg)",
            border=True,
            height="stretch",
        )
        k2.metric(
            "Định mức / con",
            f"{result['feed_per_bird_g']:.1f} g/con",
            delta=f"Chuẩn: {result['reference_feed_per_bird_g']:.1f} g",
            delta_color="off",
            border=True,
            height="stretch",
        )
        k3.metric(
            "Chỉ số THI",
            f"{result['thi']:.2f}",
            delta=f"Lệch nhiệt: {result['temp_deviation_c']:+.1f}°C (chuẩn {result['optimal_temp_c']:.1f}°C)",
            delta_color="inverse",
            border=True,
            height="stretch",
        )

        _render_thi_alert_box(result)

        u1, u2 = st.columns(2)
        u1.metric(
            "Khoảng tin cậy 80% (156 cây RF)",
            f"{shap_exp['p10_kg']:,.0f} – {shap_exp['p90_kg']:,.0f} kg",
            delta=f"Trung vị: {shap_exp['p50_kg']:,.1f} kg (σ = ±{shap_exp['std_kg']:.1f} kg)",
            delta_color="off",
            border=True,
            height="stretch",
        )
        u2.metric(
            "Nhu cầu nước uống hôm nay",
            f"{feed_water['water_liters_day']:,.0f} lít",
            delta=f"{feed_water['water_per_bird_ml']:.0f} ml/con (Tỷ lệ {feed_water['water_feed_ratio']:.2f} L/kg cám)",
            delta_color="off",
            border=True,
            height="stretch",
        )

        st.info(
            f"**{phase_info['phase_label']}** — Kèm 5% dự phòng cần **{quick_logistics['bags_needed']} bao 25 kg** "
            f"({quick_logistics['planned_feed_kg']:,.1f} kg) • Ước tính **{quick_logistics['estimated_cost_million_vnd']:.2f} triệu VNĐ** "
            f"({phase_info['default_price_vnd']:,.0f} đ/kg).",
            icon=":material/inventory_2:",
        )

        single_view = st.segmented_control(
            "Chọn góc nhìn phân tích cho dự báo hôm nay:",
            options=["curve", "shap", "schedule"],
            default="curve",
            required=True,
            format_func=lambda v: {
                "curve": "📈 Đường cong chuẩn 45 ngày",
                "shap": "🔍 Giải thích SHAP tức thì",
                "schedule": "🥣 Chia 4 cữ ăn & Nước",
            }[v],
            key="single_detail_view",
        )

        if single_view == "curve":
            fig = _plot_single_reference_curve(
                predictor=predictor,
                breed=breed,
                flock_size=int(flock_size),
                age_days=int(age_days),
                predicted_kg=result["predicted_feed_kg"],
            )
            st.pyplot(
                fig,
                width="stretch",
                alt=f"Biểu đồ đối chiếu lượng thức ăn dự báo {result['predicted_feed_kg']:,.1f} kg tại ngày tuổi {age_days} trên đường cong chuẩn {breed}",
            )
            plt.close(fig)
        elif single_view == "shap":
            top_contrib = shap_exp["contributions"].head(8).iloc[::-1].copy()
            top_contrib["Tác động SHAP (kg)"] = top_contrib["shap_kg"]
            st.caption(
                f"Giá trị cơ sở tập Train `E[f(X)] = {shap_exp['base_value_kg']:,.1f} kg` "
                f"→ Cộng dồn tác động 19 đặc trưng = **`{shap_exp['predicted_feed_kg']:,.2f} kg`**."
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": top_contrib[["label_vi", "Tác động SHAP (kg)"]]},
                    "grid": {"left": "34%", "right": "8%", "top": "6%", "bottom": "12%"},
                    "xAxis": {"type": "value", "name": "Đóng góp (kg)"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "SHAP (kg)",
                            "encode": {"x": "Tác động SHAP (kg)", "y": "label_vi"},
                            "label": {"show": True, "position": "right"},
                            "itemStyle": {"color": "#2a9d8f"},
                        }
                    ],
                },
                height=330,
                key="echarts_local_shap",
                alt="Biểu đồ SHAP cục bộ giải thích mức đóng góp tăng hoặc giảm bằng kg của Top 8 đặc trưng cho ngày dự báo hiện tại",
            )
            st.dataframe(
                shap_exp["contributions"][["label_vi", "feature_value", "shap_kg", "direction"]].head(10).rename(
                    columns={
                        "label_vi": "Đặc trưng",
                        "feature_value": "Giá trị đầu vào",
                        "shap_kg": "Đóng góp SHAP (kg)",
                        "direction": "Chiều tác động",
                    }
                ),
                width="stretch",
                hide_index=True,
                alt="Bảng chi tiết đóng góp SHAP bằng kg của 10 đặc trưng ảnh hưởng mạnh nhất đến dự báo hôm nay",
            )
        else:
            st.markdown(f"**{feed_water['feeding_mode']}**")
            st.dataframe(
                feed_water["schedule_df"],
                width="stretch",
                hide_index=True,
                alt="Bảng lịch phân bổ lượng thức ăn qua 4 cữ sáng trưa chiều tối thích ứng với chỉ số THI",
            )

        feeding_order_md = predictor.build_daily_feeding_order_markdown(record, result, quick_logistics)
        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button("📌 Lưu vào Nhật ký (SQLite)", key="btn_save_history", type="primary"):
                entry = {
                    "Ngày": str(forecast_date),
                    "Chuồng": barn_id,
                    "Giống": breed,
                    "Tuổi (ngày)": int(age_days),
                    "Đàn (con)": int(flock_size),
                    "Nhiệt độ (°C)": float(temperature_c),
                    "Độ ẩm (%)": float(humidity_pct),
                    "THI": result["thi"],
                    "Cảnh báo THI": result["thi_level"],
                    "Dự báo (kg)": result["predicted_feed_kg"],
                    "Bao 25kg (+5%)": quick_logistics["bags_needed"],
                    "Định mức (g/con)": result["feed_per_bird_g"],
                }
                st.session_state["forecast_history"].append(entry)
                history_store.add_entry(entry)
            st.download_button(
                "📄 Xuất Phiếu Lệnh Cho Ăn (.md)",
                data=feeding_order_md.encode("utf-8-sig"),
                file_name=f"phieu_lenh_cap_cam_{barn_id}_{forecast_date}.md",
                mime="text/markdown",
                key="dl_feeding_order_md",
            )

        db_hist_df = history_store.list_entries(limit=100)
        if not db_hist_df.empty:
            st.markdown("##### 🗂️ Sổ nhật ký dự báo đã lưu (Lưu bền vững trong SQLite)")
            st.dataframe(
                db_hist_df,
                width="stretch",
                hide_index=True,
                alt="Bảng sổ nhật ký dự báo lượng thức ăn giữa các chuồng và kịch bản đã lưu trong SQLite",
            )
            with st.container(horizontal=True, vertical_alignment="center"):
                st.download_button(
                    "📤 Tải toàn bộ nhật ký (.csv)",
                    data=db_hist_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="barn_comparison_history.csv",
                    mime="text/csv",
                    key="dl_history_csv",
                )
                if st.button("🗑️ Xóa toàn bộ nhật ký", key="btn_clear_history"):
                    history_store.clear_all()
                    st.session_state["forecast_history"] = []
                    st.rerun()

        with st.expander("🔍 Xem chi tiết 19 đặc trưng đầu vào đã trích xuất (Train-Serving Consistency)"):
            feat_df = pd.DataFrame(
                [{"Đặc trưng": k, "Giá trị": str(v)} for k, v in result["engineered_features"].items()]
            )
            st.dataframe(
                feat_df,
                width="stretch",
                hide_index=True,
                alt="Bảng chi tiết 19 đặc trưng đầu vào đảm bảo nhất quán giữa huấn luyện và dự báo",
            )


def render_tab_multi_barn(predictor: FeedPredictor) -> None:
    """Render Tab 2: Live 5-barn farm command center with editable data table and ECharts summary."""
    _init_app_state()
    st.subheader("🏘️ Tổng quan Đa chuồng — Điều phối cấp cám toàn trại (`BARN_A` → `BARN_E`)")
    st.caption(
        "Chỉnh sửa trực tiếp số lượng đàn, tuổi gà, giống hoặc nhiệt độ – độ ẩm của từng chuồng trong bảng bên dưới; "
        "hệ thống tự động tính lại ngay lượng cám, số bao 25 kg và cảnh báo THI cho cả trang trại."
    )

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([0.85, 0.95, 0.95, 1.0], vertical_alignment="bottom")
        bag_w = c1.selectbox(
            "Quy cách bao",
            options=[25, 50],
            format_func=lambda v: f"Bao {v} kg",
            key="mb_bag_weight",
        )
        avg_price = c2.number_input(
            "Giá cám TB (VNĐ/kg)",
            min_value=5000,
            max_value=30000,
            value=13500,
            step=500,
            key="mb_price_vnd",
        )
        buf_pct = c3.slider(
            "Dự phòng an toàn (%)",
            min_value=0,
            max_value=20,
            value=5,
            step=1,
            key="mb_buffer_pct",
        )
        if c4.button("🔄 Khôi phục mẫu 5 chuồng", key="btn_mb_reset", width="stretch"):
            st.session_state["multi_barn_ver"] += 1
            st.rerun()

    base_barns_df = predictor.create_default_multi_barn_df()
    editor_key = f"multi_barn_editor_{st.session_state['multi_barn_ver']}"
    edited_barns_df = st.data_editor(
        base_barns_df,
        key=editor_key,
        num_rows="fixed",
        hide_index=True,
        width="stretch",
        disabled=["date", "barn_id"],
        column_config={
            "date": st.column_config.TextColumn("Ngày"),
            "barn_id": st.column_config.TextColumn("Chuồng", pinned=True),
            "breed": st.column_config.SelectboxColumn("Giống gà", options=list(BREED_PROFILES.keys()), required=True),
            "age_days": st.column_config.NumberColumn("Tuổi (ngày)", min_value=1, max_value=60, step=1, format="%d"),
            "flock_size": st.column_config.NumberColumn("Quy mô đàn", min_value=100, max_value=50000, step=100, format="%d"),
            "mortality_count": st.column_config.NumberColumn("Hao hụt", min_value=0, max_value=1000, step=1, format="%d"),
            "avg_weight_g": st.column_config.NumberColumn("Trọng lượng TB (g)", min_value=35.0, max_value=5000.0, step=10.0, format="%.1f"),
            "prev_avg_weight_g": st.column_config.NumberColumn("TL hôm qua (g)", min_value=30.0, max_value=5000.0, step=10.0, format="%.1f"),
            "temperature_c": st.column_config.NumberColumn("Nhiệt độ (°C)", min_value=10.0, max_value=45.0, step=0.5, format="%.1f"),
            "humidity_pct": st.column_config.NumberColumn("Độ ẩm (%)", min_value=20.0, max_value=100.0, step=1.0, format="%.1f"),
            "lighting_hours": st.column_config.NumberColumn("Chiếu sáng (h)", min_value=0.0, max_value=24.0, step=0.5, format="%.1f"),
            "feed_lag_1": st.column_config.NumberColumn("Cám hôm qua (kg)", min_value=0.0, max_value=5000.0, step=10.0, format="%.1f"),
            "feed_rolling_mean_3d": st.column_config.NumberColumn("TB 3 ngày (kg)", min_value=0.0, max_value=5000.0, step=10.0, format="%.1f"),
        },
        alt="Bảng thông số có thể chỉnh sửa cho 5 chuồng nuôi đang hoạt động từ BARN_A đến BARN_E",
    )

    try:
        farm_out = predictor.predict_multi_barn_today(
            edited_barns_df,
            bag_weight_kg=float(bag_w),
            price_per_kg_vnd=float(avg_price),
            safety_buffer_pct=float(buf_pct),
        )
    except ValueError as exc:
        st.error(f"Thông số chuồng vừa chỉnh sửa chưa hợp lệ: {exc}")
        return

    res_df = farm_out["barns_df"]
    fsum = farm_out["summary"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tổng đàn toàn trại", f"{fsum['total_birds']:,} con", delta=f"{fsum['num_barns']} chuồng đang nuôi", delta_color="off", border=True, height="stretch")
    k2.metric("Tổng cám hôm nay", f"{fsum['total_predicted_kg']:,.1f} kg", delta=f"Kèm dự phòng: {fsum['total_planned_kg']:,.1f} kg", delta_color="off", border=True, height="stretch")
    k3.metric(f"Tổng số bao ({int(bag_w)} kg)", f"{fsum['total_bags']:,} bao", delta=f"Ước tính {fsum['total_cost_million_vnd']:,.2f} triệu đ", delta_color="off", border=True, height="stretch")
    k4.metric(
        "Chuồng cảnh báo THI (≥72)",
        f"{fsum['alert_barns']} / {fsum['num_barns']} chuồng",
        delta=f"{fsum['danger_barns']} chuồng Stress TB/Nguy hiểm (≥78)",
        delta_color="inverse",
        border=True,
        height="stretch",
    )

    hot_barns = res_df[res_df["thi"] >= float(predictor.config.thi_thresholds["alert_max"])]
    if not hot_barns.empty:
        hot_list = ", ".join(f"{r['barn_id']} (THI {r['thi']:.1f})" for _, r in hot_barns.iterrows())
        st.warning(
            f"**Cảnh báo vi khí hậu toàn trại:** Các chuồng đang chịu Stress nhiệt mức Trung bình/Nguy hiểm: **{hot_list}**. "
            "Cần bật tăng cường giàn làm mát (cooling pad) và bổ sung điện giải ngay.",
            icon=":material/thermostat:",
        )

    chart_df = res_df[["barn_id", "predicted_feed_kg", "reference_feed_kg", "thi"]].copy()
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 0},
            "dataset": {"source": chart_df},
            "xAxis": {"type": "category"},
            "yAxis": [
                {"type": "value", "name": "Lượng cám (kg)"},
                {"type": "value", "name": "Chỉ số THI"},
            ],
            "series": [
                {
                    "type": "bar",
                    "name": "Dự báo AI (kg)",
                    "yAxisIndex": 0,
                    "encode": {"x": "barn_id", "y": "predicted_feed_kg"},
                    "itemStyle": {"color": "#2a9d8f"},
                },
                {
                    "type": "bar",
                    "name": "Chuẩn giống (kg)",
                    "yAxisIndex": 0,
                    "encode": {"x": "barn_id", "y": "reference_feed_kg"},
                    "itemStyle": {"color": "#1b365d"},
                },
                {
                    "type": "line",
                    "name": "Chỉ số THI",
                    "yAxisIndex": 1,
                    "smooth": True,
                    "encode": {"x": "barn_id", "y": "thi"},
                    "itemStyle": {"color": "#e76f51"},
                },
            ],
        },
        height=360,
        key="echarts_multi_barn",
        alt="Biểu đồ so sánh lượng thức ăn dự báo AI, chuẩn giống và chỉ số THI giữa 5 chuồng BARN_A đến BARN_E",
    )

    show_cols = [
        "barn_id",
        "breed",
        "age_days",
        "feed_phase",
        "flock_size",
        "predicted_feed_kg",
        "planned_feed_kg",
        "bags_needed",
        "feed_per_bird_g",
        "thi",
        "thi_level",
        "estimated_cost_vnd",
    ]
    st.markdown("#### 📋 Bảng lệnh phân bổ cám & cảnh báo từng chuồng")
    st.dataframe(
        res_df[show_cols],
        width="stretch",
        hide_index=True,
        alt="Bảng kết quả dự báo, số bao 25kg và cảnh báo THI chi tiết từng chuồng toàn trang trại",
    )
    st.download_button(
        "📤 Tải lệnh cấp cám toàn trại hôm nay (.csv)",
        data=res_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="multi_barn_daily_feeding_plan.csv",
        mime="text/csv",
        type="primary",
        key="dl_multi_barn_csv",
    )


def render_tab_batch(predictor: FeedPredictor) -> None:
    """Render Tab 3: Batch CSV upload & multi-day forecasting."""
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
        use_demo = st.checkbox("Dùng ngay dữ liệu mẫu 45 ngày để chạy thử", value=False, key="batch_use_demo")
        use_test_sample = st.checkbox(
            "Chấm điểm thử trên 1 lứa Test có thực tế (BATCH_023)",
            value=False,
            key="batch_use_test_actuals",
        )

    uploaded_file = st.file_uploader("Tải lên tệp CSV dữ liệu trang trại gà", type=["csv"], key="batch_csv_uploader")

    input_df: pd.DataFrame | None = None
    source_label = "DEMO_BATCH_01 (mẫu 45 ngày)"
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            source_label = uploaded_file.name
            st.success(f"Đã nạp tệp `{uploaded_file.name}` gồm **{len(input_df):,}** bản ghi.")
        except Exception as exc:
            st.error(f"Không thể đọc tệp CSV: {exc}")
            return
    elif use_test_sample:
        test_df = get_sample_test_batch_actuals("BATCH_023")
        if not test_df.empty:
            input_df = test_df
            source_label = "BATCH_023 (Tập Test độc lập có thực tế)"
            st.info("Đang đối chiếu trực tiếp trên lứa Test `BATCH_023` (45 ngày có nhãn thực tế `feed_consumption_kg`).")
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

    st.session_state["last_batch_result"] = result_df
    st.session_state["last_batch_name"] = source_label

    total_feed_kg = float(result_df["predicted_feed_kg"].sum())
    avg_daily_feed = float(result_df["predicted_feed_kg"].mean())
    avg_per_bird = float(result_df["feed_per_bird_g"].mean())
    stress_days = int((result_df["thi"] >= float(predictor.config.thi_thresholds["normal_max"])).sum())
    high_stress_days = int((result_df["thi"] >= float(predictor.config.thi_thresholds["alert_max"])).sum())
    batch_logistics = predictor.plan_feed_logistics(
        total_feed_kg=total_feed_kg,
        flock_size=int(result_df["flock_size"].iloc[0]),
        bag_weight_kg=25.0,
        price_per_kg_vnd=13500.0,
        safety_buffer_pct=5.0,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tổng lượng cám cần chuẩn bị", f"{total_feed_kg:,.1f} kg", delta=f"{batch_logistics['bags_needed']:,} bao 25kg (+5%)", border=True, height="stretch")
    m2.metric("Trung bình / ngày", f"{avg_daily_feed:,.1f} kg/ngày", delta=f"{total_feed_kg / 1000.0:.2f} tấn tổng", delta_color="off", border=True, height="stretch")
    m3.metric("Định mức TB / con", f"{avg_per_bird:.1f} g/con/ngày", delta=f"Ước tính {batch_logistics['estimated_cost_million_vnd']:,.1f} triệu đ", delta_color="off", border=True, height="stretch")
    m4.metric(
        "Số ngày cảnh báo THI (≥72)",
        f"{stress_days} / {len(result_df)} ngày",
        delta=f"{high_stress_days} ngày Stress TB/Nguy hiểm (≥78)",
        delta_color="inverse",
        border=True,
        height="stretch",
    )

    batches = result_df["batch_id"].unique().tolist()
    selected_batch = st.selectbox("Chọn lứa nuôi để xem biểu đồ chi tiết:", options=batches, key="batch_select_plot")
    batch_slice = result_df[result_df["batch_id"] == selected_batch]

    fig = _plot_batch_forecast(batch_slice, batch_id=str(selected_batch))
    st.pyplot(
        fig,
        width="stretch",
        alt=f"Biểu đồ dự báo lượng thức ăn theo ngày tuổi và diễn biến nhiệt độ/THI cho lứa {selected_batch}",
    )
    plt.close(fig)

    eval_out = predictor.evaluate_uploaded_batch_actuals(result_df)
    if eval_out is not None:
        st.divider()
        st.markdown(f"#### 📐 Tự động Chấm điểm Độ chính xác AI trên dữ liệu Thực tế ({eval_out['num_rows']} ngày)")
        em = eval_out["metrics"]
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("RMSE", f"{em['rmse']:.2f} kg", delta=f"Max Error: {eval_out['max_error_kg']:.1f} kg", delta_color="off", border=True, height="stretch")
        e2.metric("MAE", f"{em['mae']:.2f} kg", delta=f"Mean Bias: {eval_out['mean_bias_kg']:+.2f} kg", delta_color="off", border=True, height="stretch")
        e3.metric("MAPE", f"{em['mape']:.2f}%", border=True, height="stretch")
        e4.metric("R²", f"{em['r2']:.4f}", border=True, height="stretch")

        ev_col1, ev_col2 = st.columns([1.15, 1.0], gap="large")
        with ev_col1:
            res_chart_df = eval_out["evaluated_df"][["age_days", "residual_kg"]].copy()
            res_chart_df["Ngày tuổi"] = res_chart_df["age_days"].astype(str)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": res_chart_df[["Ngày tuổi", "residual_kg"]]},
                    "xAxis": {"type": "category", "name": "Tuổi (ngày)"},
                    "yAxis": {"type": "value", "name": "Sai số (Thực tế − Dự báo, kg)"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Sai số (kg)",
                            "encode": {"x": "Ngày tuổi", "y": "residual_kg"},
                            "itemStyle": {"color": "#1b365d"},
                        }
                    ],
                },
                height=310,
                key="echarts_batch_residuals",
                alt="Biểu đồ sai số thực tế trừ dự báo theo từng ngày tuổi của tệp CSV vừa tải lên",
            )
        with ev_col2:
            st.markdown("##### Top 5 ngày có sai số lớn nhất")
            st.dataframe(
                eval_out["top5_errors"],
                width="stretch",
                hide_index=True,
                alt="Bảng 5 ngày có sai số dự báo tuyệt đối lớn nhất trên dữ liệu thực tế vừa tải lên",
            )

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
    st.dataframe(
        result_df[existing_display_cols],
        width="stretch",
        hide_index=True,
        alt="Bảng kết quả dự báo chi tiết lượng thức ăn và cảnh báo stress nhiệt THI theo ngày",
    )

    output_csv = result_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="📤 Tải kết quả dự báo (.csv)",
        data=output_csv,
        file_name="feed_predictions_output.csv",
        mime="text/csv",
        type="primary",
    )


def _get_base_single_record(predictor: FeedPredictor) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return latest Tab 1 record + prediction or fallback grower_35d scenario."""
    last_record = st.session_state.get("last_single_record")
    last_single = st.session_state.get("last_single_result")
    if not last_record or not last_single:
        _init_app_state()
        last_record = {
            "date": pd.Timestamp(SCENARIOS["grower_35d"]["date"]),
            "barn_id": SCENARIOS["grower_35d"]["barn_id"],
            "breed": SCENARIOS["grower_35d"]["breed"],
            "age_days": SCENARIOS["grower_35d"]["age_days"],
            "flock_size": SCENARIOS["grower_35d"]["flock_size"],
            "mortality_count": SCENARIOS["grower_35d"]["mortality_count"],
            "avg_weight_g": SCENARIOS["grower_35d"]["avg_weight_g"],
            "prev_avg_weight_g": SCENARIOS["grower_35d"]["prev_avg_weight_g"],
            "temperature_c": SCENARIOS["grower_35d"]["temperature_c"],
            "humidity_pct": SCENARIOS["grower_35d"]["humidity_pct"],
            "lighting_hours": SCENARIOS["grower_35d"]["lighting_hours"],
            "feed_lag_1": SCENARIOS["grower_35d"]["feed_lag_1"],
            "feed_rolling_mean_3d": SCENARIOS["grower_35d"]["feed_rolling_mean_3d"],
        }
        last_single = predictor.predict_single(last_record)
    return last_record, last_single


def _render_ops_logistics(predictor: FeedPredictor) -> None:
    """Sub-view 1 of Tab 4: Feed warehouse logistics, 25kg/50kg bag planner, cost & weekly schedule."""
    st.markdown("#### 📦 Lập kế hoạch nhập cám, quy đổi số bao & dự trù chi phí")

    has_uploaded_batch = "last_batch_result" in st.session_state and not st.session_state["last_batch_result"].empty
    batch_df = (
        st.session_state["last_batch_result"]
        if has_uploaded_batch
        else get_default_sample_batch_forecast()
    )
    batch_name = st.session_state.get("last_batch_name", "Dữ liệu mẫu chuẩn 45 ngày (DEMO_BATCH_01)")
    last_record, last_single = _get_base_single_record(predictor)

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.4, 0.8, 0.9, 0.9])
        source_mode = c1.selectbox(
            "Nguồn dữ liệu lập kế hoạch",
            options=["batch_45d", "single_1d"],
            format_func=lambda v: (
                f"Cả lứa ({batch_name})" if v == "batch_45d" else "Dự báo 1 ngày hiện tại (Tab 1)"
            ),
            key="ops_log_source",
        )
        bag_weight_kg = c2.selectbox(
            "Quy cách bao (kg)",
            options=[25, 50],
            format_func=lambda v: f"Bao {v} kg",
            key="ops_bag_weight",
        )
        price_per_kg = c3.number_input(
            "Giá cám (VNĐ/kg)",
            min_value=5000,
            max_value=30000,
            value=13500,
            step=500,
            key="ops_price_vnd",
        )
        safety_buffer_pct = c4.slider(
            "Dự trữ an toàn (%)",
            min_value=0,
            max_value=20,
            value=5,
            step=1,
            key="ops_safety_buffer",
            help="Khuyến nghị 5–7% cho giai đoạn cuối lứa ăn nhiều (Mục 5.2 báo cáo).",
        )

    if source_mode == "single_1d":
        total_kg = float(last_single["predicted_feed_kg"])
        flock_size = int(last_record["flock_size"])
        schedule_source = None
        st.caption(
            f"Đang tính cho **1 ngày** — Chuồng `{last_record['barn_id']}`, giống `{last_record['breed']}`, "
            f"ngày tuổi `{last_record['age_days']}`, quy mô `{flock_size:,}` con."
        )
    else:
        total_kg = float(batch_df["predicted_feed_kg"].sum())
        flock_size = int(batch_df["flock_size"].iloc[0])
        schedule_source = batch_df
        st.caption(
            f"Đang tính cho **{len(batch_df)} ngày** từ `{batch_name}` (quy mô đầu kỳ `{flock_size:,}` con)."
        )

    plan = predictor.plan_feed_logistics(
        total_feed_kg=total_kg,
        flock_size=flock_size,
        bag_weight_kg=float(bag_weight_kg),
        price_per_kg_vnd=float(price_per_kg),
        safety_buffer_pct=float(safety_buffer_pct),
        batch_df=schedule_source,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Tổng cám cần nhập (có dự phòng)",
        f"{plan['planned_feed_kg']:,.1f} kg",
        delta=f"Cơ sở: {plan['base_feed_kg']:,.1f} + {plan['buffer_feed_kg']:,.1f} kg",
        delta_color="off",
        border=True,
        height="stretch",
    )
    k2.metric(
        f"Số bao ({int(bag_weight_kg)} kg/bao)",
        f"{plan['bags_needed']:,} bao",
        delta=f"{plan['planned_feed_kg'] / 1000.0:.2f} tấn quy đổi",
        delta_color="off",
        border=True,
        height="stretch",
    )
    k3.metric(
        "Tổng chi phí dự kiến",
        f"{plan['estimated_cost_million_vnd']:,.2f} triệu đ",
        delta=f"{price_per_kg:,} đ/kg",
        delta_color="off",
        border=True,
        height="stretch",
    )
    k4.metric(
        "Chi phí cám / 1 gà",
        f"{plan['cost_per_bird_vnd']:,.0f} đ/con",
        delta=f"Đàn {flock_size:,} con",
        delta_color="off",
        border=True,
        height="stretch",
    )

    weekly_df = plan["weekly_schedule"]
    if not weekly_df.empty:
        st.space("small")
        chart_col, tbl_col = st.columns([1.2, 1.0], gap="large")
        with chart_col:
            st.markdown("##### 📊 Biểu đồ kế hoạch nhập bao cám theo tuần tuổi")
            chart_df = weekly_df[["week_label", "planned_feed_kg", "bags_needed", "estimated_cost_million_vnd"]].copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "category"},
                    "yAxis": [
                        {"type": "value", "name": "Cám dự phòng (kg)"},
                        {"type": "value", "name": "Số bao"},
                    ],
                    "series": [
                        {
                            "type": "bar",
                            "name": "Cám dự phòng (kg)",
                            "yAxisIndex": 0,
                            "encode": {"x": "week_label", "y": "planned_feed_kg"},
                            "itemStyle": {"color": "#2a9d8f"},
                        },
                        {
                            "type": "line",
                            "name": f"Số bao ({int(bag_weight_kg)} kg)",
                            "yAxisIndex": 1,
                            "smooth": True,
                            "encode": {"x": "week_label", "y": "bags_needed"},
                            "itemStyle": {"color": "#e76f51"},
                        },
                    ],
                },
                height=370,
                key="echarts_weekly_logistics",
                alt="Biểu đồ cột và đường thể hiện sản lượng cám dự phòng (kg) cùng số bao cần nhập từ Tuần 1 đến Tuần 7",
            )
        with tbl_col:
            st.markdown("##### 📋 Lịch nhập cám chi tiết theo từng tuần")
            show_df = weekly_df.rename(
                columns={
                    "week_label": "Tuần tuổi",
                    "num_days": "Số ngày",
                    "forecast_feed_kg": "Dự báo (kg)",
                    "planned_feed_kg": "Dự phòng (kg)",
                    "bags_needed": f"Số bao {int(bag_weight_kg)}kg",
                    "estimated_cost_million_vnd": "Chi phí (triệu đ)",
                    "avg_thi": "THI TB",
                    "stress_days": "Ngày Stress",
                }
            )
            clean_show = show_df.drop(columns=[c for c in ("week_num",) if c in show_df.columns])
            st.dataframe(
                clean_show,
                width="stretch",
                hide_index=True,
                alt="Bảng kế hoạch nhập bao cám và chi phí dự kiến chia theo tuần tuổi",
            )
            st.download_button(
                "📤 Tải lịch nhập cám theo tuần (.csv)",
                data=clean_show.to_csv(index=False).encode("utf-8-sig"),
                file_name="weekly_feed_logistics_plan.csv",
                mime="text/csv",
                key="dl_weekly_logistics",
            )


def _render_ops_forecast_silo(predictor: FeedPredictor) -> None:
    """Sub-view 2 of Tab 4: 3–14 day forward recursive projection, feed phase transition & Silo runway."""
    st.markdown("#### 📅 Dự báo chuỗi ngày tới & Đếm ngược tồn kho Silo")
    st.caption(
        "Kết hợp tăng trưởng sinh học Gompertz, dự báo xu hướng thời tiết và dự báo đệ quy theo từng ngày "
        "để cảnh báo thời điểm Silo cạn cám và tự động chuyển đổi giai đoạn cám (Starter → Grower → Finisher)."
    )

    last_record, _ = _get_base_single_record(predictor)
    st.caption(
        f"Điểm xuất phát (từ Tab 1): Chuồng `{last_record['barn_id']}` | `{last_record['breed']}` | "
        f"Tuổi `{last_record['age_days']}` ngày | `{int(last_record['flock_size']):,}` con | "
        f"`{last_record['temperature_c']}°C`."
    )

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([0.9, 0.9, 0.9, 1.1, 0.9])
        horizon_days = c1.slider("Số ngày dự báo tới", min_value=3, max_value=14, value=7, step=1, key="silo_horizon")
        temp_delta = c2.number_input("Xu hướng nhiệt (°C)", min_value=-10.0, max_value=12.0, value=2.5, step=0.5, key="silo_temp_delta", help="Mức tăng/giảm nhiệt độ dự kiến cuối chu kỳ dự báo.")
        hum_delta = c3.number_input("Xu hướng ẩm (%)", min_value=-25.0, max_value=25.0, value=4.0, step=1.0, key="silo_hum_delta")
        silo_stock_kg = c4.number_input("Tồn kho Silo hiện tại (kg)", min_value=0.0, max_value=50000.0, value=8500.0, step=250.0, key="silo_stock_kg")
        lead_days = c5.number_input("Thời gian giao cám (ngày)", min_value=1, max_value=7, value=2, step=1, key="silo_lead_days")

    serializable_record = tuple(sorted((k, str(v) if k == "date" else v) for k, v in last_record.items()))
    fwd_df = run_cached_next_days(
        serializable_record,
        horizon_days=int(horizon_days),
        temp_delta_c=float(temp_delta),
        humidity_delta_pct=float(hum_delta),
    )
    silo_info = predictor.evaluate_silo_runway(
        silo_stock_kg=float(silo_stock_kg),
        forecast_df=fwd_df,
        reorder_lead_days=int(lead_days),
    )
    full_df = silo_info["forecast_with_silo_df"]

    if silo_info["need_reorder_now"]:
        depl_str = f"vào ngày **{silo_info['depletion_date']}**" if silo_info["depletion_date"] else "rất gần ngưỡng đặt hàng"
        st.error(
            f"**CẦN ĐẶT XE CÁM NGAY!** Tồn kho Silo ({silo_stock_kg:,.0f} kg) chỉ đủ dùng thêm **{silo_info['days_remaining']} ngày** "
            f"(dự kiến cạn {depl_str}), trong khi thời gian giao hàng là {int(lead_days)} ngày. "
            f"Đề xuất nhập bổ sung tối thiểu **{silo_info['recommended_order_kg']:,.0f} kg** ({silo_info['recommended_bags_25kg']:,} bao 25 kg).",
            icon=":material/local_shipping:",
        )
    else:
        st.success(
            f"Tồn kho Silo đang an toàn cho toàn bộ chu kỳ **{int(horizon_days)} ngày tới** "
            f"(ước tính đủ dùng khoảng **{silo_info['days_remaining']} ngày**).",
            icon=":material/inventory:",
        )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Tổng cám {int(horizon_days)} ngày tới", f"{silo_info['total_horizon_feed_kg']:,.1f} kg", delta=f"~{int(np.ceil(silo_info['total_horizon_feed_kg'] / 25)):,} bao 25kg", delta_color="off", border=True, height="stretch")
    k2.metric("Số ngày Silo còn đáp ứng", f"{silo_info['days_remaining']} ngày", delta="Đặt ngay" if silo_info["need_reorder_now"] else "An toàn", delta_color="inverse" if silo_info["need_reorder_now"] else "normal", border=True, height="stretch")
    k3.metric("Đề xuất đặt thêm (+5%)", f"{silo_info['recommended_order_kg']:,.1f} kg", delta=f"{silo_info['recommended_bags_25kg']:,} bao 25 kg", delta_color="off", border=True, height="stretch")
    k4.metric("Giai đoạn cám kết thúc", str(full_df["feed_phase"].iloc[-1]).split(" ")[0], delta=f"Ngày tuổi {int(full_df['age_days'].iloc[-1])}", delta_color="off", border=True, height="stretch")

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 0},
            "dataset": {"source": full_df[["date", "predicted_feed_kg", "silo_balance_kg"]]},
            "xAxis": {"type": "category"},
            "yAxis": [
                {"type": "value", "name": "Cám ăn mỗi ngày (kg)"},
                {"type": "value", "name": "Tồn kho Silo (kg)"},
            ],
            "series": [
                {
                    "type": "bar",
                    "name": "Cám dự báo ngày (kg)",
                    "yAxisIndex": 0,
                    "encode": {"x": "date", "y": "predicted_feed_kg"},
                    "itemStyle": {"color": "#2a9d8f"},
                },
                {
                    "type": "line",
                    "name": "Tồn kho Silo còn lại (kg)",
                    "yAxisIndex": 1,
                    "smooth": True,
                    "encode": {"x": "date", "y": "silo_balance_kg"},
                    "itemStyle": {"color": "#e76f51"},
                },
            ],
        },
        height=360,
        key="echarts_silo_runway",
        alt=f"Biểu đồ dự báo nhu cầu thức ăn {int(horizon_days)} ngày tới và đường suy giảm tồn kho Silo theo từng ngày",
    )

    disp_cols = [
        "date",
        "age_days",
        "feed_phase",
        "flock_size",
        "avg_weight_g",
        "temperature_c",
        "thi",
        "thi_level",
        "predicted_feed_kg",
        "bags_25kg",
        "silo_balance_kg",
    ]
    st.dataframe(
        full_df[disp_cols],
        width="stretch",
        hide_index=True,
        alt="Bảng chi tiết dự báo chuỗi ngày tới, chuyển giai đoạn cám và số dư tồn kho Silo cuối mỗi ngày",
    )


def _render_ops_anomaly(predictor: FeedPredictor) -> None:
    """Sub-view 3 of Tab 4: Actual vs AI forecast anomaly detection & daily FCR check."""
    st.markdown("#### 🩺 Giám sát bất thường lượng ăn thực tế & Ước lượng FCR ngày")
    st.caption(
        "Nhập lượng cám thực tế trang trại đã cho đàn ăn hôm nay để đối chiếu với dự báo AI, "
        "phát hiện sớm dấu hiệu bỏ ăn do bệnh, tắc máng/nước uống hoặc stress nhiệt."
    )

    last_record, last_single = _get_base_single_record(predictor)
    ai_pred_kg = float(last_single["predicted_feed_kg"])
    ref_kg = float(last_single["reference_feed_kg"])
    flock_size = int(last_record["flock_size"])
    thi_val = float(last_single["thi"])

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.0, 1.0])
        actual_feed_kg = c1.number_input(
            "Lượng cám thực tế đã tiêu thụ hôm nay (kg)",
            min_value=0.0,
            max_value=8000.0,
            value=round(ai_pred_kg * 0.96, 1),
            step=20.0,
            key="ops_actual_feed_kg",
            help="Thử giảm mạnh xuống ~80% dự báo AI để xem hệ thống kích hoạt cảnh báo bỏ ăn bất thường.",
        )
        avg_w_today = c2.number_input(
            "Trọng lượng TB hôm nay (g)",
            min_value=35.0,
            max_value=4500.0,
            value=float(last_record["avg_weight_g"]),
            step=5.0,
            key="ops_anom_w_today",
        )
        prev_w = c3.number_input(
            "Trọng lượng TB hôm qua (g)",
            min_value=30.0,
            max_value=4500.0,
            value=float(last_record["prev_avg_weight_g"]),
            step=5.0,
            key="ops_anom_w_prev",
        )

    anomaly = predictor.check_intake_anomaly(
        predicted_feed_kg=ai_pred_kg,
        actual_feed_kg=float(actual_feed_kg),
        flock_size=flock_size,
        avg_weight_g=float(avg_w_today),
        prev_avg_weight_g=float(prev_w),
        thi=thi_val,
    )

    _render_diagnostic_alert(anomaly)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Thực tế vs Dự báo AI", f"{anomaly['actual_feed_kg']:,.1f} kg", delta=f"AI: {anomaly['predicted_feed_kg']:,.1f} kg", delta_color="off", border=True, height="stretch")
    m2.metric("Chênh lệch tiêu thụ", f"{anomaly['deviation_kg']:+,.1f} kg", delta=f"{anomaly['deviation_pct']:+.1f}%", border=True, height="stretch")
    m3.metric("Định mức thực tế / con", f"{anomaly['actual_per_bird_g']:.1f} g/con", delta=f"AI: {anomaly['predicted_per_bird_g']:.1f} g/con", delta_color="off", border=True, height="stretch")
    fcr_str = f"{anomaly['daily_fcr']:.2f}" if anomaly["daily_fcr"] is not None else "N/A"
    m4.metric("FCR ngày ước tính", fcr_str, delta=f"Tăng trọng: {anomaly['daily_gain_g']:.1f} g/con", delta_color="off", border=True, height="stretch")

    comp_df = pd.DataFrame(
        {
            "Nguồn đối chiếu": ["Thực tế trang trại", "Dự báo AI (Random Forest)", "Định mức chuẩn giống"],
            "Lượng thức ăn (kg)": [anomaly["actual_feed_kg"], anomaly["predicted_feed_kg"], ref_kg],
        }
    )
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": comp_df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "name": "Lượng thức ăn (kg)"},
            "series": [
                {
                    "type": "bar",
                    "name": "Lượng thức ăn (kg)",
                    "encode": {"x": "Nguồn đối chiếu", "y": "Lượng thức ăn (kg)"},
                    "barMaxWidth": 64,
                    "label": {"show": True, "position": "top"},
                    "itemStyle": {"color": "#1b365d"},
                }
            ],
        },
        height=320,
        key="echarts_anomaly_compare",
        alt=f"Biểu đồ cột so sánh lượng cám thực tế {anomaly['actual_feed_kg']:,.1f} kg với dự báo AI {anomaly['predicted_feed_kg']:,.1f} kg",
    )


def _render_ops_economics(predictor: FeedPredictor) -> None:
    """Sub-view 4 of Tab 4: Whole-batch FCR, tiered phase feed cost & net profit simulator."""
    st.markdown("#### 💰 Mô phỏng Kinh tế, FCR Toàn lứa & Điểm hòa vốn")

    has_uploaded_batch = "last_batch_result" in st.session_state and not st.session_state["last_batch_result"].empty
    batch_df = (
        st.session_state["last_batch_result"]
        if has_uploaded_batch
        else get_default_sample_batch_forecast()
    )
    batch_name = st.session_state.get("last_batch_name", "Dữ liệu mẫu 45 ngày (DEMO_BATCH_01)")
    st.caption(f"Đang phân tích hiệu quả kinh tế trên lứa nuôi: **`{batch_name}`** (`{len(batch_df)}` ngày).")

    with st.container(border=True):
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        starter_p = c1.number_input("Giá Starter (đ/kg)", min_value=8000, max_value=30000, value=15000, step=500, key="econ_starter")
        grower_p = c2.number_input("Giá Grower (đ/kg)", min_value=8000, max_value=30000, value=13800, step=500, key="econ_grower")
        finisher_p = c3.number_input("Giá Finisher (đ/kg)", min_value=8000, max_value=30000, value=12800, step=500, key="econ_finisher")
        live_p = c4.number_input("Giá gà hơi (đ/kg)", min_value=25000, max_value=90000, value=52000, step=1000, key="econ_live_price")
        chick_p = c5.number_input("Con giống (đ/con)", min_value=5000, max_value=35000, value=16000, step=1000, key="econ_chick_price")
        overhead_p = c6.number_input("Thuốc/điện (đ/con)", min_value=2000, max_value=30000, value=14000, step=1000, key="econ_overhead")

    econ = predictor.analyze_batch_economics(
        batch_df=batch_df,
        starter_price_vnd=float(starter_p),
        grower_price_vnd=float(grower_p),
        finisher_price_vnd=float(finisher_p),
        live_chicken_price_vnd=float(live_p),
        chick_price_vnd=float(chick_p),
        overhead_per_bird_vnd=float(overhead_p),
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("FCR toàn lứa (ước tính)", f"{econ['batch_fcr']:.3f}", delta=f"Xuất {econ['total_live_weight_kg']:,.0f} kg hơi", delta_color="off", border=True, height="stretch")
    k2.metric("Tổng chi phí cám", f"{econ['total_feed_cost_million_vnd']:,.2f} triệu đ", delta=f"{econ['feed_cost_per_kg_live_vnd']:,.0f} đ cám/kg hơi", delta_color="off", border=True, height="stretch")
    k3.metric("Doanh thu xuất chuồng", f"{econ['total_revenue_million_vnd']:,.2f} triệu đ", delta=f"{econ['harvest_birds']:,} con ({econ['survival_rate_pct']:.1f}% sống)", delta_color="off", border=True, height="stretch")
    k4.metric("Lợi nhuận ròng ước tính", f"{econ['net_profit_million_vnd']:+,.2f} triệu đ", delta=f"Biên LN: {econ['profit_margin_pct']:.1f}%", border=True, height="stretch")

    st.space("small")
    chart_c, tbl_c = st.columns([1.15, 1.0], gap="large")
    with chart_c:
        fin_df = pd.DataFrame(
            {
                "Hạng mục": ["Tiền cám (3 giai đoạn)", "Con giống", "Thuốc & Vận hành", "Lợi nhuận ròng"],
                "Giá trị (triệu VNĐ)": [
                    econ["total_feed_cost_million_vnd"],
                    econ["chick_cost_million_vnd"],
                    econ["overhead_cost_million_vnd"],
                    econ["net_profit_million_vnd"],
                ],
            }
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": fin_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "Triệu VNĐ"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Giá trị (triệu VNĐ)",
                        "encode": {"x": "Hạng mục", "y": "Giá trị (triệu VNĐ)"},
                        "barMaxWidth": 58,
                        "label": {"show": True, "position": "top"},
                        "itemStyle": {"color": "#2a9d8f"},
                    }
                ],
            },
            height=340,
            key="echarts_batch_economics",
            alt="Biểu đồ cơ cấu chi phí tiền cám, con giống, chi phí vận hành và lợi nhuận ròng của lứa nuôi",
        )
    with tbl_c:
        st.markdown("##### 📋 Phân rã tiêu thụ & chi phí theo 3 giai đoạn cám")
        phase_show = econ["phase_breakdown"][["phase_label", "num_days", "total_feed_kg", "bags_25kg", "cost_million_vnd"]].rename(
            columns={
                "phase_label": "Giai đoạn cám",
                "num_days": "Số ngày",
                "total_feed_kg": "Tổng cám (kg)",
                "bags_25kg": "Số bao 25kg",
                "cost_million_vnd": "Chi phí (triệu đ)",
            }
        )
        st.dataframe(
            phase_show,
            width="stretch",
            hide_index=True,
            alt="Bảng tổng hợp sản lượng, số bao 25kg và chi phí cám theo 3 giai đoạn Starter, Grower và Finisher",
        )


def _render_ops_what_if(predictor: FeedPredictor) -> None:
    """Sub-view 5 of Tab 4: Interactive What-If 1D sweep AND 2D Temperature x Humidity Heatmap."""
    st.markdown("#### 🌡️ Phân tích độ nhạy What-If 1D & Ma trận Nhiệt – Ẩm 2D")
    last_record, _ = _get_base_single_record(predictor)
    serializable_record = tuple(sorted((k, str(v) if k == "date" else v) for k, v in last_record.items()))

    sim_view = st.segmented_control(
        "Chọn chế độ mô phỏng:",
        options=["1d", "2d"],
        default="1d",
        required=True,
        format_func=lambda v: "📈 Đường độ nhạy 1 chiều (1D)" if v == "1d" else "🔥 Ma trận Nhiệt độ × Độ ẩm (Heatmap 2D)",
        key="what_if_dim_mode",
    )

    if sim_view == "1d":
        param_labels = {
            "temperature_c": "Nhiệt độ chuồng (°C): 16°C → 40°C",
            "humidity_pct": "Độ ẩm chuồng (%): 40% → 95%",
            "flock_size": "Quy mô đàn (con): 5.000 → 18.000 con",
        }
        vary_param = st.segmented_control(
            "Chọn yếu tố cần mô phỏng độ nhạy:",
            options=list(param_labels.keys()),
            default="temperature_c",
            required=True,
            format_func=lambda k: param_labels[k],
            key="what_if_vary_param",
        )

        if vary_param == "temperature_c":
            sweep_vals = tuple(float(x) for x in range(16, 42, 2))
            x_label = "Nhiệt độ (°C)"
        elif vary_param == "humidity_pct":
            sweep_vals = tuple(float(x) for x in range(40, 100, 5))
            x_label = "Độ ẩm (%)"
        else:
            sweep_vals = tuple(float(x) for x in range(5000, 19000, 1000))
            x_label = "Quy mô đàn (con)"

        sim_df = run_cached_what_if(serializable_record, vary_param=vary_param, values=sweep_vals)
        sim_df["param_label"] = sim_df["param_value"].astype(str)

        min_pred = float(sim_df["predicted_feed_kg"].min())
        max_pred = float(sim_df["predicted_feed_kg"].max())
        swing_kg = max_pred - min_pred
        danger_count = int((sim_df["thi"] >= float(predictor.config.thi_thresholds["alert_max"])).sum())

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Mức ăn thấp nhất", f"{min_pred:,.1f} kg", border=True, height="stretch")
        s2.metric("Mức ăn cao nhất", f"{max_pred:,.1f} kg", border=True, height="stretch")
        s3.metric("Biên độ dao động", f"{swing_kg:,.1f} kg", delta=f"{(swing_kg / max(max_pred, 1)) * 100:.1f}%", delta_color="off", border=True, height="stretch")
        s4.metric("Điểm kịch bản THI ≥ 78", f"{danger_count} / {len(sim_df)} mốc", border=True, height="stretch")

        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "dataset": {"source": sim_df[["param_label", "predicted_feed_kg", "thi"]]},
                "xAxis": {"type": "category", "name": x_label},
                "yAxis": [
                    {"type": "value", "name": "Cám dự báo (kg)"},
                    {"type": "value", "name": "Chỉ số THI"},
                ],
                "series": [
                    {
                        "type": "line",
                        "name": "Lượng cám dự báo (kg)",
                        "yAxisIndex": 0,
                        "smooth": True,
                        "encode": {"x": "param_label", "y": "predicted_feed_kg"},
                        "itemStyle": {"color": "#1b365d"},
                    },
                    {
                        "type": "line",
                        "name": "Chỉ số THI",
                        "yAxisIndex": 1,
                        "smooth": True,
                        "encode": {"x": "param_label", "y": "thi"},
                        "itemStyle": {"color": "#e76f51"},
                    },
                ],
            },
            height=380,
            key="echarts_what_if",
            alt=f"Biểu đồ đường mô phỏng độ nhạy lượng thức ăn dự báo và chỉ số THI theo {x_label}",
        )

        display_sim = sim_df.rename(
            columns={
                "param_value": x_label,
                "predicted_feed_kg": "Dự báo cám (kg)",
                "feed_per_bird_g": "Định mức (g/con)",
                "thi": "Chỉ số THI",
                "thi_level": "Cảnh báo THI",
                "delta_vs_base_kg": "Chênh vs hiện tại (kg)",
            }
        )[
            [x_label, "Dự báo cám (kg)", "Định mức (g/con)", "Chỉ số THI", "Cảnh báo THI", "Chênh vs hiện tại (kg)"]
        ]
        st.dataframe(
            display_sim,
            width="stretch",
            hide_index=True,
            alt=f"Bảng kết quả mô phỏng kịch bản What-If theo biến {x_label}",
        )
    else:
        temps = (18.0, 22.0, 26.0, 30.0, 34.0, 38.0)
        hums = (45.0, 55.0, 65.0, 75.0, 85.0, 95.0)
        grid_df = run_cached_2d_climate_grid(serializable_record, temperatures=temps, humidities=hums)
        metric_choice = st.segmented_control(
            "Chỉ số hiển thị trên bản đồ nhiệt:",
            options=["predicted_feed_kg", "thi"],
            default="predicted_feed_kg",
            required=True,
            format_func=lambda v: "Lượng thức ăn dự báo (kg)" if v == "predicted_feed_kg" else "Chỉ số stress nhiệt THI",
            key="heatmap_metric_choice",
        )
        temp_labels = [f"{t:.0f}°C" for t in temps]
        hum_labels = [f"{h:.0f}%" for h in hums]
        temp_idx = {round(t, 1): i for i, t in enumerate(temps)}
        hum_idx = {round(h, 1): j for j, h in enumerate(hums)}

        heat_points = [
            [temp_idx[r["temperature_c"]], hum_idx[r["humidity_pct"]], float(r[metric_choice])]
            for _, r in grid_df.iterrows()
        ]
        v_min = float(grid_df[metric_choice].min())
        v_max = float(grid_df[metric_choice].max())
        st.echarts_chart(
            {
                "tooltip": {"position": "top"},
                "grid": {"height": "70%", "top": "10%"},
                "xAxis": {"type": "category", "data": temp_labels, "name": "Nhiệt độ chuồng"},
                "yAxis": {"type": "category", "data": hum_labels, "name": "Độ ẩm (%)"},
                "visualMap": {
                    "min": round(v_min, 1),
                    "max": round(v_max, 1),
                    "calculable": True,
                    "orient": "horizontal",
                    "left": "center",
                    "bottom": "2%",
                },
                "series": [
                    {
                        "name": "Cám dự báo (kg)" if metric_choice == "predicted_feed_kg" else "THI",
                        "type": "heatmap",
                        "data": heat_points,
                        "label": {"show": True},
                    }
                ],
            },
            height=410,
            key="echarts_climate_heatmap",
            alt="Bản đồ nhiệt 2 chiều thể hiện tác động kết hợp của Nhiệt độ và Độ ẩm lên lượng thức ăn dự báo và chỉ số THI",
        )
        pivot_view = grid_df.pivot(index="humidity_pct", columns="temperature_c", values=metric_choice).reset_index()
        pivot_view.columns = ["Độ ẩm (%)"] + [f"{float(c):.0f}°C" for c in pivot_view.columns[1:]]
        st.dataframe(
            pivot_view,
            width="stretch",
            hide_index=True,
            alt="Bảng ma trận 2 chiều giá trị theo từng tổ hợp Độ ẩm (%) và Nhiệt độ (°C)",
        )


def _render_ops_model_arena(predictor: FeedPredictor) -> None:
    """Sub-view 6 of Tab 4: Live Multi-Model Arena comparing RF vs XGBoost vs LightGBM vs Ridge."""
    st.markdown("#### 🤖 Đấu trường Đa mô hình AI trên đúng đầu vào hiện tại (Tab 1)")
    st.caption(
        "Chạy song song các mô hình đã huấn luyện và đóng băng ở G2.3 / G3.2 (Random Forest, XGBoost, LightGBM, Ridge) "
        "trên cùng bộ thông số của Tab 1 để quan sát sự đồng thuận và phát hiện mô hình dự báo âm phi vật lý."
    )

    last_record, last_single = _get_base_single_record(predictor)
    shap_exp = predictor.explain_single_prediction(last_record)
    arena_df = predictor.compare_models_on_record(last_record)

    st.caption(
        f"Đầu vào đang đối chiếu: `{last_record['breed']}` | `{last_record['barn_id']}` | "
        f"Tuổi `{last_record['age_days']}` ngày | `{int(last_record['flock_size']):,}` con | "
        f"`{last_record['temperature_c']}°C` / `{last_record['humidity_pct']}%`."
    )

    if arena_df.empty:
        st.warning("Chưa tìm thấy các mô hình ứng viên để so sánh.")
        return

    neg_models = arena_df[arena_df["Dự báo thô (kg)"] <= 0]
    if not neg_models.empty:
        bad_names = ", ".join(neg_models["Mô hình"].tolist())
        st.error(
            f"**Phát hiện dự báo âm phi vật lý!** Các mô hình tuyến tính `{bad_names}` vừa dự báo giá trị `<= 0 kg` "
            f"trong khi mô hình chốt `Random Forest` vẫn giữ dự báo dương an toàn `{last_single['predicted_feed_kg']:,.2f} kg`.",
            icon=":material/report:",
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Mô hình chính (RF Tuned)", f"{last_single['predicted_feed_kg']:,.2f} kg", delta=f"80% CI: [{shap_exp['p10_kg']:,.0f} – {shap_exp['p90_kg']:,.0f}]", delta_color="off", border=True, height="stretch")
    c2.metric("Số mô hình tham gia", f"{len(arena_df)} mô hình", delta=f"{int((arena_df['Dự báo thô (kg)'] > 0).sum())} mô hình dự báo dương", delta_color="off", border=True, height="stretch")
    tree_only = arena_df[arena_df["Mô hình"].str.contains("Random Forest|XGBoost|LightGBM")]
    spread_kg = float(tree_only["Dự báo thô (kg)"].max() - tree_only["Dự báo thô (kg)"].min()) if len(tree_only) > 1 else 0.0
    c3.metric("Độ chênh nhóm Cây/Boosting", f"±{spread_kg / 2.0:,.1f} kg", delta=f"Biên độ: {spread_kg:,.1f} kg", delta_color="off", border=True, height="stretch")

    chart_df = arena_df[["Mô hình", "Dự báo thô (kg)"]].copy()
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": chart_df},
            "grid": {"left": "28%", "right": "8%", "top": "8%", "bottom": "12%"},
            "xAxis": {"type": "value", "name": "Lượng cám dự báo (kg)"},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "name": "Dự báo thô (kg)",
                    "encode": {"x": "Dự báo thô (kg)", "y": "Mô hình"},
                    "label": {"show": True, "position": "right"},
                    "itemStyle": {"color": "#2a9d8f"},
                }
            ],
        },
        height=320,
        key="echarts_model_arena",
        alt="Biểu đồ cột ngang so sánh lượng thức ăn dự báo của Random Forest, XGBoost, LightGBM và Ridge trên cùng dữ liệu",
    )
    st.dataframe(
        arena_df,
        width="stretch",
        hide_index=True,
        alt="Bảng chi tiết kết quả dự báo, tính hợp lệ sinh học và chênh lệch giữa các mô hình AI",
    )


def render_tab_operations(predictor: FeedPredictor) -> None:
    """Render Tab 4: Warehouse logistics, 7-day/Silo runway, anomaly/FCR, economics, What-If & Model Arena."""
    st.subheader("🏭 Quản lý Kho cám, Dự báo 7 ngày, Kinh tế lứa nuôi & Đấu trường AI")
    mode = st.segmented_control(
        "Chọn công cụ nghiệp vụ:",
        options=["logistics", "forecast_7d", "anomaly", "economics", "what_if", "model_arena"],
        default="logistics",
        required=True,
        format_func=lambda v: {
            "logistics": "📦 Kho & Bao cám",
            "forecast_7d": "📅 Dự báo 7 ngày & Silo",
            "anomaly": "🩺 Giám sát & FCR",
            "economics": "💰 Kinh tế & Lợi nhuận",
            "what_if": "🌡️ What-If 1D & 2D",
            "model_arena": "🤖 Đấu trường AI",
        }[v],
        key="ops_mode_selector",
    )
    st.space("small")

    if mode == "logistics":
        _render_ops_logistics(predictor)
    elif mode == "forecast_7d":
        _render_ops_forecast_silo(predictor)
    elif mode == "anomaly":
        _render_ops_anomaly(predictor)
    elif mode == "economics":
        _render_ops_economics(predictor)
    elif mode == "what_if":
        _render_ops_what_if(predictor)
    else:
        _render_ops_model_arena(predictor)


def render_tab_analytics(predictor: FeedPredictor) -> None:
    """Render Tab 5: Official Test evaluation (G4.1), SHAP/error analysis (G4.2), and 300-dpi gallery."""
    config = predictor.config
    meta = predictor.metadata
    test_report = load_json_report(str(config.g4_1_evaluation_json_path))
    g4_2_summary = load_json_report(str(config.g4_2_summary_json_path))

    st.subheader("📊 Hiệu năng mô hình, Giải thích SHAP & Phân tích dữ liệu")

    test_sum = test_report.get("test_summary", {})
    shift = test_report.get("generalization_shift", {})
    test_info = test_report.get("test_split_info", {})
    if test_sum:
        st.markdown(
            f"#### 🎯 Kết quả đánh giá chính thức trên Tập Test độc lập "
            f"({test_sum.get('num_samples', 225)} dòng — {test_info.get('num_batches', 5)} lứa cuối: "
            f"`{test_info.get('start_date', '')}` → `{test_info.get('end_date', '')}`)"
        )
        t1, t2, t3, t4 = st.columns(4)
        t1.metric(
            "Test RMSE",
            f"{test_sum['rmse']:.2f} kg",
            delta=f"{shift.get('rmse_diff_test_minus_val', 0.0):+.2f} kg vs Val",
            delta_color="inverse",
            border=True,
            height="stretch",
        )
        t2.metric(
            "Test MAE",
            f"{test_sum['mae']:.2f} kg",
            delta=f"{shift.get('mae_diff_test_minus_val', 0.0):+.2f} kg vs Val",
            delta_color="inverse",
            border=True,
            height="stretch",
        )
        t3.metric(
            "Test MAPE",
            f"{test_sum['mape']:.2f}%",
            delta=f"{shift.get('mape_diff_test_minus_val', 0.0):+.2f}% vs Val",
            delta_color="inverse",
            border=True,
            height="stretch",
        )
        t4.metric(
            "Test R²",
            f"{test_sum['r2']:.4f}",
            delta=f"{shift.get('r2_diff_test_minus_val', 0.0):+.4f} vs Val",
            border=True,
            height="stretch",
        )

    st.divider()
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
            st.dataframe(
                params_df,
                width="stretch",
                hide_index=True,
                alt="Bảng bộ siêu tham số tối ưu của mô hình Random Forest tìm được qua Optuna",
            )

    with c2:
        st.markdown("#### 📈 Tổng hợp chỉ số Train / 5-Fold CV / Validation / Test")
        metrics = meta.get("metrics", {})
        if metrics:
            summary_rows = [
                {"Chỉ số": "5-Fold GroupKFold CV RMSE (kg)", "Giá trị": f"{metrics.get('cv_rmse', 0.0):.4f}"},
                {"Chỉ số": "Train RMSE (kg)", "Giá trị": f"{metrics.get('train_rmse', 0.0):.4f}"},
                {"Chỉ số": "Validation RMSE / MAE (kg)", "Giá trị": f"{metrics.get('val_rmse', 0.0):.2f} / {metrics.get('val_mae', 0.0):.2f}"},
                {"Chỉ số": "Validation MAPE (%) / R²", "Giá trị": f"{metrics.get('val_mape', 0.0):.2f}% / {metrics.get('val_r2', 0.0):.4f}"},
                {"Chỉ số": "Overfit Gap (Val - Train RMSE, kg)", "Giá trị": f"{metrics.get('overfit_gap_rmse', 0.0):.2f}"},
            ]
            if test_sum:
                summary_rows.extend(
                    [
                        {"Chỉ số": "Test RMSE / MAE (kg)", "Giá trị": f"{test_sum['rmse']:.2f} / {test_sum['mae']:.2f}"},
                        {"Chỉ số": "Test MAPE (%) / R²", "Giá trị": f"{test_sum['mape']:.2f}% / {test_sum['r2']:.4f}"},
                        {"Chỉ số": "Test Min Pred / Max Error (kg)", "Giá trị": f"{test_sum['min_predicted_kg']:.2f} / {test_sum['max_error_kg']:.2f} (0 dự báo âm)"},
                    ]
                )
            st.dataframe(
                pd.DataFrame(summary_rows),
                width="stretch",
                hide_index=True,
                alt="Bảng tổng hợp chỉ số đánh giá qua các giai đoạn Train, CV, Validation và Test",
            )

    st.divider()
    st.markdown("#### 🧪 Đối chiếu Validation vs Tập Test độc lập (G4.1)")
    g4_1_comp_df = load_csv_report(str(config.g4_1_comparison_csv_path))
    if not g4_1_comp_df.empty:
        st.dataframe(
            g4_1_comp_df,
            width="stretch",
            hide_index=True,
            alt="Bảng đối chiếu kết quả trên tập Validation và tập Test độc lập của 5 mô hình",
        )
    else:
        st.warning("Chưa tìm thấy tệp `reports/g4_1_test_comparison.csv`.")

    if test_report.get("breakdown_by_batch") and test_report.get("breakdown_by_growth_stage"):
        b_col1, b_col2 = st.columns(2, gap="large")
        with b_col1:
            st.markdown("##### Phân rã theo 5 lứa Test (`BATCH_021`–`BATCH_025`)")
            b_df = pd.DataFrame(test_report["breakdown_by_batch"])
            st.dataframe(
                b_df[["batch_id", "breed", "mean_flock_size", "rmse", "mae", "mape", "r2", "mean_bias_kg"]],
                width="stretch",
                hide_index=True,
                alt="Bảng phân rã độ chính xác của mô hình theo từng lứa nuôi trong tập Test",
            )
        with b_col2:
            st.markdown("##### Phân rã theo 4 giai đoạn sinh trưởng")
            s_df = pd.DataFrame(test_report["breakdown_by_growth_stage"])
            st.dataframe(
                s_df[["growth_stage", "num_samples", "rmse", "mae", "mape", "r2", "min_predicted_kg"]],
                width="stretch",
                hide_index=True,
                alt="Bảng phân rã độ chính xác của mô hình theo 4 giai đoạn tuổi gà trên tập Test",
            )

    st.divider()
    st.markdown("#### 🔍 Giải thích đặc trưng bằng SHAP & Phân tích Top lỗi dự báo (G4.2)")
    shap_col, err_col = st.columns([1.0, 1.25], gap="large")
    with shap_col:
        st.markdown("##### Xếp hạng tầm quan trọng đặc trưng (SHAP / Permutation / Impurity)")
        shap_imp_df = load_csv_report(str(config.g4_2_feature_importance_path))
        if not shap_imp_df.empty:
            st.dataframe(
                shap_imp_df.head(12),
                width="stretch",
                hide_index=True,
                alt="Bảng xếp hạng Top 12 đặc trưng quan trọng nhất theo SHAP, Permutation và Impurity",
            )
        else:
            st.warning("Chưa tìm thấy tệp `reports/g4_2_feature_importance.csv`.")

    with err_col:
        st.markdown("##### Top 10 mẫu sai số lớn nhất trên tập Test")
        top_err_df = load_csv_report(str(config.g4_2_top_errors_path))
        if not top_err_df.empty:
            err_mode = st.segmented_control(
                "Chọn bảng xếp hạng sai số:",
                options=["top_10_abs_error_kg", "top_10_pct_error"],
                default="top_10_abs_error_kg",
                required=True,
                format_func=lambda v: "Top 10 sai số tuyệt đối (kg)" if v == "top_10_abs_error_kg" else "Top 10 sai số phần trăm (%)",
                key="analytics_err_mode",
            )
            err_subset = top_err_df[top_err_df["rank_type"] == err_mode]
            err_cols = [
                c
                for c in (
                    "error_rank",
                    "batch_id",
                    "age_days",
                    "flock_size",
                    "actual_feed_kg",
                    "predicted_feed_kg",
                    "abs_error_kg",
                    "pct_error",
                    "error_cause_detail",
                )
                if c in err_subset.columns
            ]
            st.dataframe(
                err_subset[err_cols],
                width="stretch",
                hide_index=True,
                alt="Bảng Top 10 mẫu có sai số dự báo lớn nhất trên tập Test kèm nguyên nhân",
            )
        else:
            st.warning("Chưa tìm thấy tệp `reports/g4_2_top_errors.csv`.")

    recs = g4_2_summary.get("improvement_recommendations", [])
    if recs:
        with st.expander("💡 Đề xuất cải tiến kỹ thuật từ phân tích lỗi G4.2"):
            for idx, rec in enumerate(recs, start=1):
                st.markdown(f"{idx}. {rec}")

    g3_exp = st.expander("⚖️ Xem lại bảng so sánh G3.1 (Mặc định) & G3.2 (Trước vs Sau Optuna)", on_change="rerun")
    if g3_exp.open:
        with g3_exp:
            st.markdown("**So sánh 5 mô hình ở tham số mặc định (G3.1)**")
            g3_1_df = load_csv_report(str(config.g3_1_comparison_csv_path))
            if not g3_1_df.empty:
                st.dataframe(
                    g3_1_df,
                    width="stretch",
                    hide_index=True,
                    alt="Bảng đối chiếu 5 mô hình ở cấu hình tham số mặc định G3.1",
                )

            st.markdown("**So sánh Trước (G3.1) vs Sau tối ưu Optuna (G3.2)**")
            g3_2_df = load_csv_report(str(config.g3_2_comparison_csv_path))
            if not g3_2_df.empty:
                cols_to_show = [c for c in g3_2_df.columns if c != "best_params_json"]
                st.dataframe(
                    g3_2_df[cols_to_show],
                    width="stretch",
                    hide_index=True,
                    alt="Bảng đối chiếu hiệu năng trước và sau khi tinh chỉnh Optuna G3.2",
                )

    st.divider()
    st.markdown("#### 🖼️ Thư viện trọn bộ biểu đồ phân tích & đánh giá (G2.1 → G4.2, 300 dpi)")
    available_figs = [
        (title, config.reports_figures_dir / fname, caption)
        for title, fname, caption in REPORT_FIGURES
        if (config.reports_figures_dir / fname).exists()
    ]
    if not available_figs:
        st.info("Chưa có biểu đồ nào trong `reports/figures/`.")
        return

    selected_title = st.selectbox(
        f"Chọn biểu đồ để phóng lớn chi tiết ({len(available_figs)} biểu đồ sẵn có):",
        options=[item[0] for item in available_figs],
        key="analytics_fig_select",
    )
    for title, path, caption in available_figs:
        if title == selected_title:
            st.image(str(path), caption=f"{title} — {caption}", width="stretch", alt=f"{title}: {caption}")
            break

    grid_exp = st.expander("🗂️ Xem toàn bộ thư viện biểu đồ theo dạng lưới", on_change="rerun")
    if grid_exp.open:
        with grid_exp:
            for idx in range(0, len(available_figs), 2):
                cols = st.columns(2)
                for col, (title, path, caption) in zip(cols, available_figs[idx : idx + 2]):
                    col.markdown(f"**{title}**")
                    col.image(str(path), caption=caption, width="stretch", alt=f"{title}: {caption}")


def main() -> None:
    """Launch the Chicken Feed Consumption Forecasting Streamlit application."""
    st.set_page_config(
        page_title="Dự báo Lượng Thức Ăn Trang Trại Gà",
        page_icon="🐔",
        layout="wide",
    )

    try:
        predictor = load_predictor()
        history_store = load_history_store()
    except FileNotFoundError as exc:
        st.error(
            f"Không tìm thấy tệp mô hình đã huấn luyện: {exc}. "
            "Vui lòng chạy `python -m src.model_trainer` để huấn luyện mô hình trước."
        )
        return

    render_sidebar(predictor)

    st.title("🐔 Hệ Thống Dự Báo & Quản Lý Thức Ăn Trang Trại Gà")
    st.caption(
        "Ứng dụng Machine Learning hỗ trợ dự báo hằng ngày, điều phối đa chuồng BARN_A–E, dự báo 7 ngày & tồn kho Silo, "
        "kinh tế/FCR lứa nuôi, mô phỏng What-If 2D và cảnh báo stress nhiệt (THI)."
    )

    tab_single, tab_multi, tab_batch, tab_ops, tab_analytics = st.tabs(
        [
            "🎯 Dự báo đơn lẻ",
            "🏘️ Tổng quan Đa chuồng",
            "📂 Dự báo hàng loạt (CSV)",
            "🏭 Kho cám, Kinh tế & What-If",
            "📊 Hiệu năng mô hình & EDA",
        ]
    )

    with tab_single:
        render_tab_single(predictor, history_store)
    with tab_multi:
        render_tab_multi_barn(predictor)
    with tab_batch:
        render_tab_batch(predictor)
    with tab_ops:
        render_tab_operations(predictor)
    with tab_analytics:
        render_tab_analytics(predictor)


if __name__ == "__main__":
    main()
