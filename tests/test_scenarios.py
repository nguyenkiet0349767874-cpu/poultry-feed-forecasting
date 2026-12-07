"""G4.2 Scenario & edge-case test suite for FeedPredictor and G4.2 analysis artifacts."""

import json

import numpy as np
import pandas as pd
import pytest

from src.config import ProjectConfig
from src.predictor import FeedPredictor


@pytest.fixture(scope="module")
def predictor() -> FeedPredictor:
    return FeedPredictor(config=ProjectConfig())


def test_scenario_01_day1_new_chicks(predictor: FeedPredictor) -> None:
    """Kịch bản 1: Gà con mới nhập chuồng (age_days=1, feed_lag_1=0.0)."""
    res = predictor.predict_single(
        {
            "date": "2025-03-01",
            "barn_id": "BARN_A",
            "breed": "Ross 308",
            "age_days": 1,
            "flock_size": 11000,
            "mortality_count": 10,
            "avg_weight_g": 54.0,
            "prev_avg_weight_g": 42.0,
            "temperature_c": 32.0,
            "humidity_pct": 62.0,
            "lighting_hours": 23.0,
            "feed_lag_1": 0.0,
            "feed_rolling_mean_3d": 0.0,
        }
    )
    assert np.isfinite(res["predicted_feed_kg"])
    assert res["predicted_feed_kg"] > 0.0
    assert res["engineered_features"]["feed_lag_1"] == pytest.approx(0.0)
    assert res["engineered_features"]["weight_gain_1d"] == pytest.approx(0.0)


def test_scenario_02_day7_ross308_standard(predictor: FeedPredictor) -> None:
    """Kịch bản 2: Gà con 7 ngày tuổi chuẩn sinh trưởng (Ross 308)."""
    res = predictor.predict_single(
        {
            "date": "2025-03-07",
            "barn_id": "BARN_A",
            "breed": "Ross 308",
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
        }
    )
    assert res["predicted_feed_kg"] > 250.0
    assert res["feed_per_bird_g"] > 20.0
    assert abs(res["diff_vs_reference_pct"]) < 35.0


def test_scenario_03_day35_cobb500_cool(predictor: FeedPredictor) -> None:
    """Kịch bản 3: Gà trưởng thành 35 ngày tuổi (Cobb 500) trong điều kiện mát mẻ."""
    res = predictor.predict_single(
        {
            "date": "2025-04-10",
            "barn_id": "BARN_B",
            "breed": "Cobb 500",
            "age_days": 35,
            "flock_size": 11000,
            "mortality_count": 7,
            "avg_weight_g": 2380.0,
            "prev_avg_weight_g": 2280.0,
            "temperature_c": 22.0,
            "humidity_pct": 60.0,
            "lighting_hours": 18.5,
            "feed_lag_1": 1880.0,
            "feed_rolling_mean_3d": 1850.0,
        }
    )
    assert res["predicted_feed_kg"] > 1400.0
    assert res["thi"] < 72.0
    assert res["thi_level"] == "Bình thường"
    assert res["thi_color"] == "green"


def test_scenario_04_day45_pre_harvest(predictor: FeedPredictor) -> None:
    """Kịch bản 4: Gà cận xuất chuồng 45 ngày tuổi tiêu thụ cao hơn tuần 1 và tuần 5."""
    common = {
        "date": "2025-04-20",
        "barn_id": "BARN_D",
        "breed": "Ross 308",
        "flock_size": 11000,
        "mortality_count": 10,
        "temperature_c": 21.5,
        "humidity_pct": 63.0,
        "lighting_hours": 20.5,
    }
    res_day7 = predictor.predict_single(
        {
            **common,
            "age_days": 7,
            "avg_weight_g": 175.0,
            "prev_avg_weight_g": 148.0,
            "feed_lag_1": 350.0,
            "feed_rolling_mean_3d": 325.0,
        }
    )
    res_day45 = predictor.predict_single(
        {
            **common,
            "age_days": 45,
            "avg_weight_g": 3210.0,
            "prev_avg_weight_g": 3130.0,
            "feed_lag_1": 2090.0,
            "feed_rolling_mean_3d": 2070.0,
        }
    )
    assert res_day45["predicted_feed_kg"] > res_day7["predicted_feed_kg"] * 4.0
    assert res_day45["predicted_feed_kg"] > 1700.0


def test_scenario_05_extreme_heatwave_alert(predictor: FeedPredictor) -> None:
    """Kịch bản 5: Nắng nóng cực đoan (38°C, độ ẩm 85%) kích hoạt cảnh báo THI mức Nguy hiểm."""
    res = predictor.predict_single(
        {
            "date": "2025-07-15",
            "barn_id": "BARN_C",
            "breed": "Cobb 500",
            "age_days": 34,
            "flock_size": 11000,
            "mortality_count": 25,
            "avg_weight_g": 2200.0,
            "prev_avg_weight_g": 2130.0,
            "temperature_c": 38.0,
            "humidity_pct": 85.0,
            "lighting_hours": 18.5,
            "feed_lag_1": 1550.0,
            "feed_rolling_mean_3d": 1650.0,
        }
    )
    assert res["predicted_feed_kg"] > 0.0
    assert res["thi"] >= 84.0
    assert res["thi_level"] == "Nguy hiểm"
    assert res["thi_color"] == "red"
    assert "KHẨN CẤP" in res["thi_recommendation"]


def test_scenario_06_winter_cold_week1(predictor: FeedPredictor) -> None:
    """Kịch bản 6: Trời lạnh mùa đông (16°C, độ ẩm 65%) ở tuần úm đầu tiên -> temp_deviation âm mạnh."""
    res = predictor.predict_single(
        {
            "date": "2025-01-12",
            "barn_id": "BARN_E",
            "breed": "Ross 308",
            "age_days": 5,
            "flock_size": 10500,
            "mortality_count": 15,
            "avg_weight_g": 125.0,
            "prev_avg_weight_g": 105.0,
            "temperature_c": 16.0,
            "humidity_pct": 65.0,
            "lighting_hours": 23.0,
            "feed_lag_1": 260.0,
            "feed_rolling_mean_3d": 220.0,
        }
    )
    assert res["predicted_feed_kg"] > 0.0
    assert res["optimal_temp_c"] > 29.0
    assert res["temp_deviation_c"] < -10.0


def test_scenario_07_small_vs_large_flock_monotonicity(predictor: FeedPredictor) -> None:
    """Kịch bản 7: Đàn quy mô lớn (15.000 con) có lượng cám dự báo cao hơn đàn nhỏ (5.000 con)."""
    base = {
        "date": "2025-05-10",
        "barn_id": "BARN_A",
        "breed": "Ross 308",
        "age_days": 28,
        "mortality_count": 8,
        "avg_weight_g": 1600.0,
        "prev_avg_weight_g": 1510.0,
        "temperature_c": 23.5,
        "humidity_pct": 65.0,
        "lighting_hours": 18.5,
    }
    small_res = predictor.predict_single(
        {**base, "flock_size": 5000, "feed_lag_1": 740.0, "feed_rolling_mean_3d": 720.0}
    )
    large_res = predictor.predict_single(
        {**base, "flock_size": 15000, "feed_lag_1": 2220.0, "feed_rolling_mean_3d": 2160.0}
    )
    assert small_res["predicted_feed_kg"] > 0.0
    assert large_res["predicted_feed_kg"] > small_res["predicted_feed_kg"]


def test_scenario_08_ross308_vs_cobb500_same_conditions(predictor: FeedPredictor) -> None:
    """Kịch bản 8: So sánh cùng điều kiện giữa 2 giống Ross 308 và Cobb 500."""
    common = {
        "date": "2025-04-12",
        "barn_id": "BARN_B",
        "age_days": 30,
        "flock_size": 11000,
        "mortality_count": 9,
        "avg_weight_g": 1820.0,
        "prev_avg_weight_g": 1725.0,
        "temperature_c": 23.0,
        "humidity_pct": 65.0,
        "lighting_hours": 18.5,
        "feed_lag_1": 1700.0,
        "feed_rolling_mean_3d": 1670.0,
    }
    ross_res = predictor.predict_single({**common, "breed": "Ross 308"})
    cobb_res = predictor.predict_single({**common, "breed": "Cobb 500"})

    assert ross_res["predicted_feed_kg"] > 0.0
    assert cobb_res["predicted_feed_kg"] > 0.0
    assert ross_res["reference_feed_kg"] != cobb_res["reference_feed_kg"]


def test_scenario_09_batch_csv_with_nans_and_unknown_barn(predictor: FeedPredictor) -> None:
    """Kịch bản 9: Batch CSV chứa NaN cảm biến/lag và mã chuồng lạ BARN_Z xử lý êm, không NaN."""
    batch_df = FeedPredictor.create_sample_batch_df(breed="Ross 308", barn_id="BARN_Z")
    batch_df.loc[4, "temperature_c"] = np.nan
    batch_df.loc[10, "humidity_pct"] = np.nan
    batch_df.loc[15, "avg_weight_g"] = np.nan
    batch_df.loc[20, "feed_lag_1"] = np.nan

    out_df = predictor.predict_batch(batch_df)
    assert len(out_df) == len(batch_df)
    assert (out_df["barn_id"] == "BARN_Z").all()
    assert not out_df["predicted_feed_kg"].isna().any()
    assert not out_df["thi"].isna().any()
    assert (out_df["predicted_feed_kg"] > 0.0).all()


def test_scenario_10_invalid_inputs_raise_value_error(predictor: FeedPredictor) -> None:
    """Kịch bản 10: Từ chối dữ liệu đầu vào bất hợp lệ bằng ValueError rõ ràng."""
    valid_record = {
        "date": "2025-04-12",
        "barn_id": "BARN_A",
        "breed": "Ross 308",
        "age_days": 20,
        "flock_size": 10000,
        "mortality_count": 5,
        "avg_weight_g": 950.0,
        "temperature_c": 25.0,
        "humidity_pct": 65.0,
        "lighting_hours": 19.0,
        "feed_lag_1": 1050.0,
    }

    # Negative flock_size
    with pytest.raises(ValueError, match="flock_size"):
        predictor.predict_single({**valid_record, "flock_size": -100})

    # Zero age_days
    with pytest.raises(ValueError, match="age_days"):
        predictor.predict_single({**valid_record, "age_days": 0})

    # Humidity > 100%
    with pytest.raises(ValueError, match="humidity_pct"):
        predictor.predict_single({**valid_record, "humidity_pct": 120.0})

    # Missing required column in predict_batch
    sample_df = FeedPredictor.create_sample_batch_df()
    with pytest.raises(ValueError, match="Thiếu các cột bắt buộc"):
        predictor.predict_batch(sample_df.drop(columns=["avg_weight_g"]))

    # Invalid negative flock_size inside predict_batch
    bad_batch = sample_df.copy()
    bad_batch.loc[0, "flock_size"] = -50
    with pytest.raises(ValueError, match="flock_size"):
        predictor.predict_batch(bad_batch)


def test_g4_2_shap_and_error_analysis_artifacts() -> None:
    """Xác minh đầy đủ báo cáo và biểu đồ 300 dpi của mục G4.2."""
    cfg = ProjectConfig()
    assert cfg.g4_2_feature_importance_path.exists()
    assert cfg.g4_2_top_errors_path.exists()
    assert cfg.g4_2_summary_json_path.exists()

    imp_df = pd.read_csv(cfg.g4_2_feature_importance_path)
    err_df = pd.read_csv(cfg.g4_2_top_errors_path)
    with open(cfg.g4_2_summary_json_path, encoding="utf-8") as f:
        summary = json.load(f)

    assert len(imp_df) >= 19
    assert not imp_df.isna().any().any()
    assert len(err_df) == 20  # Top 10 abs + Top 10 pct
    assert summary["total_test_samples"] == 225
    assert len(summary["error_cause_breakdown"]) >= 4

    for fig_name in (
        "07_shap_summary_importance.png",
        "07_shap_dependence_analysis.png",
        "07_error_analysis_breakdown.png",
    ):
        assert (cfg.reports_figures_dir / fig_name).exists()
