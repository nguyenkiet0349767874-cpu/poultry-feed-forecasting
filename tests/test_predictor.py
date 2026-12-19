"""Unit tests for FeedPredictor inference, THI alerts, and train-serving consistency."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import ProjectConfig
from src.data_processor import FeedDataProcessor
from src.predictor import FeedPredictor


def test_predictor_loads_model_and_metadata() -> None:
    config = ProjectConfig()
    predictor = FeedPredictor(config=config)

    assert predictor.model is not None
    assert predictor.metadata["best_model_name"] == "Random Forest"
    assert len(predictor.feature_columns) == 19
    assert predictor.feature_columns == [
        *config.engineered_numeric_features,
        *config.categorical_features,
    ]


def test_thi_classification_levels() -> None:
    predictor = FeedPredictor()

    normal = predictor.classify_thi(68.5)
    assert normal["thi_level"] == "Bình thường"
    assert normal["thi_color"] == "green"
    assert len(normal["thi_recommendation"]) > 10

    mild = predictor.classify_thi(74.0)
    assert mild["thi_level"] == "Stress nhẹ"
    assert mild["thi_color"] == "yellow"

    moderate = predictor.classify_thi(80.5)
    assert moderate["thi_level"] == "Stress trung bình"
    assert moderate["thi_color"] == "orange"

    danger = predictor.classify_thi(86.0)
    assert danger["thi_level"] == "Nguy hiểm"
    assert danger["thi_color"] == "red"


def test_predict_single_train_serving_consistency() -> None:
    config = ProjectConfig()
    predictor = FeedPredictor(config=config)
    processor = FeedDataProcessor(config=config)

    _, val_df, _ = processor.load_train_val_splits()
    batch_df = val_df[val_df["batch_id"] == "BATCH_018"].sort_values("age_days").reset_index(drop=True)

    # Pick day 20 (idx 19) and supply only raw serving fields + prior day weight & lags
    prev_row = batch_df.iloc[18]
    curr_row = batch_df.iloc[19]
    record = {
        "date": curr_row["date"],
        "batch_id": curr_row["batch_id"],
        "barn_id": curr_row["barn_id"],
        "breed": curr_row["breed"],
        "age_days": int(curr_row["age_days"]),
        "flock_size": int(curr_row["flock_size"]),
        "mortality_count": int(curr_row["mortality_count"]),
        "avg_weight_g": float(curr_row["avg_weight_g"]),
        "prev_avg_weight_g": float(prev_row["avg_weight_g"]),
        "temperature_c": float(curr_row["temperature_c"]),
        "humidity_pct": float(curr_row["humidity_pct"]),
        "lighting_hours": float(curr_row["lighting_hours"]),
        "feed_lag_1": float(curr_row["feed_lag_1"]),
        "feed_rolling_mean_3d": float(curr_row["feed_rolling_mean_3d"]),
    }

    result = predictor.predict_single(record)

    # Verify all 19 engineered features match training dataset identically
    for col in predictor.feature_columns:
        served_val = result["engineered_features"][col]
        train_val = curr_row[col]
        if isinstance(train_val, str):
            assert served_val == train_val
        else:
            assert float(served_val) == pytest.approx(float(train_val), abs=1e-4)

    # Verify prediction matches direct pipeline inference identically
    direct_model = joblib.load(config.best_model_path)
    expected_kg = round(float(direct_model.predict(batch_df.iloc[[19]][predictor.feature_columns])[0]), 2)
    assert result["predicted_feed_kg"] == pytest.approx(expected_kg, abs=0.01)
    assert result["predicted_feed_kg"] > 0.0
    assert result["feed_per_bird_g"] > 0.0
    assert result["reference_feed_kg"] > 0.0


def test_predict_single_heatwave_alert() -> None:
    predictor = FeedPredictor()
    res = predictor.predict_single(
        {
            "date": "2025-07-10",
            "barn_id": "BARN_C",
            "breed": "Cobb 500",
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
        }
    )
    assert res["predicted_feed_kg"] > 0.0
    assert res["thi"] >= 84.0
    assert res["thi_level"] == "Nguy hiểm"
    assert res["thi_color"] == "red"


def test_predict_batch_with_lags_and_recursive_fallback() -> None:
    predictor = FeedPredictor()
    sample_df = FeedPredictor.create_sample_batch_df()

    # Mode 1: Batch CSV with explicit lags
    out_with_lags = predictor.predict_batch(sample_df)
    assert len(out_with_lags) == 45
    assert not out_with_lags["predicted_feed_kg"].isna().any()
    assert (out_with_lags["predicted_feed_kg"] > 0.0).all()
    assert {"predicted_feed_kg", "feed_per_bird_g", "reference_feed_kg", "thi", "thi_level"}.issubset(
        out_with_lags.columns
    )
    # Injected heatwave days 29-34 should trigger THI >= 78
    assert (out_with_lags["thi"] >= 78.0).any()

    # Mode 2: Batch CSV without lag columns (recursive day-by-day forecast)
    no_lag_df = sample_df.drop(columns=["feed_lag_1", "feed_rolling_mean_3d"])
    out_recursive = predictor.predict_batch(no_lag_df)
    assert len(out_recursive) == 45
    assert not out_recursive["predicted_feed_kg"].isna().any()
    assert (out_recursive["predicted_feed_kg"] > 0.0).all()
    assert out_recursive["predicted_feed_kg"].iloc[-1] > out_recursive["predicted_feed_kg"].iloc[0]

    # Validation check for missing required column
    with pytest.raises(ValueError):
        predictor.predict_batch(sample_df.drop(columns=["temperature_c"]))


def test_plan_feed_logistics_single_and_batch() -> None:
    predictor = FeedPredictor()

    # Single-day logistics check: 1996.05 kg * 1.05 = 2095.8525 kg -> ceil(2095.85/25) = 84 bags
    single_plan = predictor.plan_feed_logistics(
        total_feed_kg=1996.05,
        flock_size=11100,
        bag_weight_kg=25.0,
        price_per_kg_vnd=13500.0,
        safety_buffer_pct=5.0,
    )
    assert single_plan["planned_feed_kg"] == pytest.approx(2095.85, abs=0.02)
    assert single_plan["bags_needed"] == 84
    assert single_plan["estimated_cost_vnd"] > 0
    assert single_plan["weekly_schedule"].empty

    # Batch 45-day logistics schedule check (Weeks 1..7)
    batch_out = predictor.predict_batch(FeedPredictor.create_sample_batch_df())
    batch_plan = predictor.plan_feed_logistics(
        total_feed_kg=float(batch_out["predicted_feed_kg"].sum()),
        flock_size=int(batch_out["flock_size"].iloc[0]),
        bag_weight_kg=25.0,
        price_per_kg_vnd=14000.0,
        safety_buffer_pct=5.0,
        batch_df=batch_out,
    )
    weekly = batch_plan["weekly_schedule"]
    assert len(weekly) == 7
    assert int(weekly["num_days"].sum()) == 45
    assert int(weekly["bags_needed"].sum()) >= batch_plan["bags_needed"]

    with pytest.raises(ValueError):
        predictor.plan_feed_logistics(total_feed_kg=-10.0, flock_size=1000)


def test_check_intake_anomaly_and_fcr() -> None:
    # Normal intake
    ok = FeedPredictor.check_intake_anomaly(
        predicted_feed_kg=2000.0,
        actual_feed_kg=1960.0,
        flock_size=11000,
        avg_weight_g=2280.0,
        prev_avg_weight_g=2182.0,
        thi=70.0,
    )
    assert ok["status_color"] == "green"
    assert ok["deviation_pct"] == pytest.approx(-2.0, abs=0.01)
    assert ok["daily_fcr"] is not None and 1.5 <= ok["daily_fcr"] <= 2.5

    # Sharp drop without heat stress -> Red anomaly
    red = FeedPredictor.check_intake_anomaly(
        predicted_feed_kg=2000.0,
        actual_feed_kg=1600.0,
        flock_size=11000,
        avg_weight_g=2240.0,
        prev_avg_weight_g=2180.0,
        thi=70.0,
    )
    assert red["status_color"] == "red"
    assert "Bỏ ăn" in red["status_level"]

    # Sharp drop under severe heatwave -> Orange thermal stress
    heat = FeedPredictor.check_intake_anomaly(
        predicted_feed_kg=1800.0,
        actual_feed_kg=1450.0,
        flock_size=11000,
        avg_weight_g=2200.0,
        prev_avg_weight_g=2160.0,
        thi=84.5,
    )
    assert heat["status_color"] == "orange"
    assert "stress nhiệt" in heat["status_level"].lower()

    # Overconsumption
    high = FeedPredictor.check_intake_anomaly(
        predicted_feed_kg=1500.0,
        actual_feed_kg=1700.0,
        flock_size=10000,
        avg_weight_g=1800.0,
        prev_avg_weight_g=1720.0,
        thi=65.0,
    )
    assert high["status_color"] == "yellow"
    assert high["deviation_pct"] > 8.0


def test_simulate_what_if_sweeps() -> None:
    predictor = FeedPredictor()
    base = {
        "date": "2025-04-15",
        "barn_id": "BARN_B",
        "breed": "Ross 308",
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
    }
    sim_temp = predictor.simulate_what_if(base, vary_param="temperature_c", values=[18.0, 26.0, 38.0])
    assert len(sim_temp) == 3
    assert (sim_temp["predicted_feed_kg"] > 0.0).all()
    assert sim_temp.loc[2, "thi"] > sim_temp.loc[0, "thi"]

    sim_flock = predictor.simulate_what_if(base, vary_param="flock_size", values=[6000, 14000])
    assert sim_flock.loc[1, "predicted_feed_kg"] >= sim_flock.loc[0, "predicted_feed_kg"]

    with pytest.raises(ValueError):
        predictor.simulate_what_if(base, vary_param="invalid_col", values=[1.0])


def test_streamlit_app_ui_and_operations_tabs() -> None:
    from streamlit.testing.v1 import AppTest

    config = ProjectConfig()
    app_path = config.root_dir / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15).run()

    assert not at.exception
    assert not at.error
    # Sidebar Test RMSE/MAE should show crisp numbers without "..." truncation
    sidebar_vals = [m.value for m in at.sidebar.metric]
    assert all("..." not in v for v in sidebar_vals)

    # Save current single forecast to comparison history in Tab 1
    at.button(key="btn_save_history").click().run()
    assert not at.exception
    assert len(at.session_state["forecast_history"]) == 1

    # Switch Tab 3 mode -> anomaly detection & FCR
    at.segmented_control(key="ops_mode_selector").set_value("anomaly").run()
    assert not at.exception
    assert len(at.echarts_chart) >= 1

    # Switch Tab 3 mode -> What-If simulation & sweep flock_size
    at.segmented_control(key="ops_mode_selector").set_value("what_if").run()
    assert not at.exception
    at.segmented_control(key="what_if_vary_param").set_value("flock_size").run()
    assert not at.exception
    assert len(at.echarts_chart) >= 1

    # Trigger Tab 2 built-in 45-day demo batch
    at.checkbox(key="batch_use_demo").check().run()
    assert not at.exception
    assert "last_batch_result" in at.session_state
    assert len(at.session_state["last_batch_result"]) == 45

