"""Unit tests for FeedPredictor inference, THI alerts, and train-serving consistency."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import ProjectConfig
from src.data_processor import FeedDataProcessor
from src.predictor import FarmHistoryStore, FeedPredictor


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


def test_multi_barn_overview_and_totals() -> None:
    predictor = FeedPredictor()
    barns_df = FeedPredictor.create_default_multi_barn_df("2025-05-10")
    assert len(barns_df) == 5
    assert list(barns_df["barn_id"]) == ["BARN_A", "BARN_B", "BARN_C", "BARN_D", "BARN_E"]

    out = predictor.predict_multi_barn_today(barns_df, bag_weight_kg=25.0, price_per_kg_vnd=13500.0, safety_buffer_pct=5.0)
    res_df = out["barns_df"]
    summary = out["summary"]
    assert len(res_df) == 5
    assert (res_df["predicted_feed_kg"] > 0.0).all()
    assert summary["total_predicted_kg"] == pytest.approx(float(res_df["predicted_feed_kg"].sum()), abs=0.05)
    assert summary["total_bags"] == int(res_df["bags_needed"].sum())
    assert summary["alert_barns"] >= 1  # BARN_D is 32.8C / 76% RH -> THI >= 78


def test_forecast_next_days_and_silo_runway() -> None:
    predictor = FeedPredictor()
    base = {
        "date": "2025-05-01",
        "barn_id": "BARN_B",
        "breed": "Ross 308",
        "age_days": 12,
        "flock_size": 11400,
        "mortality_count": 10,
        "avg_weight_g": 370.0,
        "prev_avg_weight_g": 325.0,
        "temperature_c": 26.5,
        "humidity_pct": 66.0,
        "lighting_hours": 19.0,
        "feed_lag_1": 620.0,
        "feed_rolling_mean_3d": 570.0,
    }
    fwd_df = predictor.forecast_next_days(base, horizon_days=7, temp_delta_c=3.0, humidity_delta_pct=4.0)
    assert len(fwd_df) == 7
    assert (fwd_df["predicted_feed_kg"] > 0.0).all()
    # Age crosses day 14 -> phase transitions from Starter to Grower
    assert "Starter" in fwd_df["feed_phase"].iloc[0]
    assert "Grower" in fwd_df["feed_phase"].iloc[-1]

    low_silo = predictor.evaluate_silo_runway(silo_stock_kg=1500.0, forecast_df=fwd_df, reorder_lead_days=2)
    assert low_silo["need_reorder_now"] is True
    assert low_silo["depletion_date"] is not None
    assert low_silo["recommended_bags_25kg"] > 0

    high_silo = predictor.evaluate_silo_runway(silo_stock_kg=25000.0, forecast_df=fwd_df, reorder_lead_days=2)
    assert high_silo["need_reorder_now"] is False
    assert high_silo["depletion_date"] is None


def test_analyze_batch_economics_and_fcr() -> None:
    predictor = FeedPredictor()
    batch_out = predictor.predict_batch(FeedPredictor.create_sample_batch_df())
    econ = FeedPredictor.analyze_batch_economics(batch_out)
    assert 1.3 <= econ["batch_fcr"] <= 2.2
    assert econ["total_live_weight_kg"] > 20000.0
    assert econ["total_revenue_million_vnd"] > econ["total_feed_cost_million_vnd"]
    assert len(econ["phase_breakdown"]) == 3
    assert set(econ["phase_breakdown"]["phase_key"]) == {"starter", "grower", "finisher"}


def test_simulate_2d_climate_grid_and_feeding_order() -> None:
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
    grid_df = predictor.simulate_2d_climate_grid(base, temperatures=(20.0, 30.0, 38.0), humidities=(50.0, 80.0))
    assert len(grid_df) == 6
    assert (grid_df["predicted_feed_kg"] > 0.0).all()
    assert grid_df.loc[grid_df["temperature_c"] == 38.0, "thi"].max() > grid_df.loc[grid_df["temperature_c"] == 20.0, "thi"].max()

    res = predictor.predict_single(base)
    log = FeedPredictor.build_daily_feeding_order_markdown(base, res, FeedPredictor.plan_feed_logistics(res["predicted_feed_kg"], 11100))
    assert "PHIẾU LỆNH CẤP CÁM" in log
    assert "BARN_B" in log


def test_farm_history_store_sqlite(tmp_path) -> None:
    store = FarmHistoryStore(db_path=tmp_path / "test_history.db")
    row_id = store.add_entry(
        {
            "Ngày": "2025-05-10",
            "Chuồng": "BARN_A",
            "Giống": "Ross 308",
            "Tuổi (ngày)": 21,
            "Đàn (con)": 11200,
            "Nhiệt độ (°C)": 26.0,
            "Độ ẩm (%)": 68.0,
            "THI": 74.5,
            "Cảnh báo THI": "Stress nhẹ",
            "Dự báo (kg)": 1120.5,
            "Bao 25kg (+5%)": 48,
            "Định mức (g/con)": 100.0,
        }
    )
    df = store.list_entries()
    assert len(df) == 1
    assert int(df["ID"].iloc[0]) == row_id
    store.delete_entry(row_id)
    assert store.list_entries().empty


def test_explain_single_prediction_shap_and_confidence_band() -> None:
    predictor = FeedPredictor()
    rec = {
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
    pred = predictor.predict_single(rec)
    exp = predictor.explain_single_prediction(rec)

    assert len(exp["contributions"]) == 19
    assert exp["predicted_feed_kg"] == pytest.approx(pred["predicted_feed_kg"], abs=0.2)
    assert exp["base_value_kg"] + float(exp["contributions"]["shap_kg"].sum()) == pytest.approx(
        exp["predicted_feed_kg"], abs=0.25
    )
    assert exp["p10_kg"] <= exp["p50_kg"] <= exp["p90_kg"]
    assert exp["std_kg"] >= 0.0


def test_feeding_and_water_schedule_heat_adaptation() -> None:
    cool = FeedPredictor.compute_feeding_and_water_schedule(
        predicted_feed_kg=1800.0,
        flock_size=11000,
        temperature_c=23.0,
        thi=69.0,
    )
    assert list(cool["schedule_df"]["Tỷ lệ (%)"]) == [25.0, 25.0, 25.0, 25.0]
    assert cool["water_feed_ratio"] == pytest.approx(1.85, abs=0.01)

    hot = FeedPredictor.compute_feeding_and_water_schedule(
        predicted_feed_kg=1600.0,
        flock_size=11000,
        temperature_c=37.0,
        thi=88.5,
    )
    # Under heat stress, noon meal drops to 10% and early morning rises to 35%
    assert list(hot["schedule_df"]["Tỷ lệ (%)"]) == [35.0, 10.0, 30.0, 25.0]
    assert hot["water_feed_ratio"] > cool["water_feed_ratio"]
    assert hot["water_per_bird_ml"] > 200.0


def test_compare_models_on_record_and_batch_actuals_eval() -> None:
    predictor = FeedPredictor()
    day1_rec = {
        "date": "2025-05-01",
        "barn_id": "BARN_A",
        "breed": "Ross 308",
        "age_days": 1,
        "flock_size": 11000,
        "mortality_count": 10,
        "avg_weight_g": 45.0,
        "prev_avg_weight_g": 45.0,
        "temperature_c": 32.0,
        "humidity_pct": 65.0,
        "lighting_hours": 23.0,
        "feed_lag_1": 0.0,
        "feed_rolling_mean_3d": 0.0,
    }
    arena = predictor.compare_models_on_record(day1_rec)
    assert not arena.empty
    assert "Random Forest" in arena["Mô hình"].iloc[0]

    # Auto-evaluation on Test batch BATCH_023 when features dataset is present
    feat_path = ProjectConfig().features_data_path
    if feat_path.exists():
        df = pd.read_csv(feat_path)
        b23 = df[df["batch_id"] == "BATCH_023"].copy()
        batch_out = predictor.predict_batch(b23)
        eval_out = FeedPredictor.evaluate_uploaded_batch_actuals(batch_out)
        assert eval_out is not None
        assert eval_out["num_rows"] == 45
        assert eval_out["metrics"]["r2"] > 0.98
        assert len(eval_out["top5_errors"]) == 5


def test_streamlit_app_ui_and_operations_tabs() -> None:
    from streamlit.testing.v1 import AppTest

    config = ProjectConfig()
    app_path = config.root_dir / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20).run()

    assert not at.exception
    assert not at.error
    # Sidebar Test RMSE/MAE should show crisp numbers without "..." truncation
    sidebar_vals = [m.value for m in at.sidebar.metric]
    assert all("..." not in v for v in sidebar_vals)

    # Multi-barn data_editor should load all 5 barns cleanly
    assert len(at.dataframe) >= 1

    # Tab 1 detail segmented view: Local SHAP waterfall & Adaptive 4-shift feeding schedule
    at.segmented_control(key="single_detail_view").set_value("shap").run()
    assert not at.exception
    at.segmented_control(key="single_detail_view").set_value("schedule").run()
    assert not at.exception
    at.segmented_control(key="single_detail_view").set_value("curve").run()
    assert not at.exception

    # Save current single forecast to comparison history + SQLite, then clear to keep DB clean
    at.button(key="btn_save_history").click().run()
    assert not at.exception
    assert len(at.session_state["forecast_history"]) == 1
    at.button(key="btn_clear_history").click().run()
    assert not at.exception

    # Switch Tab 4 modes -> forecast_7d, anomaly, economics, what_if (1D & 2D Heatmap), model_arena
    at.segmented_control(key="ops_mode_selector").set_value("forecast_7d").run()
    assert not at.exception
    assert len(at.echarts_chart) >= 2  # Multi-barn + Silo runway

    at.segmented_control(key="ops_mode_selector").set_value("anomaly").run()
    assert not at.exception

    at.segmented_control(key="ops_mode_selector").set_value("economics").run()
    assert not at.exception

    at.segmented_control(key="ops_mode_selector").set_value("what_if").run()
    assert not at.exception
    at.segmented_control(key="what_if_vary_param").set_value("flock_size").run()
    assert not at.exception
    at.segmented_control(key="what_if_dim_mode").set_value("2d").run()
    assert not at.exception

    at.segmented_control(key="ops_mode_selector").set_value("model_arena").run()
    assert not at.exception

    # Trigger Tab 3 built-in Test batch with actuals (BATCH_023) to verify auto backtesting
    at.checkbox(key="batch_use_test_actuals").check().run()
    assert not at.exception
    assert "last_batch_result" in at.session_state
    assert len(at.session_state["last_batch_result"]) == 45


def test_desktop_app_launcher_prerequisites() -> None:
    import launch_desktop_app

    assert launch_desktop_app.APP_SCRIPT.is_file()
    assert launch_desktop_app.ICON_ICO.is_file()
    port = launch_desktop_app.find_free_port(preferred=8510)
    assert isinstance(port, int) and port > 0
    assert launch_desktop_app.launch_desktop_app(check_only=True) == 0

