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
