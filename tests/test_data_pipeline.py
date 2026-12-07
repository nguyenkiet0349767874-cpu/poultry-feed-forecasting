"""Unit tests for raw data generation, G2.2 cleaning pipeline, and sklearn preprocessing."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import ProjectConfig
from src.data_generator import PoultryDataGenerator
from src.data_processor import FeedDataProcessor


def test_generated_dataset_structure_and_anomalies(tmp_path: Path) -> None:
    config = ProjectConfig()
    generator = PoultryDataGenerator(config=config)
    out_csv = tmp_path / "test_raw.csv"

    df = generator.generate_dataset(
        num_batches=4,
        days_per_batch=15,
        missing_rate=0.05,
        outlier_rate=0.05,
        output_path=out_csv,
    )

    assert out_csv.exists()
    assert len(df) == 60
    assert list(df.columns) == config.required_columns

    processor = FeedDataProcessor(config=config)
    loaded = processor.load_raw_data(out_csv)
    processor.validate_schema(loaded)
    assert loaded["batch_id"].nunique() == 4
    assert loaded["age_days"].min() == 1
    assert loaded["age_days"].max() == 15
    assert loaded.isna().sum().sum() > 0


def test_cleaning_pipeline_zero_missing_and_valid_bounds(tmp_path: Path) -> None:
    config = ProjectConfig()
    processor = FeedDataProcessor(config=config)
    clean_csv = tmp_path / "poultry_feed_clean.csv"
    summary_json = tmp_path / "cleaning_summary.json"

    clean_df, summary = processor.run_cleaning_pipeline(
        output_path=clean_csv,
        summary_path=summary_json,
    )

    assert clean_csv.exists()
    assert summary_json.exists()
    assert len(clean_df) == summary["rows_before"] == summary["rows_after"]
    assert int(clean_df.isna().sum().sum()) == 0
    assert summary["total_outliers_detected"] > 0

    for col, (low, high) in config.physical_bounds.items():
        assert clean_df[col].min() >= low, f"{col} min below {low}"
        assert clean_df[col].max() <= high, f"{col} max above {high}"

    with open(summary_json, encoding="utf-8") as f:
        loaded_summary = json.load(f)
    assert sum(loaded_summary["missing_after_per_column"].values()) == 0


def test_batch_interpolation_has_no_cross_batch_leakage() -> None:
    processor = FeedDataProcessor()
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="D"),
            "batch_id": ["BATCH_A", "BATCH_A", "BATCH_A", "BATCH_B", "BATCH_B", "BATCH_B"],
            "barn_id": ["BARN_A"] * 3 + ["BARN_B"] * 3,
            "breed": ["Ross 308"] * 3 + ["Cobb 500"] * 3,
            "age_days": [1, 2, 3, 1, 2, 3],
            "flock_size": [10000, 9990, 9980, 10000, 9990, 9980],
            "mortality_count": [5, 5, 5, 5, 5, 5],
            "avg_weight_g": [55.0, 72.0, np.nan, 55.0, 72.0, 95.0],
            "temperature_c": [20.0, 21.0, np.nan, np.nan, 34.0, 35.0],
            "humidity_pct": [60.0, 62.0, 64.0, 70.0, 72.0, 74.0],
            "lighting_hours": [23.0, 23.0, 23.0, 23.0, 23.0, 23.0],
            "feed_consumption_kg": [150.0, 180.0, 210.0, 150.0, 180.0, 210.0],
        }
    )

    cleaned = processor.clean_data(df)
    batch_a = cleaned[cleaned["batch_id"] == "BATCH_A"].sort_values("age_days")
    batch_b = cleaned[cleaned["batch_id"] == "BATCH_B"].sort_values("age_days")

    # BATCH_A day 3 must forward-fill from BATCH_A day 2 (21.0), never leak from BATCH_B (34.0)
    assert batch_a.loc[batch_a["age_days"] == 3, "temperature_c"].iloc[0] == pytest.approx(21.0)
    # BATCH_B day 1 must back-fill from BATCH_B day 2 (34.0), never leak from BATCH_A (21.0)
    assert batch_b.loc[batch_b["age_days"] == 1, "temperature_c"].iloc[0] == pytest.approx(34.0)
    assert cleaned.isna().sum().sum() == 0


def test_column_transformer_fit_transform_and_unseen_categories() -> None:
    config = ProjectConfig()
    processor = FeedDataProcessor(config=config)
    clean_df = processor.clean_data(processor.load_raw_data())
    train_df, test_df = processor.split_chronological(clean_df, date_column=config.date_column, train_ratio=0.8)

    feature_cols = [*config.numeric_features, *config.categorical_features]

    for scaler_type in ("standard", "robust"):
        pipeline = processor.build_preprocessing_pipeline(scaler_type=scaler_type)
        x_train = pipeline.fit_transform(train_df[feature_cols])
        x_test = pipeline.transform(test_df[feature_cols])

        assert x_train.shape[0] == len(train_df)
        assert x_test.shape[0] == len(test_df)
        assert x_train.shape[1] == x_test.shape[1]
        assert not np.isnan(x_train).any()
        assert not np.isnan(x_test).any()

    # Verify unknown categorical values do not fail at transform time
    std_pipeline = processor.build_preprocessing_pipeline(scaler_type="standard")
    std_pipeline.fit(train_df[feature_cols])
    unseen_df = test_df[feature_cols].iloc[:2].copy()
    unseen_df["breed"] = "Hubbard Classic"
    unseen_out = std_pipeline.transform(unseen_df)
    assert unseen_out.shape[0] == 2
    assert not np.isnan(unseen_out).any()
