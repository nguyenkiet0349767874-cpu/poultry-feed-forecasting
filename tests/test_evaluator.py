"""Unit tests for configuration and regression evaluation metrics."""

import json

import numpy as np
import pandas as pd
import pytest

from src.config import ProjectConfig
from src.data_processor import FeedDataProcessor
from src.evaluator import RegressionEvaluator


def test_project_config_paths() -> None:
    config = ProjectConfig()
    assert config.target_column == "feed_consumption_kg"
    assert config.data_raw_dir.name == "raw"
    assert config.data_processed_dir.name == "processed"
    assert config.models_dir.name == "models"
    assert config.reports_figures_dir.name == "figures"


def test_evaluator_perfect_predictions() -> None:
    evaluator = RegressionEvaluator()
    y_true = [100.0, 150.0, 200.0, 250.0]
    metrics = evaluator.evaluate(y_true, y_true, model_name="perfect")

    assert metrics.model_name == "perfect"
    assert metrics.rmse == pytest.approx(0.0)
    assert metrics.mae == pytest.approx(0.0)
    assert metrics.mape == pytest.approx(0.0)
    assert metrics.r2 == pytest.approx(1.0)


def test_evaluator_known_values() -> None:
    evaluator = RegressionEvaluator()
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 180.0])

    # Errors: +10 and -20 -> MAE = 15, RMSE = sqrt((100 + 400)/2) = sqrt(250)
    # MAPE = mean(10/100, 20/200) * 100 = 10%
    # Mean(y_true) = 150 -> TSS = 2500 + 2500 = 5000, RSS = 500 -> R2 = 0.9
    metrics = evaluator.evaluate(y_true, y_pred, model_name="baseline")
    assert metrics.mae == pytest.approx(15.0)
    assert metrics.rmse == pytest.approx(np.sqrt(250.0))
    assert metrics.mape == pytest.approx(10.0)
    assert metrics.r2 == pytest.approx(0.9)


def test_evaluator_invalid_inputs() -> None:
    evaluator = RegressionEvaluator()
    with pytest.raises(ValueError):
        evaluator.evaluate([], [])
    with pytest.raises(ValueError):
        evaluator.evaluate([1.0, 2.0], [1.0])


def test_compare_models_sorting() -> None:
    evaluator = RegressionEvaluator()
    m1 = evaluator.evaluate([100.0, 200.0], [120.0, 220.0], model_name="worse")
    m2 = evaluator.evaluate([100.0, 200.0], [105.0, 205.0], model_name="better")

    df = evaluator.compare_models([m1, m2])
    assert list(df["model_name"]) == ["better", "worse"]


def test_evaluate_train_val_exact_metrics() -> None:
    evaluator = RegressionEvaluator()
    y_train = np.array([50.0, 100.0, 150.0])
    y_train_pred = np.array([55.0, 95.0, 150.0])
    y_val = np.array([100.0, 200.0])
    y_val_pred = np.array([110.0, 180.0])

    row = evaluator.evaluate_train_val(
        y_train=y_train,
        y_train_pred=y_train_pred,
        y_val=y_val,
        y_val_pred=y_val_pred,
        model_name="ridge_test",
    )

    assert row["model_name"] == "ridge_test"
    # Train: errors +5, -5, 0 -> MAE = 10/3, RMSE = sqrt(50/3)
    assert row["train_mae"] == pytest.approx(10.0 / 3.0, abs=1e-4)
    assert row["train_rmse"] == pytest.approx(np.sqrt(50.0 / 3.0), abs=1e-4)
    assert row["val_mae"] == pytest.approx(15.0)
    assert row["val_rmse"] == pytest.approx(np.sqrt(250.0), abs=1e-4)
    assert row["val_mape"] == pytest.approx(10.0)
    assert row["val_r2"] == pytest.approx(0.9)


def test_g4_1_test_split_integrity_and_reports() -> None:
    config = ProjectConfig()
    processor = FeedDataProcessor(config=config)

    train_df, val_df, split_info = processor.load_train_val_splits()
    test_df, _ = processor.load_test_split()

    expected_test_batches = {"BATCH_021", "BATCH_022", "BATCH_023", "BATCH_024", "BATCH_025"}
    actual_test_batches = set(test_df["batch_id"].unique())
    assert len(test_df) == 225
    assert actual_test_batches == expected_test_batches
    assert actual_test_batches.isdisjoint(set(train_df["batch_id"].unique()))
    assert actual_test_batches.isdisjoint(set(val_df["batch_id"].unique()))
    assert split_info["test"]["num_rows"] == 225

    assert config.g4_1_evaluation_json_path.exists()
    assert config.g4_1_comparison_csv_path.exists()
    assert config.g4_1_predictions_csv_path.exists()

    with open(config.g4_1_evaluation_json_path, encoding="utf-8") as f:
        report = json.load(f)
    comp_df = pd.read_csv(config.g4_1_comparison_csv_path)
    preds_df = pd.read_csv(config.g4_1_predictions_csv_path)

    assert report["retrained_on_test"] is False
    assert report["test_summary"]["num_samples"] == 225
    assert report["test_summary"]["num_negative_predictions"] == 0
    assert report["test_summary"]["min_predicted_kg"] > 0.0
    assert len(report["breakdown_by_batch"]) == 5
    assert len(report["breakdown_by_breed"]) == 2
    assert len(report["breakdown_by_growth_stage"]) == 4

    assert not comp_df.isna().any().any()
    assert len(preds_df) == 225
    required_err_cols = {"actual_feed_kg", "predicted_feed_kg", "residual_kg", "abs_error_kg", "pct_error"}
    assert required_err_cols.issubset(preds_df.columns)
    assert not preds_df[list(required_err_cols)].isna().any().any()
    assert (preds_df["predicted_feed_kg"] > 0.0).all()

