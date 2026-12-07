"""Unit tests for configuration and regression evaluation metrics."""

import numpy as np
import pytest

from src.config import ProjectConfig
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
