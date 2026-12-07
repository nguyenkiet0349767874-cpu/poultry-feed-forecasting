"""Core package for the Chicken Farm Feed Consumption Forecasting system."""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ProjectConfig": ("src.config", "ProjectConfig"),
    "PoultryDataGenerator": ("src.data_generator", "PoultryDataGenerator"),
    "FeedDataProcessor": ("src.data_processor", "FeedDataProcessor"),
    "EvaluationMetrics": ("src.evaluator", "EvaluationMetrics"),
    "RegressionEvaluator": ("src.evaluator", "RegressionEvaluator"),
    "ModelTrainer": ("src.model_trainer", "ModelTrainer"),
    "NaivePersistenceRegressor": ("src.model_trainer", "NaivePersistenceRegressor"),
    "FeedPredictor": ("src.predictor", "FeedPredictor"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module 'src' has no attribute {name!r}")
