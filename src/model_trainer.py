"""Model training, persistence, and baseline/boosting model factory."""

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from src.config import ProjectConfig
from src.evaluator import EvaluationMetrics, RegressionEvaluator


class ModelTrainer:
    """Trains, evaluates, and serializes regression models for feed prediction."""

    SUPPORTED_MODELS = ("ridge", "random_forest", "xgboost", "lightgbm")

    def __init__(self, config: Optional[ProjectConfig] = None) -> None:
        self.config = config or ProjectConfig()
        self.evaluator = RegressionEvaluator()

    def build_model(
        self,
        model_type: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Instantiate a regression estimator by model type."""
        model_params = dict(params or {})
        seed = self.config.random_state
        key = model_type.lower()

        if key == "ridge":
            return Ridge(**model_params)
        if key == "random_forest":
            model_params.setdefault("random_state", seed)
            model_params.setdefault("n_jobs", -1)
            return RandomForestRegressor(**model_params)
        if key == "xgboost":
            model_params.setdefault("random_state", seed)
            model_params.setdefault("n_jobs", -1)
            return XGBRegressor(**model_params)
        if key == "lightgbm":
            model_params.setdefault("random_state", seed)
            model_params.setdefault("n_jobs", -1)
            model_params.setdefault("verbose", -1)
            return LGBMRegressor(**model_params)

        raise ValueError(
            f"Unsupported model_type '{model_type}'. Choose from {self.SUPPORTED_MODELS}."
        )

    def train_and_evaluate(
        self,
        model_type: str,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
        params: Optional[Dict[str, Any]] = None,
    ) -> tuple[Any, EvaluationMetrics]:
        """Fit the specified model and compute validation metrics."""
        model = self.build_model(model_type, params=params)
        model.fit(x_train, y_train)
        predictions = model.predict(x_val)
        metrics = self.evaluator.evaluate(y_val, predictions, model_name=model_type)
        return model, metrics

    def save_model(self, model: Any, filename: str) -> Path:
        """Serialize a trained model artifact into the configured models directory."""
        self.config.models_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.config.models_dir / filename
        joblib.dump(model, output_path)
        return output_path

    @staticmethod
    def load_model(model_path: Path) -> Any:
        """Load a serialized model artifact from disk."""
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        return joblib.load(path)
