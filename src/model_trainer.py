"""Model training, baseline benchmarking, preprocessing composition, and serialization."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.config import ProjectConfig
from src.data_processor import FeedDataProcessor
from src.evaluator import EvaluationMetrics, RegressionEvaluator


class NaivePersistenceRegressor(BaseEstimator, RegressorMixin):
    """Time-series baseline predicting daily feed from the previous day's intake (`feed_lag_1`)."""

    def __init__(self, lag_column: str = "feed_lag_1") -> None:
        self.lag_column = lag_column

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "NaivePersistenceRegressor":
        """Store feature schema presence without learning global leakage statistics."""
        if self.lag_column not in X.columns:
            raise ValueError(f"Column '{self.lag_column}' is required for NaivePersistenceRegressor.")
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return previous day's feed consumption as the forecast."""
        if self.lag_column not in X.columns:
            raise ValueError(f"Column '{self.lag_column}' is required for NaivePersistenceRegressor.")
        return X[self.lag_column].to_numpy(dtype=float)


class ModelTrainer:
    """Trains, evaluates, benchmarks, and serializes regression models for feed prediction."""

    SUPPORTED_MODELS = ("naive", "linear", "ridge", "random_forest", "xgboost", "lightgbm")

    def __init__(self, config: Optional[ProjectConfig] = None) -> None:
        self.config = config or ProjectConfig()
        self.processor = FeedDataProcessor(self.config)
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

        if key == "naive":
            return NaivePersistenceRegressor(**model_params)
        if key == "linear":
            return LinearRegression(**model_params)
        if key == "ridge":
            model_params.setdefault("alpha", 1.0)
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

    def build_full_pipeline(
        self,
        model_type: str,
        numeric_features: Optional[Sequence[str]] = None,
        categorical_features: Optional[Sequence[str]] = None,
        scaler_type: str = "standard",
        params: Optional[Dict[str, Any]] = None,
    ) -> Pipeline:
        """Compose preprocessing ColumnTransformer and regressor into a leakage-free Pipeline."""
        estimator = self.build_model(model_type, params=params)
        if model_type.lower() == "naive":
            return Pipeline(steps=[("regressor", estimator)])

        preprocessor = self.processor.build_preprocessing_pipeline(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            scaler_type=scaler_type,
        )
        return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", estimator)])

    def train_and_evaluate(
        self,
        model_type: str,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
        params: Optional[Dict[str, Any]] = None,
        numeric_features: Optional[Sequence[str]] = None,
        categorical_features: Optional[Sequence[str]] = None,
        scaler_type: str = "standard",
        use_preprocessing: bool = False,
    ) -> tuple[Any, EvaluationMetrics]:
        """Fit the specified model (or full pipeline) and compute validation metrics."""
        if use_preprocessing:
            model: Any = self.build_full_pipeline(
                model_type=model_type,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                scaler_type=scaler_type,
                params=params,
            )
        else:
            model = self.build_model(model_type, params=params)

        model.fit(x_train, y_train)
        predictions = model.predict(x_val)
        metrics = self.evaluator.evaluate(y_val, predictions, model_name=model_type)
        return model, metrics

    def run_baseline_benchmark(
        self,
        features_df: Optional[pd.DataFrame] = None,
        metrics_path: Optional[Path] = None,
        comparison_path: Optional[Path] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Pipeline]]:
        """Train and evaluate G2.3 baseline models strictly on train and validation splits."""
        df = features_df.copy() if features_df is not None else self.processor.load_features_data()
        if "split" not in df.columns:
            raise ValueError("Dataset must contain 'split' column before baseline evaluation.")

        # Never touch 'test' split during baseline modeling & comparison
        train_df = df[df["split"] == "train"].copy()
        val_df = df[df["split"] == "val"].copy()
        if train_df.empty or val_df.empty:
            raise ValueError("Train and validation splits must not be empty.")

        target_col = self.config.target_column
        y_train = train_df[target_col]
        y_val = val_df[target_col]

        before_num = list(self.config.numeric_features)
        after_num = list(self.config.engineered_numeric_features)
        cat_cols = list(self.config.categorical_features)

        experiments = [
            ("Naive Persistence (feed_lag_1)", "naive", after_num, cat_cols, None),
            ("Linear Regression (Before FE)", "linear", before_num, cat_cols, None),
            ("Ridge Regression (Before FE)", "ridge", before_num, cat_cols, {"alpha": 1.0}),
            ("Linear Regression (After FE)", "linear", after_num, cat_cols, None),
            ("Ridge Regression (After FE)", "ridge", after_num, cat_cols, {"alpha": 1.0}),
        ]

        records: List[Dict[str, Any]] = []
        trained_pipelines: Dict[str, Pipeline] = {}

        for label, model_type, num_cols, c_cols, params in experiments:
            feature_cols = [*num_cols, *c_cols]
            pipeline = self.build_full_pipeline(
                model_type=model_type,
                numeric_features=num_cols,
                categorical_features=c_cols,
                scaler_type="standard",
                params=params,
            )
            pipeline.fit(train_df[feature_cols], y_train)
            train_pred = pipeline.predict(train_df[feature_cols])
            val_pred = pipeline.predict(val_df[feature_cols])

            row = self.evaluator.evaluate_train_val(
                y_train=y_train,
                y_train_pred=train_pred,
                y_val=y_val,
                y_val_pred=val_pred,
                model_name=label,
            )
            row["num_raw_features"] = len(feature_cols)
            records.append(row)
            trained_pipelines[label] = pipeline

        comparison_df = pd.DataFrame(records).sort_values(by="val_rmse", ascending=True).reset_index(drop=True)

        target_csv = Path(comparison_path) if comparison_path is not None else self.config.baseline_comparison_path
        target_csv.parent.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(target_csv, index=False)

        best_row = comparison_df.iloc[0].to_dict()
        metrics_payload: Dict[str, Any] = {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows_locked": int((df["split"] == "test").sum()),
            "best_baseline_by_val_rmse": best_row["model_name"],
            "models": comparison_df.to_dict(orient="records"),
        }

        target_json = Path(metrics_path) if metrics_path is not None else self.config.baseline_metrics_path
        target_json.parent.mkdir(parents=True, exist_ok=True)
        with open(target_json, "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

        best_name = best_row["model_name"]
        self.save_model(trained_pipelines[best_name], "baseline_best.joblib")

        return comparison_df, metrics_payload, trained_pipelines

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


if __name__ == "__main__":
    trainer = ModelTrainer()
    results_df, payload, _ = trainer.run_baseline_benchmark()
    print(f"Best baseline model: {payload['best_baseline_by_val_rmse']}")
    print(results_df.to_string(index=False))
