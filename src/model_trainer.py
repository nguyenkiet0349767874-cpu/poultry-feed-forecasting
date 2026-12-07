"""Model training, baseline & G3.1 benchmarking, preprocessing composition, and serialization."""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.config import ProjectConfig
from src.data_processor import FeedDataProcessor
from src.evaluator import EvaluationMetrics, RegressionEvaluator


@dataclass(frozen=True)
class ExperimentSpec:
    """Configuration for a single model training & evaluation experiment."""

    label: str
    slug: str
    model_type: str
    numeric_features: Sequence[str]
    categorical_features: Sequence[str]
    params: Optional[Dict[str, Any]] = None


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

    SUPPORTED_MODELS = (
        "naive",
        "linear",
        "ridge",
        "random_forest",
        "xgboost",
        "lightgbm",
        "gradient_boosting",
        "mlp",
    )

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
        if key == "gradient_boosting":
            model_params.setdefault("random_state", seed)
            return GradientBoostingRegressor(**model_params)
        if key == "mlp":
            model_params.setdefault("random_state", seed)
            model_params.setdefault("max_iter", 500)
            return MLPRegressor(**model_params)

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

    def _run_experiments(
        self,
        experiments: Sequence[ExperimentSpec],
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        candidates_dir: Optional[Path] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Pipeline], Dict[str, str]]:
        """Fit and evaluate a list of model experiment specs on train and validation data."""
        target_col = self.config.target_column
        y_train = train_df[target_col]
        y_val = val_df[target_col]

        records: List[Dict[str, Any]] = []
        trained_pipelines: Dict[str, Pipeline] = {}
        candidate_paths: Dict[str, str] = {}

        if candidates_dir is not None:
            candidates_dir.mkdir(parents=True, exist_ok=True)

        for spec in experiments:
            feature_cols = [*spec.numeric_features, *spec.categorical_features]
            pipeline = self.build_full_pipeline(
                model_type=spec.model_type,
                numeric_features=spec.numeric_features,
                categorical_features=spec.categorical_features,
                scaler_type="standard",
                params=spec.params,
            )

            t0 = time.perf_counter()
            pipeline.fit(train_df[feature_cols], y_train)
            train_time_sec = round(time.perf_counter() - t0, 4)

            train_pred = pipeline.predict(train_df[feature_cols])
            val_pred = pipeline.predict(val_df[feature_cols])

            row = self.evaluator.evaluate_train_val(
                y_train=y_train,
                y_train_pred=train_pred,
                y_val=y_val,
                y_val_pred=val_pred,
                model_name=spec.label,
            )
            row["model_key"] = spec.slug
            row["train_time_sec"] = train_time_sec
            row["num_raw_features"] = len(feature_cols)

            if candidates_dir is not None:
                c_path = candidates_dir / f"{spec.slug}.joblib"
                joblib.dump(pipeline, c_path)
                candidate_paths[spec.label] = str(c_path)

            records.append(row)
            trained_pipelines[spec.label] = pipeline

        comparison_df = (
            pd.DataFrame(records).sort_values(by="val_rmse", ascending=True).reset_index(drop=True)
        )
        return comparison_df, trained_pipelines, candidate_paths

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

        train_df = df[df["split"] == "train"].copy()
        val_df = df[df["split"] == "val"].copy()
        if train_df.empty or val_df.empty:
            raise ValueError("Train and validation splits must not be empty.")

        before_num = list(self.config.numeric_features)
        after_num = list(self.config.engineered_numeric_features)
        cat_cols = list(self.config.categorical_features)

        experiments = [
            ExperimentSpec("Naive Persistence (feed_lag_1)", "naive", "naive", after_num, cat_cols, None),
            ExperimentSpec("Linear Regression (Before FE)", "linear_before_fe", "linear", before_num, cat_cols, None),
            ExperimentSpec("Ridge Regression (Before FE)", "ridge_before_fe", "ridge", before_num, cat_cols, {"alpha": 1.0}),
            ExperimentSpec("Linear Regression (After FE)", "linear_after_fe", "linear", after_num, cat_cols, None),
            ExperimentSpec("Ridge Regression (After FE)", "ridge_after_fe", "ridge", after_num, cat_cols, {"alpha": 1.0}),
        ]

        comparison_df, trained_pipelines, _ = self._run_experiments(
            experiments=experiments,
            train_df=train_df,
            val_df=val_df,
        )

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

        self.save_model(trained_pipelines[best_row["model_name"]], "baseline_best.joblib")
        return comparison_df, metrics_payload, trained_pipelines

    def run_model_comparison(
        self,
        features_path: Optional[Path] = None,
        split_info_path: Optional[Path] = None,
        comparison_csv_path: Optional[Path] = None,
        comparison_json_path: Optional[Path] = None,
        best_model_path: Optional[Path] = None,
        candidates_dir: Optional[Path] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Pipeline]]:
        """Train and compare G3.1 candidate models using strictly data_split_info.json Train/Val."""
        train_df, val_df, split_info = self.processor.load_train_val_splits(
            features_path=features_path,
            split_info_path=split_info_path,
        )

        num_cols = list(self.config.engineered_numeric_features)
        cat_cols = list(self.config.categorical_features)

        experiments = [
            ExperimentSpec("Ridge Regression", "ridge", "ridge", num_cols, cat_cols, {"alpha": 1.0}),
            ExperimentSpec(
                "Random Forest",
                "random_forest",
                "random_forest",
                num_cols,
                cat_cols,
                {"n_estimators": 200, "random_state": self.config.random_state},
            ),
            ExperimentSpec(
                "XGBoost",
                "xgboost",
                "xgboost",
                num_cols,
                cat_cols,
                {"n_estimators": 200, "learning_rate": 0.05, "random_state": self.config.random_state},
            ),
            ExperimentSpec(
                "LightGBM",
                "lightgbm",
                "lightgbm",
                num_cols,
                cat_cols,
                {
                    "n_estimators": 200,
                    "learning_rate": 0.05,
                    "random_state": self.config.random_state,
                    "verbose": -1,
                },
            ),
            ExperimentSpec(
                "Gradient Boosting",
                "gradient_boosting",
                "gradient_boosting",
                num_cols,
                cat_cols,
                {"random_state": self.config.random_state},
            ),
        ]

        target_candidates = Path(candidates_dir) if candidates_dir is not None else self.config.candidates_dir
        comparison_df, trained_pipelines, candidate_paths = self._run_experiments(
            experiments=experiments,
            train_df=train_df,
            val_df=val_df,
            candidates_dir=target_candidates,
        )

        target_csv = (
            Path(comparison_csv_path)
            if comparison_csv_path is not None
            else self.config.g3_1_comparison_csv_path
        )
        target_csv.parent.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(target_csv, index=False)

        best_row = comparison_df.iloc[0].to_dict()
        best_label = best_row["model_name"]
        target_best_model = (
            Path(best_model_path) if best_model_path is not None else self.config.g3_1_best_candidate_path
        )
        target_best_model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(trained_pipelines[best_label], target_best_model)

        payload: Dict[str, Any] = {
            "split_strategy": split_info["strategy"],
            "train_batches": split_info["train"]["batches"],
            "val_batches": split_info["val"]["batches"],
            "test_batches_locked": split_info["test"]["batches"],
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows_locked": int(split_info["test"]["num_rows"]),
            "best_candidate_by_val_rmse": best_label,
            "best_candidate_path": str(target_best_model),
            "candidate_paths": candidate_paths,
            "models": comparison_df.to_dict(orient="records"),
        }

        target_json = (
            Path(comparison_json_path)
            if comparison_json_path is not None
            else self.config.g3_1_comparison_json_path
        )
        target_json.parent.mkdir(parents=True, exist_ok=True)
        with open(target_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        return comparison_df, payload, trained_pipelines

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
    results_df, payload, _ = trainer.run_model_comparison()
    print(f"Best G3.1 candidate: {payload['best_candidate_by_val_rmse']}")
    print(results_df.to_string(index=False))
