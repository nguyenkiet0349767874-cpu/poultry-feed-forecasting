"""Model training, G3.1 benchmarking, G3.2 Optuna tuning, preprocessing composition, and serialization."""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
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

    def cross_validate_group_kfold(
        self,
        model_type: str,
        params: Optional[Dict[str, Any]],
        train_df: pd.DataFrame,
        numeric_features: Optional[Sequence[str]] = None,
        categorical_features: Optional[Sequence[str]] = None,
        n_splits: int = 5,
    ) -> float:
        """Evaluate a full Pipeline via GroupKFold grouped by batch_id (zero leakage across folds)."""
        num_cols = list(numeric_features) if numeric_features is not None else list(self.config.engineered_numeric_features)
        cat_cols = list(categorical_features) if categorical_features is not None else list(self.config.categorical_features)
        feature_cols = [*num_cols, *cat_cols]

        x_data = train_df[feature_cols]
        y_data = train_df[self.config.target_column]
        groups = train_df[self.config.batch_column]

        splitter = GroupKFold(n_splits=n_splits)
        fold_rmses: List[float] = []

        for train_idx, val_idx in splitter.split(x_data, y_data, groups=groups):
            pipeline = self.build_full_pipeline(
                model_type=model_type,
                numeric_features=num_cols,
                categorical_features=cat_cols,
                scaler_type="standard",
                params=params,
            )
            pipeline.fit(x_data.iloc[train_idx], y_data.iloc[train_idx])
            fold_preds = pipeline.predict(x_data.iloc[val_idx])
            fold_rmses.append(self.evaluator.compute_rmse(y_data.iloc[val_idx], fold_preds))

        return float(np.mean(fold_rmses))

    def _suggest_hyperparameters(self, trial: optuna.Trial, model_type: str) -> Dict[str, Any]:
        """Define regularized hyperparameter search spaces focused on controlling overfitting."""
        key = model_type.lower()
        seed = self.config.random_state

        if key == "xgboost":
            return {
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "min_child_weight": trial.suggest_int("min_child_weight", 3, 20),
                "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "random_state": seed,
                "n_jobs": 1,
            }
        if key == "lightgbm":
            return {
                "num_leaves": trial.suggest_int("num_leaves", 7, 31),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 40),
                "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "random_state": seed,
                "n_jobs": 1,
                "verbose": -1,
            }
        if key == "random_forest":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 150, 400),
                "max_depth": trial.suggest_int("max_depth", 5, 15),
                "min_samples_split": trial.suggest_int("min_samples_split", 4, 15),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 10),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.6, 0.8, 1.0]),
                "random_state": seed,
                "n_jobs": -1,
            }
        if key == "ridge":
            return {
                "alpha": trial.suggest_float("alpha", 1e-3, 1000.0, log=True),
            }

        raise ValueError(f"Optuna search space is not defined for model_type '{model_type}'.")

    def tune_model(
        self,
        model_type: str,
        train_df: pd.DataFrame,
        n_trials: int = 50,
        n_splits: int = 5,
    ) -> Tuple[Dict[str, Any], float, optuna.Study]:
        """Optimize model hyperparameters with Optuna using 5-fold GroupKFold on train_df only."""
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=self.config.random_state)
        study = optuna.create_study(direction="minimize", sampler=sampler)

        def objective(trial: optuna.Trial) -> float:
            params = self._suggest_hyperparameters(trial, model_type)
            return self.cross_validate_group_kfold(
                model_type=model_type,
                params=params,
                train_df=train_df,
                n_splits=n_splits,
            )

        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best_params = dict(study.best_params)

        # Preserve deterministic runtime parameters required when instantiating final model
        key = model_type.lower()
        if key == "xgboost":
            best_params.update({"random_state": self.config.random_state, "n_jobs": -1})
        elif key == "lightgbm":
            best_params.update(
                {"subsample_freq": 1, "random_state": self.config.random_state, "n_jobs": -1, "verbose": -1}
            )
        elif key == "random_forest":
            best_params.update({"random_state": self.config.random_state, "n_jobs": -1})

        return best_params, round(float(study.best_value), 4), study

    @staticmethod
    def _select_best_tuned_model(tuned_records: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
        """Select overall best tuned model balancing Val RMSE, Val MAPE, CV RMSE, and positivity."""
        positive_candidates = [rec for rec in tuned_records if rec["min_val_pred"] > 0.0]
        pool = positive_candidates if positive_candidates else list(tuned_records)

        if len(pool) == 1:
            return pool[0], "Single biologically valid positive-predicting tuned candidate."

        # Min-max normalize Val RMSE (0.45), Val MAPE (0.30), and CV RMSE (0.25) within eligible pool
        def _norm(values: List[float]) -> List[float]:
            lo, hi = min(values), max(values)
            if hi - lo < 1e-12:
                return [0.0] * len(values)
            return [(v - lo) / (hi - lo) for v in values]

        norm_val_rmse = _norm([r["val_rmse"] for r in pool])
        norm_val_mape = _norm([r["val_mape"] for r in pool])
        norm_cv_rmse = _norm([r["cv_rmse"] for r in pool])

        best_idx = 0
        best_score = float("inf")
        for idx, rec in enumerate(pool):
            score = 0.45 * norm_val_rmse[idx] + 0.30 * norm_val_mape[idx] + 0.25 * norm_cv_rmse[idx]
            if score < best_score or (abs(score - best_score) < 1e-12 and rec["val_rmse"] < pool[best_idx]["val_rmse"]):
                best_score = score
                best_idx = idx

        criteria = (
            "Biologically positive forecasts (min_val_pred > 0) ranked by composite score "
            "(0.45 * Val_RMSE + 0.30 * Val_MAPE + 0.25 * CV_RMSE)."
        )
        return pool[best_idx], criteria

    def run_hyperparameter_tuning(
        self,
        trials_config: Optional[Dict[str, int]] = None,
        n_splits: int = 5,
        features_path: Optional[Path] = None,
        split_info_path: Optional[Path] = None,
        comparison_csv_path: Optional[Path] = None,
        comparison_json_path: Optional[Path] = None,
        best_model_path: Optional[Path] = None,
        metadata_path: Optional[Path] = None,
        candidates_dir: Optional[Path] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Pipeline]]:
        """Run G3.2 Optuna tuning with 5-fold GroupKFold on Train, compare vs G3.1 defaults on Val."""
        train_df, val_df, split_info = self.processor.load_train_val_splits(
            features_path=features_path,
            split_info_path=split_info_path,
        )

        num_cols = list(self.config.engineered_numeric_features)
        cat_cols = list(self.config.categorical_features)
        feature_cols = [*num_cols, *cat_cols]
        y_train = train_df[self.config.target_column]
        y_val = val_df[self.config.target_column]

        default_trials = {
            "xgboost": 50,
            "lightgbm": 50,
            "random_forest": 45,
            "ridge": 40,
        }
        if trials_config:
            default_trials.update(trials_config)

        tuning_specs = [
            (
                "XGBoost",
                "xgboost",
                {"n_estimators": 200, "learning_rate": 0.05, "random_state": self.config.random_state},
            ),
            (
                "LightGBM",
                "lightgbm",
                {
                    "n_estimators": 200,
                    "learning_rate": 0.05,
                    "random_state": self.config.random_state,
                    "verbose": -1,
                },
            ),
            (
                "Random Forest",
                "random_forest",
                {"n_estimators": 200, "random_state": self.config.random_state},
            ),
            ("Ridge Regression", "ridge", {"alpha": 1.0}),
        ]

        target_candidates = Path(candidates_dir) if candidates_dir is not None else self.config.candidates_dir
        target_candidates.mkdir(parents=True, exist_ok=True)

        comparison_rows: List[Dict[str, Any]] = []
        tuned_records: List[Dict[str, Any]] = []
        tuned_pipelines: Dict[str, Pipeline] = {}
        tuned_candidate_paths: Dict[str, str] = {}

        for label, model_key, default_params in tuning_specs:
            # 1. Baseline default performance (G3.1) including 5-fold GroupKFold CV RMSE
            default_cv_rmse = round(
                self.cross_validate_group_kfold(
                    model_type=model_key,
                    params=default_params,
                    train_df=train_df,
                    numeric_features=num_cols,
                    categorical_features=cat_cols,
                    n_splits=n_splits,
                ),
                4,
            )
            default_pipe = self.build_full_pipeline(
                model_type=model_key,
                numeric_features=num_cols,
                categorical_features=cat_cols,
                scaler_type="standard",
                params=default_params,
            )
            default_pipe.fit(train_df[feature_cols], y_train)
            def_train_pred = default_pipe.predict(train_df[feature_cols])
            def_val_pred = default_pipe.predict(val_df[feature_cols])
            def_eval = self.evaluator.evaluate_train_val(
                y_train=y_train,
                y_train_pred=def_train_pred,
                y_val=y_val,
                y_val_pred=def_val_pred,
                model_name=label,
            )
            def_overfit_gap = round(def_eval["val_rmse"] - def_eval["train_rmse"], 4)
            comparison_rows.append(
                {
                    "model_name": label,
                    "model_key": model_key,
                    "stage": "Before Tuning (G3.1)",
                    "cv_rmse": default_cv_rmse,
                    "train_rmse": def_eval["train_rmse"],
                    "val_rmse": def_eval["val_rmse"],
                    "val_mae": def_eval["val_mae"],
                    "val_mape": def_eval["val_mape"],
                    "val_r2": def_eval["val_r2"],
                    "overfit_gap_rmse": def_overfit_gap,
                    "min_val_pred": round(float(def_val_pred.min()), 2),
                    "n_trials": 0,
                    "tuning_time_sec": 0.0,
                    "best_params_json": json.dumps(default_params, sort_keys=True),
                }
            )

            # 2. Optuna hyperparameter tuning on 5-fold GroupKFold (Train only)
            n_trials = int(default_trials[model_key])
            t0 = time.perf_counter()
            best_params, tuned_cv_rmse, _ = self.tune_model(
                model_type=model_key,
                train_df=train_df,
                n_trials=n_trials,
                n_splits=n_splits,
            )
            tuning_time_sec = round(time.perf_counter() - t0, 2)

            # 3. Refit tuned pipeline on all 15 Train batches and evaluate on Validation
            tuned_pipe = self.build_full_pipeline(
                model_type=model_key,
                numeric_features=num_cols,
                categorical_features=cat_cols,
                scaler_type="standard",
                params=best_params,
            )
            tuned_pipe.fit(train_df[feature_cols], y_train)
            tuned_train_pred = tuned_pipe.predict(train_df[feature_cols])
            tuned_val_pred = tuned_pipe.predict(val_df[feature_cols])
            tuned_eval = self.evaluator.evaluate_train_val(
                y_train=y_train,
                y_train_pred=tuned_train_pred,
                y_val=y_val,
                y_val_pred=tuned_val_pred,
                model_name=label,
            )
            tuned_overfit_gap = round(tuned_eval["val_rmse"] - tuned_eval["train_rmse"], 4)
            min_val_pred = round(float(tuned_val_pred.min()), 2)

            tuned_row = {
                "model_name": label,
                "model_key": model_key,
                "stage": "After Tuning (G3.2)",
                "cv_rmse": tuned_cv_rmse,
                "train_rmse": tuned_eval["train_rmse"],
                "val_rmse": tuned_eval["val_rmse"],
                "val_mae": tuned_eval["val_mae"],
                "val_mape": tuned_eval["val_mape"],
                "val_r2": tuned_eval["val_r2"],
                "overfit_gap_rmse": tuned_overfit_gap,
                "min_val_pred": min_val_pred,
                "n_trials": n_trials,
                "tuning_time_sec": tuning_time_sec,
                "best_params_json": json.dumps(best_params, sort_keys=True),
            }
            comparison_rows.append(tuned_row)

            tuned_detail = {
                **tuned_row,
                "train_mae": tuned_eval["train_mae"],
                "train_mape": tuned_eval["train_mape"],
                "train_r2": tuned_eval["train_r2"],
                "default_cv_rmse": default_cv_rmse,
                "default_val_rmse": def_eval["val_rmse"],
                "default_overfit_gap_rmse": def_overfit_gap,
                "cv_rmse_delta": round(tuned_cv_rmse - default_cv_rmse, 4),
                "val_rmse_delta": round(tuned_eval["val_rmse"] - def_eval["val_rmse"], 4),
                "overfit_gap_delta": round(tuned_overfit_gap - def_overfit_gap, 4),
                "best_params": best_params,
            }
            tuned_records.append(tuned_detail)
            tuned_pipelines[label] = tuned_pipe

            c_path = target_candidates / f"{model_key}_tuned.joblib"
            joblib.dump(tuned_pipe, c_path)
            tuned_candidate_paths[label] = str(c_path)

        comparison_df = pd.DataFrame(comparison_rows)

        # Select best overall model balancing Val RMSE, Val MAPE, CV RMSE, and positive forecasts
        best_record, selection_criteria = self._select_best_tuned_model(tuned_records)
        best_label = best_record["model_name"]

        target_best_model = Path(best_model_path) if best_model_path is not None else self.config.best_model_path
        target_best_model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(tuned_pipelines[best_label], target_best_model)

        metadata: Dict[str, Any] = {
            "best_model_name": best_label,
            "model_key": best_record["model_key"],
            "model_path": str(target_best_model),
            "selection_criteria": selection_criteria,
            "cv_strategy": f"GroupKFold(n_splits={n_splits}, group='{self.config.batch_column}')",
            "target_column": self.config.target_column,
            "feature_columns": feature_cols,
            "numeric_features": num_cols,
            "categorical_features": cat_cols,
            "raw_input_columns": [*self.config.numeric_features, *self.config.categorical_features],
            "best_params": best_record["best_params"],
            "metrics": {
                "cv_rmse": best_record["cv_rmse"],
                "train_rmse": best_record["train_rmse"],
                "train_mae": best_record["train_mae"],
                "train_mape": best_record["train_mape"],
                "train_r2": best_record["train_r2"],
                "val_rmse": best_record["val_rmse"],
                "val_mae": best_record["val_mae"],
                "val_mape": best_record["val_mape"],
                "val_r2": best_record["val_r2"],
                "overfit_gap_rmse": best_record["overfit_gap_rmse"],
                "min_val_pred": best_record["min_val_pred"],
            },
            "thi_thresholds": {
                **self.config.thi_thresholds,
                "levels": {
                    "normal": "< 72.0 (Bình thường — gà ăn ổn định)",
                    "alert": "72.0 - 78.0 (Cảnh báo nhẹ — theo dõi thông gió)",
                    "danger": "78.0 - 84.0 (Stress nhiệt — tăng làm mát, nguy cơ giảm ăn)",
                    "emergency": ">= 84.0 (Khẩn cấp — nguy cơ sốc nhiệt cao)",
                },
            },
        }

        target_metadata = Path(metadata_path) if metadata_path is not None else self.config.model_metadata_path
        target_metadata.parent.mkdir(parents=True, exist_ok=True)
        with open(target_metadata, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        target_csv = (
            Path(comparison_csv_path)
            if comparison_csv_path is not None
            else self.config.g3_2_comparison_csv_path
        )
        target_csv.parent.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(target_csv, index=False)

        payload: Dict[str, Any] = {
            "cv_strategy": metadata["cv_strategy"],
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows_locked": int(split_info["test"]["num_rows"]),
            "best_model_name": best_label,
            "best_model_path": str(target_best_model),
            "metadata_path": str(target_metadata),
            "selection_criteria": selection_criteria,
            "tuned_candidate_paths": tuned_candidate_paths,
            "tuned_summary": tuned_records,
            "comparison_table": comparison_df.to_dict(orient="records"),
        }

        target_json = (
            Path(comparison_json_path)
            if comparison_json_path is not None
            else self.config.g3_2_comparison_json_path
        )
        target_json.parent.mkdir(parents=True, exist_ok=True)
        with open(target_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        return comparison_df, payload, tuned_pipelines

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
    results_df, payload, _ = trainer.run_hyperparameter_tuning()
    print(f"Best G3.2 model: {payload['best_model_name']}")
    print(results_df.drop(columns=["best_params_json"]).to_string(index=False))
