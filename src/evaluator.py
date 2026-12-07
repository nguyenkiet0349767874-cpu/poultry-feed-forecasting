"""Regression evaluation metrics, multidimensional breakdowns, and G4.1 locked-Test evaluation."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.config import ProjectConfig
from src.data_processor import FeedDataProcessor


@dataclass(frozen=True)
class EvaluationMetrics:
    """Container for standard regression evaluation metrics."""

    model_name: str
    rmse: float
    mae: float
    mape: float
    r2: float

    def to_dict(self) -> dict:
        """Convert metrics into a plain dictionary."""
        return asdict(self)


class RegressionEvaluator:
    """Computes and compares regression metrics (RMSE, MAE, MAPE, R2) and G4.1 Test reports."""

    GROWTH_STAGE_BINS = (0, 7, 21, 35, 45)
    GROWTH_STAGE_LABELS = (
        "Tuần 1 (1–7 ngày)",
        "Tuần 2–3 (8–21 ngày)",
        "Tuần 4–5 (22–35 ngày)",
        "Tuần 6–7 (36–45 ngày)",
    )

    @staticmethod
    def _validate_inputs(
        y_true: Iterable[float], y_pred: Iterable[float]
    ) -> Tuple[np.ndarray, np.ndarray]:
        y_true_arr = np.asarray(y_true, dtype=float)
        y_pred_arr = np.asarray(y_pred, dtype=float)

        if y_true_arr.ndim != 1 or y_pred_arr.ndim != 1:
            raise ValueError("y_true and y_pred must be 1-dimensional sequences.")
        if y_true_arr.size == 0:
            raise ValueError("Input arrays must not be empty.")
        if y_true_arr.shape != y_pred_arr.shape:
            raise ValueError(
                f"Shape mismatch: y_true={y_true_arr.shape}, y_pred={y_pred_arr.shape}."
            )
        return y_true_arr, y_pred_arr

    def compute_rmse(self, y_true: Iterable[float], y_pred: Iterable[float]) -> float:
        """Compute Root Mean Squared Error (kg)."""
        yt, yp = self._validate_inputs(y_true, y_pred)
        return float(root_mean_squared_error(yt, yp))

    def compute_mae(self, y_true: Iterable[float], y_pred: Iterable[float]) -> float:
        """Compute Mean Absolute Error (kg)."""
        yt, yp = self._validate_inputs(y_true, y_pred)
        return float(mean_absolute_error(yt, yp))

    def compute_mape(
        self,
        y_true: Iterable[float],
        y_pred: Iterable[float],
        epsilon: float = 1e-8,
    ) -> float:
        """Compute Mean Absolute Percentage Error (%) with zero-division guard."""
        yt, yp = self._validate_inputs(y_true, y_pred)
        denominator = np.maximum(np.abs(yt), epsilon)
        return float(np.mean(np.abs(yt - yp) / denominator) * 100.0)

    def compute_r2(self, y_true: Iterable[float], y_pred: Iterable[float]) -> float:
        """Compute Coefficient of Determination (R^2)."""
        yt, yp = self._validate_inputs(y_true, y_pred)
        return float(r2_score(yt, yp))

    def evaluate(
        self,
        y_true: Iterable[float],
        y_pred: Iterable[float],
        model_name: str = "model",
    ) -> EvaluationMetrics:
        """Evaluate all four regression metrics for a model's predictions."""
        yt, yp = self._validate_inputs(y_true, y_pred)
        return EvaluationMetrics(
            model_name=model_name,
            rmse=self.compute_rmse(yt, yp),
            mae=self.compute_mae(yt, yp),
            mape=self.compute_mape(yt, yp),
            r2=self.compute_r2(yt, yp),
        )

    def evaluate_detailed(
        self,
        y_true: Iterable[float],
        y_pred: Iterable[float],
        model_name: str = "model",
    ) -> Dict[str, Any]:
        """Compute extended regression diagnostics including bias, max error, and min prediction.

        Residual is defined as `actual - predicted`; positive `mean_bias_kg` (`predicted - actual`)
        indicates average over-prediction while negative indicates under-prediction.
        """
        yt, yp = self._validate_inputs(y_true, y_pred)
        residuals = yt - yp
        abs_errors = np.abs(residuals)
        metrics = self.evaluate(yt, yp, model_name=model_name)
        return {
            "model_name": model_name,
            "num_samples": int(yt.size),
            "rmse": round(metrics.rmse, 4),
            "mae": round(metrics.mae, 4),
            "mape": round(metrics.mape, 4),
            "r2": round(metrics.r2, 4),
            "max_error_kg": round(float(np.max(abs_errors)), 4),
            "mean_residual_kg": round(float(np.mean(residuals)), 4),
            "mean_bias_kg": round(float(np.mean(yp - yt)), 4),
            "min_predicted_kg": round(float(np.min(yp)), 4),
            "max_predicted_kg": round(float(np.max(yp)), 4),
            "num_negative_predictions": int(np.sum(yp < 0.0)),
        }

    def evaluate_train_val(
        self,
        y_train: Iterable[float],
        y_train_pred: Iterable[float],
        y_val: Iterable[float],
        y_val_pred: Iterable[float],
        model_name: str,
    ) -> dict:
        """Evaluate all four metrics across both train and validation splits."""
        train_metrics = self.evaluate(y_train, y_train_pred, model_name=model_name)
        val_metrics = self.evaluate(y_val, y_val_pred, model_name=model_name)
        return {
            "model_name": model_name,
            "train_rmse": round(train_metrics.rmse, 4),
            "train_mae": round(train_metrics.mae, 4),
            "train_mape": round(train_metrics.mape, 4),
            "train_r2": round(train_metrics.r2, 4),
            "val_rmse": round(val_metrics.rmse, 4),
            "val_mae": round(val_metrics.mae, 4),
            "val_mape": round(val_metrics.mape, 4),
            "val_r2": round(val_metrics.r2, 4),
        }

    @classmethod
    def assign_growth_stage(cls, age_days: pd.Series) -> pd.Series:
        """Map age_days (1-45) into four standard broiler growth stages."""
        return pd.cut(
            age_days,
            bins=list(cls.GROWTH_STAGE_BINS),
            labels=list(cls.GROWTH_STAGE_LABELS),
            include_lowest=False,
        ).astype(str)

    def evaluate_by_group(
        self,
        df: pd.DataFrame,
        group_col: str,
        actual_col: str = "actual_feed_kg",
        pred_col: str = "predicted_feed_kg",
        extra_context_cols: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Compute detailed regression metrics grouped by a categorical or stage column."""
        rows: List[Dict[str, Any]] = []
        for group_val, grp in df.groupby(group_col, sort=False, observed=False):
            stats = self.evaluate_detailed(
                y_true=grp[actual_col],
                y_pred=grp[pred_col],
                model_name=str(group_val),
            )
            record: Dict[str, Any] = {group_col: str(group_val), **{k: v for k, v in stats.items() if k != "model_name"}}
            if extra_context_cols:
                for col in extra_context_cols:
                    if col not in grp.columns:
                        continue
                    if pd.api.types.is_numeric_dtype(grp[col]):
                        record[f"mean_{col}"] = round(float(grp[col].mean()), 2)
                    else:
                        record[col] = str(grp[col].iloc[0])
            rows.append(record)
        return rows

    def run_test_evaluation(
        self,
        config: Optional[ProjectConfig] = None,
        features_path: Optional[Path] = None,
        split_info_path: Optional[Path] = None,
        evaluation_json_path: Optional[Path] = None,
        comparison_csv_path: Optional[Path] = None,
        predictions_csv_path: Optional[Path] = None,
    ) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
        """Evaluate frozen G3.2 best model and saved reference artifacts on the locked Test set.

        Strictly read-only with respect to models: no retraining or hyperparameter tuning occurs.
        """
        cfg = config or ProjectConfig()
        processor = FeedDataProcessor(cfg)

        _, val_df, split_info = processor.load_train_val_splits(
            features_path=features_path,
            split_info_path=split_info_path,
        )
        test_df, _ = processor.load_test_split(
            features_path=features_path,
            split_info_path=split_info_path,
        )

        with open(cfg.model_metadata_path, encoding="utf-8") as f:
            metadata: Dict[str, Any] = json.load(f)

        feature_cols: List[str] = list(metadata["feature_columns"])
        target_col = cfg.target_column
        primary_model_name = metadata["best_model_name"]

        # Load frozen primary model (models/best_feed_model.joblib)
        primary_model = joblib.load(cfg.best_model_path)
        y_test = test_df[target_col].to_numpy(dtype=float)
        y_val = val_df[target_col].to_numpy(dtype=float)

        primary_test_pred = np.asarray(primary_model.predict(test_df[feature_cols]), dtype=float)
        primary_val_pred = np.asarray(primary_model.predict(val_df[feature_cols]), dtype=float)

        overall_test = self.evaluate_detailed(y_test, primary_test_pred, model_name=primary_model_name)
        overall_val = self.evaluate_detailed(y_val, primary_val_pred, model_name=primary_model_name)

        # Build row-level Test predictions table for G4.2 error analysis
        predictions_df = test_df.copy()
        predictions_df["growth_stage"] = self.assign_growth_stage(predictions_df["age_days"])
        predictions_df["actual_feed_kg"] = np.round(y_test, 2)
        predictions_df["predicted_feed_kg"] = np.round(primary_test_pred, 2)
        predictions_df["residual_kg"] = np.round(y_test - primary_test_pred, 2)
        predictions_df["abs_error_kg"] = np.round(np.abs(y_test - primary_test_pred), 2)
        predictions_df["pct_error"] = np.round(
            (np.abs(y_test - primary_test_pred) / np.maximum(np.abs(y_test), 1e-8)) * 100.0,
            2,
        )

        # Multidimensional breakdowns on locked Test set
        by_batch = self.evaluate_by_group(
            predictions_df,
            group_col="batch_id",
            extra_context_cols=["barn_id", "breed", "flock_size", "temperature_c", "humidity_pct", "thi"],
        )
        by_breed = self.evaluate_by_group(
            predictions_df,
            group_col="breed",
            extra_context_cols=["flock_size", "avg_weight_g", "temperature_c"],
        )

        # Preserve logical chronological order of the 4 growth stages
        predictions_df["_stage_order"] = pd.Categorical(
            predictions_df["growth_stage"],
            categories=list(self.GROWTH_STAGE_LABELS),
            ordered=True,
        )
        by_growth_stage = self.evaluate_by_group(
            predictions_df.sort_values("_stage_order"),
            group_col="growth_stage",
            extra_context_cols=["actual_feed_kg", "temperature_c", "thi"],
        )
        predictions_df = predictions_df.drop(columns=["_stage_order"])

        # Reference comparison on locked Test vs Validation across frozen saved models
        reference_artifacts: List[Tuple[str, Path, bool]] = [
            (f"{primary_model_name} (Tuned - Best G3.2)", cfg.best_model_path, True),
            ("XGBoost (Tuned - G3.2)", cfg.candidates_dir / "xgboost_tuned.joblib", False),
            ("LightGBM (Tuned - G3.2)", cfg.candidates_dir / "lightgbm_tuned.joblib", False),
            ("Ridge Regression (Tuned - G3.2)", cfg.candidates_dir / "ridge_tuned.joblib", False),
            ("Ridge Regression (Baseline - G2.3)", cfg.models_dir / "baseline_best.joblib", False),
        ]

        comparison_rows: List[Dict[str, Any]] = []
        seen_paths: set[Path] = set()
        for label, artifact_path, is_primary in reference_artifacts:
            resolved = artifact_path.resolve()
            if not resolved.exists() or resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            model_obj = joblib.load(resolved)
            val_preds = np.asarray(model_obj.predict(val_df[feature_cols]), dtype=float)
            test_preds = np.asarray(model_obj.predict(test_df[feature_cols]), dtype=float)

            val_det = self.evaluate_detailed(y_val, val_preds, model_name=label)
            test_det = self.evaluate_detailed(y_test, test_preds, model_name=label)
            comparison_rows.append(
                {
                    "model_name": label,
                    "is_primary_model": is_primary,
                    "val_rmse": val_det["rmse"],
                    "test_rmse": test_det["rmse"],
                    "rmse_shift_test_minus_val": round(test_det["rmse"] - val_det["rmse"], 4),
                    "val_mae": val_det["mae"],
                    "test_mae": test_det["mae"],
                    "val_mape": val_det["mape"],
                    "test_mape": test_det["mape"],
                    "val_r2": val_det["r2"],
                    "test_r2": test_det["r2"],
                    "test_max_error_kg": test_det["max_error_kg"],
                    "test_mean_bias_kg": test_det["mean_bias_kg"],
                    "test_min_predicted_kg": test_det["min_predicted_kg"],
                    "test_negative_preds": test_det["num_negative_predictions"],
                }
            )

        comparison_df = pd.DataFrame(comparison_rows).sort_values(by="test_rmse", ascending=True).reset_index(drop=True)

        evaluation_payload: Dict[str, Any] = {
            "primary_model_name": primary_model_name,
            "primary_model_path": str(cfg.best_model_path),
            "retrained_on_test": False,
            "test_split_info": split_info["test"],
            "validation_summary": overall_val,
            "test_summary": overall_test,
            "generalization_shift": {
                "rmse_diff_test_minus_val": round(overall_test["rmse"] - overall_val["rmse"], 4),
                "mae_diff_test_minus_val": round(overall_test["mae"] - overall_val["mae"], 4),
                "mape_diff_test_minus_val": round(overall_test["mape"] - overall_val["mape"], 4),
                "r2_diff_test_minus_val": round(overall_test["r2"] - overall_val["r2"], 4),
            },
            "breakdown_by_batch": by_batch,
            "breakdown_by_breed": by_breed,
            "breakdown_by_growth_stage": by_growth_stage,
            "reference_models_comparison": comparison_df.to_dict(orient="records"),
        }

        target_json = Path(evaluation_json_path) if evaluation_json_path is not None else cfg.g4_1_evaluation_json_path
        target_csv = Path(comparison_csv_path) if comparison_csv_path is not None else cfg.g4_1_comparison_csv_path
        target_preds = Path(predictions_csv_path) if predictions_csv_path is not None else cfg.g4_1_predictions_csv_path

        target_json.parent.mkdir(parents=True, exist_ok=True)
        with open(target_json, "w", encoding="utf-8") as f:
            json.dump(evaluation_payload, f, indent=2, ensure_ascii=False)

        comparison_df.to_csv(target_csv, index=False)
        predictions_df.to_csv(target_preds, index=False)

        return evaluation_payload, comparison_df, predictions_df

    def compute_shap_and_importance(
        self,
        config: Optional[ProjectConfig] = None,
        features_path: Optional[Path] = None,
        split_info_path: Optional[Path] = None,
        importance_csv_path: Optional[Path] = None,
        n_repeats: int = 15,
    ) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """Extract SHAP TreeExplainer values, permutation importance, and impurity importance on Test."""
        cfg = config or ProjectConfig()
        processor = FeedDataProcessor(cfg)

        test_df, _ = processor.load_test_split(
            features_path=features_path,
            split_info_path=split_info_path,
        )

        with open(cfg.model_metadata_path, encoding="utf-8") as f:
            metadata: Dict[str, Any] = json.load(f)

        feature_cols: List[str] = list(metadata["feature_columns"])
        y_test = test_df[cfg.target_column].to_numpy(dtype=float)

        pipeline = joblib.load(cfg.best_model_path)
        preprocessor = pipeline.named_steps["preprocessor"]
        regressor = pipeline.named_steps["regressor"]

        x_test_transformed = preprocessor.transform(test_df[feature_cols])
        feature_names = list(preprocessor.get_feature_names_out())
        x_test_transformed_df = pd.DataFrame(x_test_transformed, columns=feature_names)

        explainer = shap.TreeExplainer(regressor)
        shap_values = np.asarray(explainer.shap_values(x_test_transformed), dtype=float)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 0]

        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        shap_share_pct = (mean_abs_shap / np.maximum(np.sum(mean_abs_shap), 1e-12)) * 100.0

        impurity_imp = (
            np.asarray(regressor.feature_importances_, dtype=float)
            if hasattr(regressor, "feature_importances_")
            else np.zeros(len(feature_names), dtype=float)
        )
        impurity_pct = (impurity_imp / np.maximum(np.sum(impurity_imp), 1e-12)) * 100.0

        perm = permutation_importance(
            regressor,
            x_test_transformed,
            y_test,
            scoring="neg_root_mean_squared_error",
            n_repeats=n_repeats,
            random_state=cfg.random_state,
            n_jobs=1,
        )

        importance_df = pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap_kg": np.round(mean_abs_shap, 4),
                "shap_share_pct": np.round(shap_share_pct, 2),
                "permutation_rmse_increase_kg": np.round(perm.importances_mean, 4),
                "permutation_std_kg": np.round(perm.importances_std, 4),
                "impurity_importance": np.round(impurity_imp, 6),
                "impurity_share_pct": np.round(impurity_pct, 2),
            }
        ).sort_values(by="mean_abs_shap_kg", ascending=False).reset_index(drop=True)
        importance_df.insert(0, "shap_rank", np.arange(1, len(importance_df) + 1))

        target_csv = (
            Path(importance_csv_path)
            if importance_csv_path is not None
            else cfg.g4_2_feature_importance_path
        )
        target_csv.parent.mkdir(parents=True, exist_ok=True)
        importance_df.to_csv(target_csv, index=False)

        return importance_df, shap_values, x_test_transformed_df

    def analyze_test_errors(
        self,
        config: Optional[ProjectConfig] = None,
        predictions_csv_path: Optional[Path] = None,
        importance_df: Optional[pd.DataFrame] = None,
        top_errors_csv_path: Optional[Path] = None,
        summary_json_path: Optional[Path] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Extract Top 10 absolute & percentage Test errors and categorize root causes."""
        cfg = config or ProjectConfig()
        processor = FeedDataProcessor(cfg)

        train_df, _, _ = processor.load_train_val_splits()
        train_min_flock = float(train_df["flock_size"].min())
        train_max_flock = float(train_df["flock_size"].max())

        preds_path = Path(predictions_csv_path) if predictions_csv_path is not None else cfg.g4_1_predictions_csv_path
        if not preds_path.exists():
            raise FileNotFoundError(f"G4.1 test predictions not found: {preds_path}")
        preds_df = pd.read_csv(preds_path, parse_dates=[cfg.date_column])

        def _classify_cause(row: pd.Series) -> Tuple[str, str]:
            tags: List[str] = []
            flock = float(row["flock_size"])
            age = int(row["age_days"])
            thi = float(row["thi"])
            temp_dev = float(row["temp_deviation_c"])

            if flock < train_min_flock or flock > train_max_flock:
                tags.append("Quy mô đàn ngoài miền Train")
            if age == 1:
                tags.append("Khởi động ngày 1 (feed_lag_1=0)")
            if age >= 36:
                tags.append("Giai đoạn cuối Tuần 6–7 (lượng ăn cao)")
            if thi >= float(cfg.thi_thresholds["alert_max"]) or abs(temp_dev) >= 3.0:
                tags.append("Biến động nhiệt ẩm / Stress nhiệt-lạnh")

            if age == 1:
                primary = "Khởi động ngày đầu (age_days == 1, feed_lag_1 = 0)"
            elif flock < train_min_flock or flock > train_max_flock:
                primary = "Ngoại suy quy mô đàn (flock_size ngoài miền Train)"
            elif age >= 36:
                primary = "Giai đoạn cuối xuất chuồng (Tuần 6–7, lượng ăn lớn)"
            elif thi >= float(cfg.thi_thresholds["alert_max"]) or abs(temp_dev) >= 3.0:
                primary = "Biến động thời tiết / Stress nhiệt hoặc lạnh"
            else:
                primary = "Dao động sinh học bình thường"

            tag_str = " + ".join(tags) if tags else primary
            return primary, tag_str

        causes = preds_df.apply(_classify_cause, axis=1)
        preds_df["error_cause_group"] = [c[0] for c in causes]
        preds_df["error_cause_detail"] = [c[1] for c in causes]

        export_cols = [
            "date",
            "batch_id",
            "barn_id",
            "breed",
            "age_days",
            "growth_stage",
            "flock_size",
            "temperature_c",
            "humidity_pct",
            "thi",
            "temp_deviation_c",
            "feed_lag_1",
            "actual_feed_kg",
            "predicted_feed_kg",
            "residual_kg",
            "abs_error_kg",
            "pct_error",
            "error_cause_group",
            "error_cause_detail",
        ]

        top_abs = preds_df.nlargest(10, "abs_error_kg")[export_cols].copy()
        top_abs.insert(0, "error_rank", np.arange(1, len(top_abs) + 1))
        top_abs.insert(0, "rank_type", "top_10_abs_error_kg")

        top_pct = preds_df.nlargest(10, "pct_error")[export_cols].copy()
        top_pct.insert(0, "error_rank", np.arange(1, len(top_pct) + 1))
        top_pct.insert(0, "rank_type", "top_10_pct_error")

        top_errors_df = pd.concat([top_abs, top_pct], ignore_index=True)

        target_top_csv = (
            Path(top_errors_csv_path) if top_errors_csv_path is not None else cfg.g4_2_top_errors_path
        )
        target_top_csv.parent.mkdir(parents=True, exist_ok=True)
        top_errors_df.to_csv(target_top_csv, index=False)

        cause_breakdown = self.evaluate_by_group(
            preds_df,
            group_col="error_cause_group",
            extra_context_cols=["actual_feed_kg", "flock_size", "thi"],
        )
        for row in cause_breakdown:
            row["pct_of_test_samples"] = round(row["num_samples"] / len(preds_df) * 100.0, 2)
        cause_breakdown.sort(key=lambda r: r["rmse"], reverse=True)

        out_of_domain_mask = (preds_df["flock_size"] < train_min_flock) | (preds_df["flock_size"] > train_max_flock)

        summary_payload: Dict[str, Any] = {
            "total_test_samples": int(len(preds_df)),
            "train_flock_size_range": [int(train_min_flock), int(train_max_flock)],
            "test_flock_size_range": [int(preds_df["flock_size"].min()), int(preds_df["flock_size"].max())],
            "out_of_domain_flock_samples": int(out_of_domain_mask.sum()),
            "out_of_domain_batches": sorted(preds_df.loc[out_of_domain_mask, "batch_id"].unique().tolist()),
            "error_cause_breakdown": cause_breakdown,
            "top_5_abs_errors_preview": top_abs.head(5).assign(
                date=lambda d: d["date"].dt.strftime("%Y-%m-%d")
            ).to_dict(orient="records"),
            "top_5_pct_errors_preview": top_pct.head(5).assign(
                date=lambda d: d["date"].dt.strftime("%Y-%m-%d")
            ).to_dict(orient="records"),
            "top_10_shap_features": (
                importance_df.head(10).to_dict(orient="records") if importance_df is not None else []
            ),
            "improvement_recommendations": [
                "Chuẩn hóa biến mục tiêu thành định mức trên mỗi con (feed_per_bird_g = feed_consumption_kg * 1000 / flock_size) rồi nhân lại với flock_size / 1000 sau dự báo để loại bỏ hoàn toàn giới hạn ngoại suy quy mô đàn (flock_size < 8.781) của mô hình cây.",
                "Khởi tạo đặc trưng feed_lag_1 cho ngày tuổi đầu tiên (age_days == 1) bằng định mức chuẩn theo giống gà và quy mô đàn thay vì 0.0 (hoặc dùng nhánh mô hình riêng cho ngày 1) nhằm triệt tiêu sai số khởi động lạnh (13–20% MAPE ngày 1).",
                "Bổ sung dữ liệu đa năm đầy đủ cả 4 mùa và các đợt rét đậm mùa đông để mô hình học chính xác hơn phản ứng tăng ăn sinh nhiệt khi nhiệt độ xuống thấp dưới 19°C ở giai đoạn xuất chuồng Tuần 6–7.",
            ],
        }

        target_summary = (
            Path(summary_json_path) if summary_json_path is not None else cfg.g4_2_summary_json_path
        )
        target_summary.parent.mkdir(parents=True, exist_ok=True)
        with open(target_summary, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2, ensure_ascii=False)

        return top_errors_df, summary_payload

    def run_shap_and_error_analysis(
        self,
        config: Optional[ProjectConfig] = None,
    ) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Execute full G4.2 SHAP feature explanation and Test error root-cause analysis."""
        cfg = config or ProjectConfig()
        importance_df, shap_values, x_test_transformed_df = self.compute_shap_and_importance(config=cfg)
        top_errors_df, summary_payload = self.analyze_test_errors(
            config=cfg,
            importance_df=importance_df,
        )
        return importance_df, shap_values, x_test_transformed_df, top_errors_df, summary_payload

    @staticmethod
    def compare_models(results: List[EvaluationMetrics]) -> pd.DataFrame:
        """Return a summary DataFrame of model metrics sorted by lowest RMSE."""
        if not results:
            return pd.DataFrame(columns=["model_name", "rmse", "mae", "mape", "r2"])
        df = pd.DataFrame([metric.to_dict() for metric in results])
        return df.sort_values(by="rmse", ascending=True).reset_index(drop=True)


if __name__ == "__main__":
    evaluator = RegressionEvaluator()
    report, comp_df, preds_df = evaluator.run_test_evaluation()
    print(f"Primary model evaluated on locked Test ({len(preds_df)} rows): {report['primary_model_name']}")
    print("Test Summary:", report["test_summary"])
    print("\nReference Comparison (Validation vs Test):")
    print(
        comp_df[
            ["model_name", "val_rmse", "test_rmse", "val_mape", "test_mape", "test_r2", "test_min_predicted_kg"]
        ].to_string(index=False)
    )
