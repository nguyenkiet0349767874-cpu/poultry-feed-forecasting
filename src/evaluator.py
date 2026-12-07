"""Regression evaluation metrics and model comparison utilities."""

from dataclasses import asdict, dataclass
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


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
    """Computes and compares regression metrics (RMSE, MAE, MAPE, R2)."""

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

    @staticmethod
    def compare_models(results: List[EvaluationMetrics]) -> pd.DataFrame:
        """Return a summary DataFrame of model metrics sorted by lowest RMSE."""
        if not results:
            return pd.DataFrame(columns=["model_name", "rmse", "mae", "mape", "r2"])
        df = pd.DataFrame([metric.to_dict() for metric in results])
        return df.sort_values(by="rmse", ascending=True).reset_index(drop=True)
