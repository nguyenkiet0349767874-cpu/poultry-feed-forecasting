"""Data ingestion, cleaning, batch-wise imputation, feature preprocessing, and splitting."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from src.config import ProjectConfig


class FeedDataProcessor:
    """Object-oriented pipeline for cleaning and preprocessing poultry farm feed datasets."""

    _ROUNDING_DECIMALS: Dict[str, int] = {
        "avg_weight_g": 1,
        "temperature_c": 1,
        "humidity_pct": 1,
        "lighting_hours": 1,
        "feed_consumption_kg": 2,
    }

    def __init__(self, config: Optional[ProjectConfig] = None) -> None:
        self.config = config or ProjectConfig()

    def load_raw_data(self, file_path: Optional[Path] = None) -> pd.DataFrame:
        """Load raw dataset from CSV or Parquet (defaults to configured raw_data_path)."""
        path = Path(file_path) if file_path is not None else self.config.raw_data_path
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path, parse_dates=[self.config.date_column])
        if suffix == ".parquet":
            return pd.read_parquet(path)
        raise ValueError(f"Unsupported file format: {suffix}")

    def validate_schema(self, df: pd.DataFrame) -> None:
        """Verify that required input and target columns exist in the dataframe."""
        missing_cols = [col for col in self.config.required_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

    def _compute_numeric_stats(self, df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Collect min, max, and mean summary statistics for numeric and target columns."""
        cols = [c for c in [*self.config.numeric_features, self.config.target_column] if c in df.columns]
        stats: Dict[str, Dict[str, float]] = {}
        for col in cols:
            series = df[col].dropna()
            stats[col] = {
                "min": round(float(series.min()), 4) if not series.empty else float("nan"),
                "max": round(float(series.max()), 4) if not series.empty else float("nan"),
                "mean": round(float(series.mean()), 4) if not series.empty else float("nan"),
            }
        return stats

    def detect_and_mask_outliers(
        self,
        df: pd.DataFrame,
        iqr_multiplier: float = 3.0,
        min_group_size: int = 10,
    ) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Flag physical-bound and age-week local anomalies, converting them to NaN.

        Combines global domain physical bounds with robust per-age-week IQR bounds
        (normalizing feed consumption by flock size to account for barn capacity).
        """
        masked = df.copy()
        outlier_counts: Dict[str, int] = {}

        # Layer 1: Hard physical and biological domain bounds
        for col, (low, high) in self.config.physical_bounds.items():
            if col not in masked.columns:
                continue
            invalid_mask = masked[col].notna() & ((masked[col] < low) | (masked[col] > high))
            outlier_counts[col] = int(invalid_mask.sum())
            if invalid_mask.any():
                masked.loc[invalid_mask, col] = np.nan

        # Layer 2: Age-week local IQR outlier check to catch age-inappropriate glitches
        if "age_days" in masked.columns:
            age_week = (masked["age_days"].fillna(1) - 1) // 7 + 1
            local_check_cols = ["avg_weight_g", "temperature_c", "humidity_pct"]

            for col in local_check_cols:
                if col not in masked.columns:
                    continue
                local_mask = self._group_iqr_outlier_mask(
                    masked[col], age_week, iqr_multiplier=iqr_multiplier, min_group_size=min_group_size
                )
                if local_mask.any():
                    outlier_counts[col] = outlier_counts.get(col, 0) + int(local_mask.sum())
                    masked.loc[local_mask, col] = np.nan

            # Check feed intake normalized per bird against age-week peers
            target_col = self.config.target_column
            if {target_col, "flock_size"}.issubset(masked.columns):
                feed_per_bird = (masked[target_col] * 1000.0) / masked["flock_size"].replace(0, np.nan)
                feed_local_mask = self._group_iqr_outlier_mask(
                    feed_per_bird, age_week, iqr_multiplier=iqr_multiplier, min_group_size=min_group_size
                )
                if feed_local_mask.any():
                    outlier_counts[target_col] = outlier_counts.get(target_col, 0) + int(feed_local_mask.sum())
                    masked.loc[feed_local_mask, target_col] = np.nan

        return masked, outlier_counts

    @staticmethod
    def _group_iqr_outlier_mask(
        series: pd.Series,
        groups: pd.Series,
        iqr_multiplier: float = 3.0,
        min_group_size: int = 10,
    ) -> pd.Series:
        """Return a boolean mask for values outside [Q1 - k*IQR, Q3 + k*IQR] per group."""
        counts = series.groupby(groups).transform("count")
        q1 = series.groupby(groups).transform(lambda s: s.quantile(0.25))
        q3 = series.groupby(groups).transform(lambda s: s.quantile(0.75))
        iqr = (q3 - q1).clip(lower=1e-6)
        eligible = series.notna() & (counts >= min_group_size)
        return eligible & ((series < q1 - iqr_multiplier * iqr) | (series > q3 + iqr_multiplier * iqr))

    def impute_missing_by_batch(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Sort within each batch by age and linearly interpolate missing values without cross-batch leakage."""
        batch_col = self.config.batch_column
        sort_cols = [c for c in (batch_col, "age_days", self.config.date_column) if c in df.columns]
        imputed = df.sort_values(by=sort_cols).reset_index(drop=True)

        target_numeric_cols = [
            c for c in [*self.config.numeric_features, self.config.target_column] if c in imputed.columns
        ]
        imputed_counts: Dict[str, int] = {col: int(imputed[col].isna().sum()) for col in target_numeric_cols}

        for col in target_numeric_cols:
            if imputed_counts[col] == 0:
                continue
            if batch_col in imputed.columns:
                imputed[col] = imputed.groupby(batch_col, group_keys=False)[col].transform(
                    lambda s: s.interpolate(method="linear").bfill().ffill()
                )
            else:
                imputed[col] = imputed[col].interpolate(method="linear").bfill().ffill()

            if col in self._ROUNDING_DECIMALS:
                imputed[col] = imputed[col].round(self._ROUNDING_DECIMALS[col])
            elif pd.api.types.is_integer_dtype(df[col]):
                imputed[col] = imputed[col].round().astype(int)

        remaining_missing = int(imputed[target_numeric_cols].isna().sum().sum())
        if remaining_missing > 0:
            raise ValueError(
                f"Batch-wise interpolation left {remaining_missing} missing values (e.g., an entirely missing batch)."
            )

        return imputed, imputed_counts

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run full G2.2 data cleaning: deduplication, outlier masking, and batch-wise imputation."""
        deduped = df.copy().drop_duplicates()
        masked, _ = self.detect_and_mask_outliers(deduped)
        cleaned, _ = self.impute_missing_by_batch(masked)

        order_cols = [
            c for c in (self.config.date_column, "barn_id", self.config.batch_column) if c in cleaned.columns
        ]
        if order_cols:
            cleaned = cleaned.sort_values(by=order_cols).reset_index(drop=True)
        return cleaned

    def build_preprocessing_pipeline(
        self,
        numeric_features: Optional[Sequence[str]] = None,
        categorical_features: Optional[Sequence[str]] = None,
        scaler_type: str = "standard",
    ) -> ColumnTransformer:
        """Create an unfitted scikit-learn ColumnTransformer for train-only fitting.

        Args:
            numeric_features: Numeric column names to impute and scale.
            categorical_features: Categorical column names to impute and one-hot encode.
            scaler_type: Either 'standard' (StandardScaler) or 'robust' (RobustScaler).
        """
        num_cols = list(numeric_features) if numeric_features is not None else list(self.config.numeric_features)
        cat_cols = (
            list(categorical_features)
            if categorical_features is not None
            else list(self.config.categorical_features)
        )

        scaler_key = scaler_type.lower()
        if scaler_key == "standard":
            scaler = StandardScaler()
        elif scaler_key == "robust":
            scaler = RobustScaler()
        else:
            raise ValueError("scaler_type must be 'standard' or 'robust'.")

        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler),
            ]
        )
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, num_cols),
                ("cat", categorical_transformer, cat_cols),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )

    def run_cleaning_pipeline(
        self,
        input_path: Optional[Path] = None,
        output_path: Optional[Path] = None,
        summary_path: Optional[Path] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Execute end-to-end G2.2 cleaning on raw CSV and export clean dataset + JSON summary."""
        raw_df = self.load_raw_data(input_path)
        self.validate_schema(raw_df)

        rows_before = int(len(raw_df))
        missing_before = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns}
        stats_before = self._compute_numeric_stats(raw_df)

        deduped_df = raw_df.copy().drop_duplicates()
        duplicates_removed = rows_before - int(len(deduped_df))

        masked_df, outliers_detected = self.detect_and_mask_outliers(deduped_df)
        cleaned_df, values_imputed = self.impute_missing_by_batch(masked_df)

        order_cols = [
            c for c in (self.config.date_column, "barn_id", self.config.batch_column) if c in cleaned_df.columns
        ]
        if order_cols:
            cleaned_df = cleaned_df.sort_values(by=order_cols).reset_index(drop=True)

        target_output = Path(output_path) if output_path is not None else self.config.clean_data_path
        target_output.parent.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(target_output, index=False)

        missing_after = {col: int(cleaned_df[col].isna().sum()) for col in cleaned_df.columns}
        summary: Dict[str, Any] = {
            "input_path": str(Path(input_path) if input_path is not None else self.config.raw_data_path),
            "output_path": str(target_output),
            "rows_before": rows_before,
            "rows_after": int(len(cleaned_df)),
            "duplicates_removed": duplicates_removed,
            "outliers_detected_per_column": outliers_detected,
            "total_outliers_detected": int(sum(outliers_detected.values())),
            "missing_before_per_column": missing_before,
            "total_values_imputed_per_column": values_imputed,
            "missing_after_per_column": missing_after,
            "statistics_before": stats_before,
            "statistics_after": self._compute_numeric_stats(cleaned_df),
        }

        target_summary = Path(summary_path) if summary_path is not None else self.config.cleaning_summary_path
        target_summary.parent.mkdir(parents=True, exist_ok=True)
        with open(target_summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        return cleaned_df, summary

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create domain features such as Temperature-Humidity Index (THI)."""
        featured = df.copy()
        if {"temperature_c", "humidity_pct"}.issubset(featured.columns):
            temp = featured["temperature_c"]
            rh = featured["humidity_pct"] / 100.0
            featured["thi"] = 0.8 * temp + rh * (temp - 14.4) + 46.4
        return featured

    @staticmethod
    def split_chronological(
        df: pd.DataFrame,
        date_column: str,
        train_ratio: float = 0.8,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split time-series data chronologically without shuffling to avoid leakage."""
        if not 0.0 < train_ratio < 1.0:
            raise ValueError("train_ratio must be strictly between 0 and 1.")
        if date_column not in df.columns:
            raise ValueError(f"Date column '{date_column}' not found in dataframe.")

        sorted_df = df.sort_values(by=date_column).reset_index(drop=True)
        split_idx = int(len(sorted_df) * train_ratio)
        return sorted_df.iloc[:split_idx].copy(), sorted_df.iloc[split_idx:].copy()


if __name__ == "__main__":
    processor = FeedDataProcessor()
    clean_df, report = processor.run_cleaning_pipeline()
    print(f"Clean dataset saved to: {report['output_path']} (shape={clean_df.shape})")
    print(f"Total outliers masked: {report['total_outliers_detected']}")
    print(f"Remaining missing values: {sum(report['missing_after_per_column'].values())}")
