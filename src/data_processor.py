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

    def _load_dataset(self, path: Path) -> pd.DataFrame:
        """Load dataset from CSV or Parquet with parsed date column."""
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path, parse_dates=[self.config.date_column])
        if suffix == ".parquet":
            return pd.read_parquet(path)
        raise ValueError(f"Unsupported file format: {suffix}")

    def load_raw_data(self, file_path: Optional[Path] = None) -> pd.DataFrame:
        """Load raw dataset from CSV or Parquet (defaults to configured raw_data_path)."""
        path = Path(file_path) if file_path is not None else self.config.raw_data_path
        return self._load_dataset(path)

    def load_clean_data(self, file_path: Optional[Path] = None) -> pd.DataFrame:
        """Load cleaned dataset from CSV or Parquet (defaults to configured clean_data_path)."""
        path = Path(file_path) if file_path is not None else self.config.clean_data_path
        return self._load_dataset(path)

    def load_features_data(self, file_path: Optional[Path] = None) -> pd.DataFrame:
        """Load engineered features dataset (defaults to configured features_data_path)."""
        path = Path(file_path) if file_path is not None else self.config.features_data_path
        return self._load_dataset(path)

    def _load_split_context(
        self,
        features_path: Optional[Path] = None,
        split_info_path: Optional[Path] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any], set[str], set[str], set[str]]:
        """Load engineered features and validate disjoint Train/Val/Test batch sets."""
        df = self.load_features_data(features_path)
        info_path = Path(split_info_path) if split_info_path is not None else self.config.split_info_path
        if not info_path.exists():
            raise FileNotFoundError(f"Split metadata not found: {info_path}")

        with open(info_path, encoding="utf-8") as f:
            split_info: Dict[str, Any] = json.load(f)

        train_batches = set(split_info["train"]["batches"])
        val_batches = set(split_info["val"]["batches"])
        test_batches = set(split_info["test"]["batches"])

        if (
            not train_batches.isdisjoint(val_batches)
            or not train_batches.isdisjoint(test_batches)
            or not val_batches.isdisjoint(test_batches)
        ):
            raise ValueError("Train, validation, and test batches must be strictly disjoint.")

        return df, split_info, train_batches, val_batches, test_batches

    def load_train_val_splits(
        self,
        features_path: Optional[Path] = None,
        split_info_path: Optional[Path] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Load strictly the Train and Validation splits defined in data_split_info.json."""
        df, split_info, train_batches, val_batches, _ = self._load_split_context(
            features_path=features_path,
            split_info_path=split_info_path,
        )
        batch_col = self.config.batch_column
        train_df = df[df[batch_col].isin(train_batches)].copy().reset_index(drop=True)
        val_df = df[df[batch_col].isin(val_batches)].copy().reset_index(drop=True)
        if train_df.empty or val_df.empty:
            raise ValueError("Loaded train and validation splits must not be empty.")
        return train_df, val_df, split_info

    def load_test_split(
        self,
        features_path: Optional[Path] = None,
        split_info_path: Optional[Path] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Unlock and load the held-out Test split defined in data_split_info.json (G4.1+)."""
        df, split_info, _, _, test_batches = self._load_split_context(
            features_path=features_path,
            split_info_path=split_info_path,
        )
        batch_col = self.config.batch_column
        sort_cols = [c for c in (batch_col, "age_days", self.config.date_column) if c in df.columns]
        test_df = df[df[batch_col].isin(test_batches)].sort_values(by=sort_cols).copy().reset_index(drop=True)
        if test_df.empty:
            raise ValueError("Loaded test split must not be empty.")
        return test_df, split_info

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

    def engineer_features(
        self,
        df: pd.DataFrame,
        preserve_existing_lags: bool = False,
    ) -> pd.DataFrame:
        """Create biological, environmental, and leakage-free time-series features.

        Time-series features (`feed_lag_1`, `feed_rolling_mean_3d`, `weight_gain_1d`)
        are computed strictly within each `batch_id` sorted by `age_days`. On Day 1
        (`age_days == 1`) where prior history does not exist, missing lag/diff values
        are initialized to 0.0 (never `bfill()`) to prevent any future target leakage.

        Args:
            df: Input dataframe containing cleaned base columns.
            preserve_existing_lags: When True (serving/inference mode), preserve
                already supplied `feed_lag_1`, `feed_rolling_mean_3d`, or
                `weight_gain_1d` columns and support `prev_avg_weight_g` for single-day
                inference without requiring `feed_consumption_kg`.
        """
        batch_col = self.config.batch_column
        date_col = self.config.date_column
        target_col = self.config.target_column

        sort_cols = [c for c in (batch_col, "age_days", date_col) if c in df.columns]
        if sort_cols and not (preserve_existing_lags and len(df) == 1):
            featured = df.sort_values(by=sort_cols).reset_index(drop=True).copy()
        else:
            featured = df.copy().reset_index(drop=True)

        # 1. Environmental & heat-stress features (identical in training and serving)
        temp = featured["temperature_c"].astype(float)
        rh = featured["humidity_pct"].astype(float) / 100.0
        featured["thi"] = (0.8 * temp + rh * (temp - 14.4) + 46.4).round(2)

        age = featured["age_days"].to_numpy(dtype=float)
        # Recommended comfort temperature drops linearly from 32.0 C (day 1) to 21.0 C (day 28+)
        featured["optimal_temp_c"] = np.round(
            np.where(age >= 28.0, 21.0, 32.0 - (32.0 - 21.0) * (age - 1.0) / 27.0),
            2,
        )
        featured["temp_deviation_c"] = (temp - featured["optimal_temp_c"]).round(2)

        # 2. Biological & cyclical calendar features
        featured["total_biomass_kg"] = (
            featured["flock_size"].astype(float) * featured["avg_weight_g"].astype(float) / 1000.0
        ).round(2)
        daily_starting_birds = np.maximum(
            featured["flock_size"].astype(float) + featured["mortality_count"].astype(float),
            1.0,
        )
        featured["mortality_rate_pct"] = (
            (featured["mortality_count"].astype(float) / daily_starting_birds) * 100.0
        ).round(4)

        months = pd.to_datetime(featured[date_col]).dt.month
        featured["month_sin"] = np.round(np.sin(2.0 * np.pi * months / 12.0), 4)
        featured["month_cos"] = np.round(np.cos(2.0 * np.pi * months / 12.0), 4)

        # 3. Leakage-free lag & rolling features per batch (Day 1 initialized to 0.0)
        has_batch = batch_col in featured.columns

        if not (preserve_existing_lags and "weight_gain_1d" in featured.columns):
            if preserve_existing_lags and "prev_avg_weight_g" in featured.columns:
                raw_gain = featured["avg_weight_g"].astype(float) - featured["prev_avg_weight_g"].astype(float)
                featured["weight_gain_1d"] = np.where(age <= 1.0, 0.0, raw_gain).round(2)
            elif has_batch:
                featured["weight_gain_1d"] = (
                    featured.groupby(batch_col, group_keys=False)["avg_weight_g"].diff().fillna(0.0).round(2)
                )
            else:
                featured["weight_gain_1d"] = featured["avg_weight_g"].diff().fillna(0.0).round(2)

        need_lag_1 = not (preserve_existing_lags and "feed_lag_1" in featured.columns)
        need_roll_3 = not (preserve_existing_lags and "feed_rolling_mean_3d" in featured.columns)

        if target_col in featured.columns and (need_lag_1 or need_roll_3):
            if has_batch:
                grouped_target = featured.groupby(batch_col, group_keys=False)[target_col]
                if need_lag_1:
                    featured["feed_lag_1"] = grouped_target.shift(1).fillna(0.0).round(2)
                if need_roll_3:
                    featured["feed_rolling_mean_3d"] = (
                        grouped_target.transform(lambda s: s.shift(1).rolling(window=3, min_periods=1).mean())
                        .fillna(0.0)
                        .round(2)
                    )
            else:
                if need_lag_1:
                    featured["feed_lag_1"] = featured[target_col].shift(1).fillna(0.0).round(2)
                if need_roll_3:
                    featured["feed_rolling_mean_3d"] = (
                        featured[target_col].shift(1).rolling(window=3, min_periods=1).mean().fillna(0.0).round(2)
                    )
        else:
            if need_lag_1:
                featured["feed_lag_1"] = 0.0
            if need_roll_3:
                featured["feed_rolling_mean_3d"] = featured["feed_lag_1"].astype(float).round(2)

        return featured

    def split_batches_chronological(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Split batches chronologically by start date into train, validation, and test sets."""
        batch_col = self.config.batch_column
        date_col = self.config.date_column

        if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1.0:
            raise ValueError("train_ratio and val_ratio must be positive with sum < 1.0.")

        batch_timeline = (
            df.groupby(batch_col, as_index=False)
            .agg(start_date=(date_col, "min"), end_date=(date_col, "max"))
            .sort_values(by=["start_date", batch_col])
            .reset_index(drop=True)
        )
        n_batches = len(batch_timeline)
        if n_batches < 3:
            raise ValueError("At least 3 batches are required for train/val/test split.")

        n_train = max(1, int(round(n_batches * train_ratio)))
        n_val = max(1, int(round(n_batches * val_ratio)))
        if n_train + n_val >= n_batches:
            n_val = max(1, n_batches - n_train - 1)

        train_batches = batch_timeline.iloc[:n_train][batch_col].tolist()
        val_batches = batch_timeline.iloc[n_train : n_train + n_val][batch_col].tolist()
        test_batches = batch_timeline.iloc[n_train + n_val :][batch_col].tolist()

        train_df = df[df[batch_col].isin(train_batches)].copy()
        val_df = df[df[batch_col].isin(val_batches)].copy()
        test_df = df[df[batch_col].isin(test_batches)].copy()

        def _split_summary(sub_df: pd.DataFrame, batch_list: list[str]) -> Dict[str, Any]:
            return {
                "num_batches": len(batch_list),
                "num_rows": int(len(sub_df)),
                "batches": batch_list,
                "start_date": str(pd.to_datetime(sub_df[date_col]).min().date()),
                "end_date": str(pd.to_datetime(sub_df[date_col]).max().date()),
            }

        split_info: Dict[str, Any] = {
            "strategy": "chronological_batch_split",
            "total_batches": n_batches,
            "total_rows": int(len(df)),
            "train": _split_summary(train_df, train_batches),
            "val": _split_summary(val_df, val_batches),
            "test": _split_summary(test_df, test_batches),
        }
        return train_df, val_df, test_df, split_info

    def run_feature_engineering_pipeline(
        self,
        input_path: Optional[Path] = None,
        output_path: Optional[Path] = None,
        split_info_path: Optional[Path] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Execute G2.3 feature engineering and chronological batch split, saving CSV + JSON."""
        clean_df = self.load_clean_data(input_path)
        self.validate_schema(clean_df)

        featured_df = self.engineer_features(clean_df)
        train_df, val_df, test_df, split_info = self.split_batches_chronological(featured_df)

        split_map = {}
        for batch_id in split_info["train"]["batches"]:
            split_map[batch_id] = "train"
        for batch_id in split_info["val"]["batches"]:
            split_map[batch_id] = "val"
        for batch_id in split_info["test"]["batches"]:
            split_map[batch_id] = "test"
        featured_df["split"] = featured_df[self.config.batch_column].map(split_map)

        order_cols = [
            c for c in (self.config.date_column, "barn_id", self.config.batch_column) if c in featured_df.columns
        ]
        if order_cols:
            featured_df = featured_df.sort_values(by=order_cols).reset_index(drop=True)

        target_output = Path(output_path) if output_path is not None else self.config.features_data_path
        target_output.parent.mkdir(parents=True, exist_ok=True)
        featured_df.to_csv(target_output, index=False)

        target_split_info = (
            Path(split_info_path) if split_info_path is not None else self.config.split_info_path
        )
        target_split_info.parent.mkdir(parents=True, exist_ok=True)
        with open(target_split_info, "w", encoding="utf-8") as f:
            json.dump(split_info, f, indent=2, ensure_ascii=False)

        return featured_df, split_info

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
    featured_df, split_info = processor.run_feature_engineering_pipeline()
    print(f"Clean dataset saved to: {report['output_path']} (shape={clean_df.shape})")
    print(f"Features dataset saved to: {processor.config.features_data_path} (shape={featured_df.shape})")
    print(
        f"Split counts -> train: {split_info['train']['num_rows']}, "
        f"val: {split_info['val']['num_rows']}, test: {split_info['test']['num_rows']}"
    )
