"""Data ingestion, validation, feature engineering, and chronological splitting."""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from src.config import ProjectConfig


class FeedDataProcessor:
    """Object-oriented pipeline for preparing poultry farm feed datasets."""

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

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove exact duplicates and enforce valid non-negative numeric ranges."""
        cleaned = df.copy().drop_duplicates()
        for col in (
            "age_days",
            "flock_size",
            "mortality_count",
            "avg_weight_g",
            self.config.target_column,
        ):
            if col in cleaned.columns:
                cleaned = cleaned[cleaned[col] >= 0]
        return cleaned.reset_index(drop=True)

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
