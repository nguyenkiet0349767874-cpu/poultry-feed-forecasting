"""Project configuration and directory management."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class ProjectConfig:
    """Central configuration for paths, features, and modeling defaults."""

    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    target_column: str = "feed_consumption_kg"
    date_column: str = "date"
    raw_data_filename: str = "poultry_feed_raw.csv"
    processed_data_filename: str = "poultry_feed_processed.csv"
    random_state: int = 42

    group_columns: List[str] = field(default_factory=lambda: ["batch_id", "barn_id"])
    categorical_features: List[str] = field(default_factory=lambda: ["breed"])
    numeric_features: List[str] = field(
        default_factory=lambda: [
            "age_days",
            "flock_size",
            "mortality_count",
            "avg_weight_g",
            "temperature_c",
            "humidity_pct",
            "lighting_hours",
        ]
    )

    @property
    def data_raw_dir(self) -> Path:
        return self.root_dir / "data" / "raw"

    @property
    def data_processed_dir(self) -> Path:
        return self.root_dir / "data" / "processed"

    @property
    def raw_data_path(self) -> Path:
        return self.data_raw_dir / self.raw_data_filename

    @property
    def processed_data_path(self) -> Path:
        return self.data_processed_dir / self.processed_data_filename

    @property
    def models_dir(self) -> Path:
        return self.root_dir / "models"

    @property
    def reports_figures_dir(self) -> Path:
        return self.root_dir / "reports" / "figures"

    @property
    def required_columns(self) -> List[str]:
        return [
            self.date_column,
            *self.group_columns,
            *self.categorical_features,
            *self.numeric_features,
            self.target_column,
        ]
