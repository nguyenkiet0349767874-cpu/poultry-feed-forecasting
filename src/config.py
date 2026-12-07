"""Project configuration and directory management."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ProjectConfig:
    """Central configuration for paths, features, domain bounds, and modeling defaults."""

    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    target_column: str = "feed_consumption_kg"
    date_column: str = "date"
    batch_column: str = "batch_id"
    raw_data_filename: str = "poultry_feed_raw.csv"
    clean_data_filename: str = "poultry_feed_clean.csv"
    processed_data_filename: str = "poultry_feed_processed.csv"
    cleaning_summary_filename: str = "g2_2_cleaning_summary.json"
    random_state: int = 42

    id_columns: List[str] = field(default_factory=lambda: ["batch_id"])
    categorical_features: List[str] = field(default_factory=lambda: ["barn_id", "breed"])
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

    # Physical / biological valid intervals (min, max) used for raw sensor & entry anomaly detection
    physical_bounds: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "age_days": (1.0, 100.0),
            "flock_size": (1.0, 100000.0),
            "mortality_count": (0.0, 10000.0),
            "avg_weight_g": (25.0, 4800.0),
            "temperature_c": (10.0, 45.0),
            "humidity_pct": (20.0, 100.0),
            "lighting_hours": (0.0, 24.0),
            "feed_consumption_kg": (1e-6, 5000.0),
        }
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
    def clean_data_path(self) -> Path:
        return self.data_processed_dir / self.clean_data_filename

    @property
    def processed_data_path(self) -> Path:
        return self.data_processed_dir / self.processed_data_filename

    @property
    def models_dir(self) -> Path:
        return self.root_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.root_dir / "reports"

    @property
    def reports_figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def cleaning_summary_path(self) -> Path:
        return self.reports_dir / self.cleaning_summary_filename

    @property
    def required_columns(self) -> List[str]:
        return [
            self.date_column,
            *self.id_columns,
            *self.categorical_features,
            *self.numeric_features,
            self.target_column,
        ]
