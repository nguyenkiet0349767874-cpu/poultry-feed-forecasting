"""Project configuration and directory management."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class ProjectConfig:
    """Central configuration for paths, features, and modeling defaults."""

    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    target_column: str = "feed_consumption_kg"
    random_state: int = 42

    numeric_features: List[str] = field(
        default_factory=lambda: [
            "age_days",
            "flock_size",
            "avg_weight_kg",
            "temperature_c",
            "humidity_pct",
            "mortality_rate",
        ]
    )
    categorical_features: List[str] = field(default_factory=lambda: ["breed"])

    @property
    def data_raw_dir(self) -> Path:
        return self.root_dir / "data" / "raw"

    @property
    def data_processed_dir(self) -> Path:
        return self.root_dir / "data" / "processed"

    @property
    def models_dir(self) -> Path:
        return self.root_dir / "models"

    @property
    def reports_figures_dir(self) -> Path:
        return self.root_dir / "reports" / "figures"

    @property
    def required_columns(self) -> List[str]:
        return [*self.numeric_features, *self.categorical_features, self.target_column]
