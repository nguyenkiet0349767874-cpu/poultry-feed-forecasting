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
    features_data_filename: str = "poultry_feed_features.csv"
    processed_data_filename: str = "poultry_feed_processed.csv"
    cleaning_summary_filename: str = "g2_2_cleaning_summary.json"
    split_info_filename: str = "data_split_info.json"
    baseline_metrics_filename: str = "g2_3_baseline_metrics.json"
    baseline_comparison_filename: str = "g2_3_baseline_comparison.csv"
    g3_1_comparison_csv_filename: str = "g3_1_model_comparison.csv"
    g3_1_comparison_json_filename: str = "g3_1_model_comparison.json"
    g3_1_best_candidate_filename: str = "g3_1_best_candidate.joblib"
    g3_2_comparison_csv_filename: str = "g3_2_tuning_comparison.csv"
    g3_2_comparison_json_filename: str = "g3_2_tuning_comparison.json"
    g4_1_evaluation_json_filename: str = "g4_1_test_evaluation.json"
    g4_1_comparison_csv_filename: str = "g4_1_test_comparison.csv"
    g4_1_predictions_csv_filename: str = "g4_1_test_predictions.csv"
    g4_2_feature_importance_filename: str = "g4_2_feature_importance.csv"
    g4_2_top_errors_filename: str = "g4_2_top_errors.csv"
    g4_2_summary_json_filename: str = "g4_2_analysis_summary.json"
    g4_2_test_log_filename: str = "g4_2_test_execution_log.txt"
    best_model_filename: str = "best_feed_model.joblib"
    model_metadata_filename: str = "model_metadata.json"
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
    engineered_features: List[str] = field(
        default_factory=lambda: [
            "thi",
            "optimal_temp_c",
            "temp_deviation_c",
            "total_biomass_kg",
            "mortality_rate_pct",
            "month_sin",
            "month_cos",
            "feed_lag_1",
            "feed_rolling_mean_3d",
            "weight_gain_1d",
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

    # Poultry Temperature-Humidity Index (THI) heat-stress alert thresholds
    thi_thresholds: Dict[str, float] = field(
        default_factory=lambda: {
            "normal_max": 72.0,
            "alert_max": 78.0,
            "danger_max": 84.0,
            "emergency_min": 84.0,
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
    def features_data_path(self) -> Path:
        return self.data_processed_dir / self.features_data_filename

    @property
    def processed_data_path(self) -> Path:
        return self.data_processed_dir / self.processed_data_filename

    @property
    def models_dir(self) -> Path:
        return self.root_dir / "models"

    @property
    def candidates_dir(self) -> Path:
        return self.models_dir / "candidates"

    @property
    def g3_1_best_candidate_path(self) -> Path:
        return self.models_dir / self.g3_1_best_candidate_filename

    @property
    def best_model_path(self) -> Path:
        return self.models_dir / self.best_model_filename

    @property
    def model_metadata_path(self) -> Path:
        return self.models_dir / self.model_metadata_filename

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
    def split_info_path(self) -> Path:
        return self.reports_dir / self.split_info_filename

    @property
    def baseline_metrics_path(self) -> Path:
        return self.reports_dir / self.baseline_metrics_filename

    @property
    def baseline_comparison_path(self) -> Path:
        return self.reports_dir / self.baseline_comparison_filename

    @property
    def g3_1_comparison_csv_path(self) -> Path:
        return self.reports_dir / self.g3_1_comparison_csv_filename

    @property
    def g3_1_comparison_json_path(self) -> Path:
        return self.reports_dir / self.g3_1_comparison_json_filename

    @property
    def g3_2_comparison_csv_path(self) -> Path:
        return self.reports_dir / self.g3_2_comparison_csv_filename

    @property
    def g3_2_comparison_json_path(self) -> Path:
        return self.reports_dir / self.g3_2_comparison_json_filename

    @property
    def g4_1_evaluation_json_path(self) -> Path:
        return self.reports_dir / self.g4_1_evaluation_json_filename

    @property
    def g4_1_comparison_csv_path(self) -> Path:
        return self.reports_dir / self.g4_1_comparison_csv_filename

    @property
    def g4_1_predictions_csv_path(self) -> Path:
        return self.reports_dir / self.g4_1_predictions_csv_filename

    @property
    def g4_2_feature_importance_path(self) -> Path:
        return self.reports_dir / self.g4_2_feature_importance_filename

    @property
    def g4_2_top_errors_path(self) -> Path:
        return self.reports_dir / self.g4_2_top_errors_filename

    @property
    def g4_2_summary_json_path(self) -> Path:
        return self.reports_dir / self.g4_2_summary_json_filename

    @property
    def g4_2_test_log_path(self) -> Path:
        return self.reports_dir / self.g4_2_test_log_filename

    @property
    def engineered_numeric_features(self) -> List[str]:
        return [*self.numeric_features, *self.engineered_features]

    @property
    def required_columns(self) -> List[str]:
        return [
            self.date_column,
            *self.id_columns,
            *self.categorical_features,
            *self.numeric_features,
            self.target_column,
        ]
