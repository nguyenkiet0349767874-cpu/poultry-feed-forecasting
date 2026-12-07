"""Unit tests for raw data generation and data processor schema handling."""

from pathlib import Path

from src.config import ProjectConfig
from src.data_generator import PoultryDataGenerator
from src.data_processor import FeedDataProcessor


def test_generated_dataset_structure_and_anomalies(tmp_path: Path) -> None:
    config = ProjectConfig()
    generator = PoultryDataGenerator(config=config)
    out_csv = tmp_path / "test_raw.csv"

    df = generator.generate_dataset(
        num_batches=4,
        days_per_batch=15,
        missing_rate=0.05,
        outlier_rate=0.05,
        output_path=out_csv,
    )

    assert out_csv.exists()
    assert len(df) == 60
    assert list(df.columns) == config.required_columns

    processor = FeedDataProcessor(config=config)
    loaded = processor.load_raw_data(out_csv)
    processor.validate_schema(loaded)
    assert loaded["batch_id"].nunique() == 4
    assert loaded["age_days"].min() == 1
    assert loaded["age_days"].max() == 15
    assert loaded.isna().sum().sum() > 0
