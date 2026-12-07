"""Unit tests for raw data generation, G2.2 cleaning pipeline, and sklearn preprocessing."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import ProjectConfig
from src.data_generator import PoultryDataGenerator
from src.data_processor import FeedDataProcessor
from src.model_trainer import ModelTrainer, NaivePersistenceRegressor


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


def test_cleaning_pipeline_zero_missing_and_valid_bounds(tmp_path: Path) -> None:
    config = ProjectConfig()
    processor = FeedDataProcessor(config=config)
    clean_csv = tmp_path / "poultry_feed_clean.csv"
    summary_json = tmp_path / "cleaning_summary.json"

    clean_df, summary = processor.run_cleaning_pipeline(
        output_path=clean_csv,
        summary_path=summary_json,
    )

    assert clean_csv.exists()
    assert summary_json.exists()
    assert len(clean_df) == summary["rows_before"] == summary["rows_after"]
    assert int(clean_df.isna().sum().sum()) == 0
    assert summary["total_outliers_detected"] > 0

    for col, (low, high) in config.physical_bounds.items():
        assert clean_df[col].min() >= low, f"{col} min below {low}"
        assert clean_df[col].max() <= high, f"{col} max above {high}"

    with open(summary_json, encoding="utf-8") as f:
        loaded_summary = json.load(f)
    assert sum(loaded_summary["missing_after_per_column"].values()) == 0


def test_batch_interpolation_has_no_cross_batch_leakage() -> None:
    processor = FeedDataProcessor()
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="D"),
            "batch_id": ["BATCH_A", "BATCH_A", "BATCH_A", "BATCH_B", "BATCH_B", "BATCH_B"],
            "barn_id": ["BARN_A"] * 3 + ["BARN_B"] * 3,
            "breed": ["Ross 308"] * 3 + ["Cobb 500"] * 3,
            "age_days": [1, 2, 3, 1, 2, 3],
            "flock_size": [10000, 9990, 9980, 10000, 9990, 9980],
            "mortality_count": [5, 5, 5, 5, 5, 5],
            "avg_weight_g": [55.0, 72.0, np.nan, 55.0, 72.0, 95.0],
            "temperature_c": [20.0, 21.0, np.nan, np.nan, 34.0, 35.0],
            "humidity_pct": [60.0, 62.0, 64.0, 70.0, 72.0, 74.0],
            "lighting_hours": [23.0, 23.0, 23.0, 23.0, 23.0, 23.0],
            "feed_consumption_kg": [150.0, 180.0, 210.0, 150.0, 180.0, 210.0],
        }
    )

    cleaned = processor.clean_data(df)
    batch_a = cleaned[cleaned["batch_id"] == "BATCH_A"].sort_values("age_days")
    batch_b = cleaned[cleaned["batch_id"] == "BATCH_B"].sort_values("age_days")

    # BATCH_A day 3 must forward-fill from BATCH_A day 2 (21.0), never leak from BATCH_B (34.0)
    assert batch_a.loc[batch_a["age_days"] == 3, "temperature_c"].iloc[0] == pytest.approx(21.0)
    # BATCH_B day 1 must back-fill from BATCH_B day 2 (34.0), never leak from BATCH_A (21.0)
    assert batch_b.loc[batch_b["age_days"] == 1, "temperature_c"].iloc[0] == pytest.approx(34.0)
    assert cleaned.isna().sum().sum() == 0


def test_column_transformer_fit_transform_and_unseen_categories() -> None:
    config = ProjectConfig()
    processor = FeedDataProcessor(config=config)
    clean_df = processor.clean_data(processor.load_raw_data())
    train_df, test_df = processor.split_chronological(clean_df, date_column=config.date_column, train_ratio=0.8)

    feature_cols = [*config.numeric_features, *config.categorical_features]

    for scaler_type in ("standard", "robust"):
        pipeline = processor.build_preprocessing_pipeline(scaler_type=scaler_type)
        x_train = pipeline.fit_transform(train_df[feature_cols])
        x_test = pipeline.transform(test_df[feature_cols])

        assert x_train.shape[0] == len(train_df)
        assert x_test.shape[0] == len(test_df)
        assert x_train.shape[1] == x_test.shape[1]
        assert not np.isnan(x_train).any()
        assert not np.isnan(x_test).any()

    # Verify unknown categorical values do not fail at transform time
    std_pipeline = processor.build_preprocessing_pipeline(scaler_type="standard")
    std_pipeline.fit(train_df[feature_cols])
    unseen_df = test_df[feature_cols].iloc[:2].copy()
    unseen_df["breed"] = "Hubbard Classic"
    unseen_out = std_pipeline.transform(unseen_df)
    assert unseen_out.shape[0] == 2
    assert not np.isnan(unseen_out).any()


def test_feature_engineering_has_no_future_leakage() -> None:
    processor = FeedDataProcessor()
    df_base = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "batch_id": ["BATCH_X"] * 5,
            "barn_id": ["BARN_A"] * 5,
            "breed": ["Ross 308"] * 5,
            "age_days": [1, 2, 3, 4, 5],
            "flock_size": [10000, 9995, 9990, 9985, 9980],
            "mortality_count": [5, 5, 5, 5, 5],
            "avg_weight_g": [55.0, 72.0, 92.0, 115.0, 140.0],
            "temperature_c": [32.0, 31.5, 31.0, 30.5, 30.0],
            "humidity_pct": [60.0, 62.0, 63.0, 64.0, 65.0],
            "lighting_hours": [23.0, 23.0, 23.0, 23.0, 23.0],
            "feed_consumption_kg": [150.0, 180.0, 210.0, 250.0, 290.0],
        }
    )

    fe_orig = processor.engineer_features(df_base)

    # Day 1 must initialize lags & weight gain to 0.0 (never bfill)
    assert fe_orig.loc[0, "feed_lag_1"] == pytest.approx(0.0)
    assert fe_orig.loc[0, "feed_rolling_mean_3d"] == pytest.approx(0.0)
    assert fe_orig.loc[0, "weight_gain_1d"] == pytest.approx(0.0)
    # Day 4 rolling mean uses days 1, 2, 3 -> mean(150, 180, 210) = 180.0
    assert fe_orig.loc[3, "feed_lag_1"] == pytest.approx(210.0)
    assert fe_orig.loc[3, "feed_rolling_mean_3d"] == pytest.approx(180.0)

    # Mutate current day 4 (idx 3) and future day 5 (idx 4) targets:
    # Day 4's lag & rolling features must remain strictly unchanged!
    df_mutated = df_base.copy()
    df_mutated.loc[3, "feed_consumption_kg"] = 999.0
    df_mutated.loc[4, "feed_consumption_kg"] = 1500.0
    fe_mutated = processor.engineer_features(df_mutated)

    assert fe_mutated.loc[3, "feed_lag_1"] == pytest.approx(fe_orig.loc[3, "feed_lag_1"])
    assert fe_mutated.loc[3, "feed_rolling_mean_3d"] == pytest.approx(
        fe_orig.loc[3, "feed_rolling_mean_3d"]
    )


def test_chronological_batch_split_is_disjoint_and_ordered() -> None:
    config = ProjectConfig()
    processor = FeedDataProcessor(config=config)
    clean_df = processor.load_clean_data()
    featured_df = processor.engineer_features(clean_df)

    train_df, val_df, test_df, split_info = processor.split_batches_chronological(featured_df)

    train_batches = set(train_df["batch_id"].unique())
    val_batches = set(val_df["batch_id"].unique())
    test_batches = set(test_df["batch_id"].unique())

    assert len(train_batches) == 15
    assert len(val_batches) == 5
    assert len(test_batches) == 5
    assert train_batches.isdisjoint(val_batches)
    assert train_batches.isdisjoint(test_batches)
    assert val_batches.isdisjoint(test_batches)

    # Verify chronological ordering of batch start dates across splits
    batch_starts = featured_df.groupby("batch_id")["date"].min()
    max_train_start = batch_starts[list(train_batches)].max()
    min_val_start = batch_starts[list(val_batches)].min()
    max_val_start = batch_starts[list(val_batches)].max()
    min_test_start = batch_starts[list(test_batches)].min()

    assert max_train_start <= min_val_start
    assert max_val_start <= min_test_start
    assert split_info["train"]["num_rows"] == 675
    assert split_info["val"]["num_rows"] == 225
    assert split_info["test"]["num_rows"] == 225


def test_baseline_models_train_and_predict_cleanly(tmp_path: Path) -> None:
    config = ProjectConfig()
    trainer = ModelTrainer(config=config)
    df = trainer.processor.load_features_data()

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    feature_cols = [*config.engineered_numeric_features, *config.categorical_features]

    # Verify NaivePersistenceRegressor directly
    naive = NaivePersistenceRegressor()
    naive.fit(train_df[feature_cols], train_df[config.target_column])
    naive_preds = naive.predict(val_df[feature_cols])
    assert naive_preds.shape == (len(val_df),)
    assert not np.isnan(naive_preds).any()

    # Verify full benchmark writes valid comparison CSV & metrics JSON without NaN
    csv_out = tmp_path / "baseline_comparison.csv"
    json_out = tmp_path / "baseline_metrics.json"
    comp_df, payload, pipelines = trainer.run_baseline_benchmark(
        features_df=df,
        metrics_path=json_out,
        comparison_path=csv_out,
    )

    assert csv_out.exists()
    assert json_out.exists()
    assert len(comp_df) >= 3
    assert not comp_df.isna().any().any()
    assert payload["test_rows_locked"] == 225
    for name, pipe in pipelines.items():
        preds = pipe.predict(val_df[feature_cols]) if "After FE" in name or "Naive" in name else pipe.predict(
            val_df[[*config.numeric_features, *config.categorical_features]]
        )
        assert preds.shape == (len(val_df),)
        assert not np.isnan(preds).any()


def test_g3_1_model_comparison_and_joblib_fidelity(tmp_path: Path) -> None:
    config = ProjectConfig()
    trainer = ModelTrainer(config=config)

    train_df, val_df, split_info = trainer.processor.load_train_val_splits()
    assert len(train_df) == 675
    assert len(val_df) == 225
    assert set(train_df["batch_id"]).isdisjoint(set(split_info["test"]["batches"]))
    assert set(val_df["batch_id"]).isdisjoint(set(split_info["test"]["batches"]))

    csv_out = tmp_path / "g3_1_comparison.csv"
    json_out = tmp_path / "g3_1_comparison.json"
    best_out = tmp_path / "g3_1_best.joblib"
    candidates_dir = tmp_path / "candidates"

    comp_df, payload, trained_pipelines = trainer.run_model_comparison(
        comparison_csv_path=csv_out,
        comparison_json_path=json_out,
        best_model_path=best_out,
        candidates_dir=candidates_dir,
    )

    assert csv_out.exists()
    assert json_out.exists()
    assert best_out.exists()
    assert len(comp_df) == 5
    assert not comp_df.isna().any().any()
    assert (comp_df["train_time_sec"] >= 0).all()
    assert payload["test_rows_locked"] == 225

    feature_cols = [*config.engineered_numeric_features, *config.categorical_features]
    for label, pipe in trained_pipelines.items():
        mem_preds = pipe.predict(val_df[feature_cols])
        assert mem_preds.shape == (len(val_df),)
        assert not np.isnan(mem_preds).any()
        assert (mem_preds > -25.0).all()
        if label != "Ridge Regression":
            assert (mem_preds > 0.0).all()

        reloaded = joblib.load(payload["candidate_paths"][label])
        disk_preds = reloaded.predict(val_df[feature_cols])
        assert np.allclose(mem_preds, disk_preds, atol=1e-12)

    best_reloaded = joblib.load(best_out)
    best_mem = trained_pipelines[payload["best_candidate_by_val_rmse"]].predict(val_df[feature_cols])
    assert np.allclose(best_mem, best_reloaded.predict(val_df[feature_cols]), atol=1e-12)


def test_g3_2_best_model_metadata_and_improvement() -> None:
    config = ProjectConfig()
    trainer = ModelTrainer(config=config)

    assert config.best_model_path.exists()
    assert config.model_metadata_path.exists()
    assert config.g3_2_comparison_csv_path.exists()
    assert config.g3_2_comparison_json_path.exists()

    with open(config.model_metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)
    with open(config.g3_2_comparison_json_path, encoding="utf-8") as f:
        tuning_report = json.load(f)

    for required_key in ("best_model_name", "feature_columns", "best_params", "metrics", "thi_thresholds"):
        assert required_key in metadata

    _, val_df, _ = trainer.processor.load_train_val_splits()
    feature_cols = metadata["feature_columns"]
    best_model = joblib.load(config.best_model_path)
    preds = best_model.predict(val_df[feature_cols])

    assert preds.shape == (len(val_df),)
    assert not np.isnan(preds).any()
    assert (preds > 0.0).all()

    val_metrics = trainer.evaluator.evaluate(val_df[config.target_column], preds, model_name=metadata["best_model_name"])
    assert val_metrics.rmse == pytest.approx(metadata["metrics"]["val_rmse"], abs=1e-3)

    # Every tuned model improved 5-fold GroupKFold CV RMSE vs its G3.1 default
    for rec in tuning_report["tuned_summary"]:
        assert rec["cv_rmse"] < rec["default_cv_rmse"]

    # Selected best model strictly improves Val RMSE, CV RMSE, and reduces Overfit Gap vs G3.1 default
    best_rec = next(
        rec for rec in tuning_report["tuned_summary"] if rec["model_name"] == metadata["best_model_name"]
    )
    assert best_rec["val_rmse"] < best_rec["default_val_rmse"]
    assert best_rec["overfit_gap_rmse"] < best_rec["default_overfit_gap_rmse"]


def test_group_kfold_cv_and_optuna_smoke() -> None:
    config = ProjectConfig()
    trainer = ModelTrainer(config=config)
    train_df, _, _ = trainer.processor.load_train_val_splits()

    cv_rmse = trainer.cross_validate_group_kfold("ridge", {"alpha": 1.0}, train_df, n_splits=5)
    assert np.isfinite(cv_rmse) and cv_rmse > 0.0

    best_params, best_cv, _ = trainer.tune_model("ridge", train_df, n_trials=3, n_splits=5)
    assert "alpha" in best_params
    assert np.isfinite(best_cv) and best_cv > 0.0



