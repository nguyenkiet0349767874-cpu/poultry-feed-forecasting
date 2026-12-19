"""Inference service for chicken feed forecasting with strict train-serving consistency."""

import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from src.config import ProjectConfig
from src.data_generator import BREED_PROFILES, PoultryDataGenerator
from src.data_processor import FeedDataProcessor
from src.evaluator import RegressionEvaluator
from src.model_trainer import ModelTrainer


FEATURE_LABELS_VI: Dict[str, str] = {
    "feed_lag_1": "Lượng cám hôm qua (lag 1 ngày)",
    "feed_rolling_mean_3d": "TB cám 3 ngày gần nhất",
    "total_biomass_kg": "Tổng sinh khối đàn (kg)",
    "weight_gain_1d": "Tăng trọng 1 ngày (g)",
    "avg_weight_g": "Trọng lượng TB (g)",
    "flock_size": "Quy mô đàn (con)",
    "age_days": "Tuổi gà (ngày)",
    "temperature_c": "Nhiệt độ chuồng (°C)",
    "optimal_temp_c": "Nhiệt độ chuẩn theo tuổi (°C)",
    "thi": "Chỉ số stress nhiệt (THI)",
    "temp_deviation_c": "Độ lệch nhiệt độ (°C)",
    "humidity_pct": "Độ ẩm chuồng (%)",
    "lighting_hours": "Giờ chiếu sáng (h)",
    "mortality_count": "Số gà hao hụt (con)",
    "mortality_rate_pct": "Tỷ lệ hao hụt (%)",
    "month_sin": "Mùa vụ (sin tháng)",
    "month_cos": "Mùa vụ (cos tháng)",
    "barn_id": "Mã chuồng nuôi",
    "breed": "Giống gà (Ross/Cobb)",
}


class FeedPredictor:
    """Loads the tuned pipeline + metadata and produces single-day and batch forecasts."""

    BASE_REQUIRED_COLUMNS: tuple[str, ...] = (
        "date",
        "barn_id",
        "breed",
        "age_days",
        "flock_size",
        "mortality_count",
        "avg_weight_g",
        "temperature_c",
        "humidity_pct",
        "lighting_hours",
    )

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        metadata_path: Optional[Union[str, Path]] = None,
        config: Optional[ProjectConfig] = None,
    ) -> None:
        self.config = config or ProjectConfig()
        self.processor = FeedDataProcessor(self.config)

        self.model_path = Path(model_path) if model_path is not None else self.config.best_model_path
        self.metadata_path = (
            Path(metadata_path) if metadata_path is not None else self.config.model_metadata_path
        )

        self.model: Any = ModelTrainer.load_model(self.model_path)
        self.metadata: Dict[str, Any] = self._load_metadata(self.metadata_path)
        self.feature_columns: List[str] = list(
            self.metadata.get(
                "feature_columns",
                [*self.config.engineered_numeric_features, *self.config.categorical_features],
            )
        )
        self._shap_explainer: Any = None

    @staticmethod
    def _load_metadata(path: Path) -> Dict[str, Any]:
        if not path.exists():
            return {}
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def classify_thi(self, thi: float) -> Dict[str, str]:
        """Classify Temperature-Humidity Index (THI) using configured thresholds."""
        thresholds = self.config.thi_thresholds
        normal_max = float(thresholds.get("normal_max", 72.0))
        alert_max = float(thresholds.get("alert_max", 78.0))
        danger_max = float(thresholds.get("danger_max", 84.0))

        if thi < normal_max:
            return {
                "thi_level": "Bình thường",
                "thi_color": "green",
                "thi_hex": "#2a9d8f",
                "thi_recommendation": (
                    "Môi trường chuồng nuôi thuận lợi. Duy trì chế độ cho ăn, nước uống "
                    "và thông gió theo định mức chuẩn."
                ),
            }
        if thi < alert_max:
            return {
                "thi_level": "Stress nhẹ",
                "thi_color": "yellow",
                "thi_hex": "#e9c46a",
                "thi_recommendation": (
                    "Nhiệt độ và độ ẩm bắt đầu tăng. Tăng tốc độ quạt thông gió, kiểm tra "
                    "nguồn nước mát và ưu tiên rải cám vào sáng sớm / chiều mát."
                ),
            }
        if thi < danger_max:
            return {
                "thi_level": "Stress trung bình",
                "thi_color": "orange",
                "thi_hex": "#f4a261",
                "thi_recommendation": (
                    "Đàn gà chịu stress nhiệt rõ rệt, nguy cơ giảm ăn 5–15%. Bật tối đa "
                    "giàn làm mát (cooling pad), bổ sung điện giải & Vitamin C vào nước uống."
                ),
            }
        return {
            "thi_level": "Nguy hiểm",
            "thi_color": "red",
            "thi_hex": "#e63946",
            "thi_recommendation": (
                "CẢNH BÁO KHẨN CẤP: Nguy cơ sốc nhiệt và tăng tỷ lệ hao hụt cao! Kích hoạt "
                "làm mát tối đa, kiểm soát ẩm chuồng, tạm giãn bữa ăn giờ cao điểm nắng nóng "
                "và theo dõi sát đàn gà."
            ),
        }

    @staticmethod
    def get_reference_curve(breed: str, flock_size: int, days: int = 45) -> pd.DataFrame:
        """Compute standard biological growth and feed consumption curve for Ross 308 / Cobb 500."""
        profile = BREED_PROFILES.get(breed, BREED_PROFILES["Ross 308"])
        num_days = max(int(days), 45)
        gompertz_ages = np.arange(0, num_days + 1)
        ref_weights = profile.w_inf_g * np.exp(
            -np.exp(-profile.growth_rate * (gompertz_ages - profile.inflection_day))
        )
        daily_gains = np.diff(ref_weights)
        avg_weight_g = ref_weights[1:]

        metabolic_weight = (avg_weight_g / 1000.0) ** 0.75
        feed_per_bird_g = profile.maintenance_coef * metabolic_weight + profile.gain_coef * daily_gains
        feed_kg = (float(flock_size) * feed_per_bird_g) / 1000.0

        return pd.DataFrame(
            {
                "age_days": np.arange(1, num_days + 1),
                "reference_avg_weight_g": np.round(avg_weight_g, 1),
                "reference_feed_per_bird_g": np.round(feed_per_bird_g, 2),
                "reference_feed_kg": np.round(feed_kg, 2),
            }
        )

    def get_reference_feed(self, breed: str, age_days: int, flock_size: int) -> Dict[str, float]:
        """Lookup reference feed intake and weight for a specific breed, age, and flock size."""
        clamped_age = max(1, int(age_days))
        curve = self.get_reference_curve(breed=breed, flock_size=flock_size, days=max(45, clamped_age))
        row = curve.loc[curve["age_days"] == clamped_age].iloc[0]
        return {
            "reference_avg_weight_g": float(row["reference_avg_weight_g"]),
            "reference_feed_per_bird_g": float(row["reference_feed_per_bird_g"]),
            "reference_feed_kg": float(row["reference_feed_kg"]),
        }

    def validate_batch_input(self, df: pd.DataFrame) -> None:
        """Ensure required base columns and valid structural bounds exist in inference input."""
        if df.empty:
            raise ValueError("Dữ liệu đầu vào rỗng (không có bản ghi nào).")
        missing = [col for col in self.BASE_REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Thiếu các cột bắt buộc trong dữ liệu đầu vào: {missing}")

        age_series = pd.to_numeric(df["age_days"], errors="coerce")
        if (age_series.dropna() <= 0).any() or (age_series.dropna() > 100).any():
            raise ValueError("Tuổi gà (age_days) phải lớn hơn 0 và nằm trong khoảng [1, 100].")

        flock_series = pd.to_numeric(df["flock_size"], errors="coerce")
        if (flock_series.dropna() <= 0).any():
            raise ValueError("Số lượng đàn (flock_size) phải lớn hơn 0.")

        mort_series = pd.to_numeric(df["mortality_count"], errors="coerce")
        if (mort_series.dropna() < 0).any():
            raise ValueError("Số gà hao hụt (mortality_count) không được âm.")

    def _validate_single_record(self, record: Dict[str, Any]) -> None:
        """Strictly validate single-day input values to reject physically impossible inputs."""
        required_single = (
            "barn_id",
            "breed",
            "age_days",
            "flock_size",
            "mortality_count",
            "avg_weight_g",
            "temperature_c",
            "humidity_pct",
            "lighting_hours",
        )
        missing = [k for k in required_single if k not in record or record[k] is None]
        if missing:
            raise ValueError(f"Thiếu trường thông tin bắt buộc khi dự báo đơn lẻ: {missing}")

        numeric_checks = (
            "age_days",
            "flock_size",
            "mortality_count",
            "avg_weight_g",
            "temperature_c",
            "humidity_pct",
            "lighting_hours",
        )
        for key in numeric_checks:
            val = float(record[key])
            if np.isnan(val) or np.isinf(val):
                raise ValueError(f"Giá trị '{key}' không hợp lệ (NaN hoặc vô cực).")

        age = float(record["age_days"])
        if age <= 0 or age > 100:
            raise ValueError("Tuổi gà (age_days) phải lớn hơn 0 và nằm trong khoảng [1, 100].")
        if float(record["flock_size"]) <= 0:
            raise ValueError("Số lượng đàn (flock_size) phải lớn hơn 0.")
        if float(record["mortality_count"]) < 0:
            raise ValueError("Số gà hao hụt (mortality_count) không được âm.")
        if not (0.0 < float(record["avg_weight_g"]) <= 6000.0):
            raise ValueError("Trọng lượng trung bình (avg_weight_g) phải nằm trong khoảng (0, 6000] g.")
        if not (-10.0 <= float(record["temperature_c"]) <= 55.0):
            raise ValueError("Nhiệt độ chuồng (temperature_c) nằm ngoài ngưỡng vật lý hợp lý [-10, 55] °C.")
        if not (0.0 <= float(record["humidity_pct"]) <= 100.0):
            raise ValueError("Độ ẩm chuồng (humidity_pct) phải nằm trong khoảng [0, 100]%.")
        if not (0.0 <= float(record["lighting_hours"]) <= 24.0):
            raise ValueError("Giờ chiếu sáng (lighting_hours) phải nằm trong khoảng [0, 24] giờ.")

        for lag_key in ("feed_lag_1", "feed_rolling_mean_3d"):
            if lag_key in record and record[lag_key] is not None:
                if float(record[lag_key]) < 0.0:
                    raise ValueError(f"Lượng thức ăn quá khứ '{lag_key}' không được âm.")

    def _clean_serving_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply light serving-time cleaning (date parsing, outlier masking, batch imputation)."""
        working = df.copy()
        working[self.config.date_column] = pd.to_datetime(working[self.config.date_column])
        if self.config.batch_column not in working.columns:
            working[self.config.batch_column] = "BATCH_UPLOAD"

        # Clean numeric sensor/weight columns without dropping rows
        numeric_cols = [c for c in self.config.numeric_features if c in working.columns]
        for col in numeric_cols:
            working[col] = pd.to_numeric(working[col], errors="coerce")

        # Mask obvious out-of-range physical anomalies and interpolate per batch when multi-row
        if len(working) > 1:
            masked, _ = self.processor.detect_and_mask_outliers(working)
            cleaned, _ = self.processor.impute_missing_by_batch(masked)
            working = cleaned

        # Safely fill optional lag columns forward within each batch (never bfill)
        batch_col = self.config.batch_column
        for lag_col in ("feed_lag_1", "feed_rolling_mean_3d"):
            if lag_col in working.columns:
                working[lag_col] = pd.to_numeric(working[lag_col], errors="coerce")
                working[lag_col] = (
                    working.groupby(batch_col, group_keys=False)[lag_col]
                    .transform(lambda s: s.ffill().fillna(0.0))
                )

        return working

    def _prepare_single_featured_df(self, record: Dict[str, Any]) -> pd.DataFrame:
        """Validate a single record and engineer the canonical 19 model features."""
        self._validate_single_record(record)
        single_row = dict(record)
        single_row.setdefault(self.config.batch_column, "BATCH_SINGLE")
        single_row.setdefault(self.config.date_column, pd.Timestamp.today().normalize())

        age_days = int(single_row["age_days"])
        if age_days <= 1:
            single_row["feed_lag_1"] = float(single_row.get("feed_lag_1", 0.0) or 0.0)
            single_row["feed_rolling_mean_3d"] = float(single_row.get("feed_rolling_mean_3d", 0.0) or 0.0)
        else:
            lag_1 = float(single_row.get("feed_lag_1", 0.0))
            single_row["feed_lag_1"] = lag_1
            single_row["feed_rolling_mean_3d"] = float(single_row.get("feed_rolling_mean_3d", lag_1))

        df_input = pd.DataFrame([single_row])
        df_input[self.config.date_column] = pd.to_datetime(df_input[self.config.date_column])
        self.validate_batch_input(df_input)
        return self.processor.engineer_features(df_input, preserve_existing_lags=True)

    def predict_single(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Predict daily feed consumption (kg) and THI diagnostics for a single farm record."""
        featured_df = self._prepare_single_featured_df(record)
        age_days = int(featured_df["age_days"].iloc[0])
        model_input = featured_df[self.feature_columns]
        predicted_kg = float(np.maximum(self.model.predict(model_input)[0], 0.0))

        flock_size = max(int(featured_df["flock_size"].iloc[0]), 1)
        feed_per_bird_g = (predicted_kg * 1000.0) / flock_size

        breed = str(featured_df["breed"].iloc[0])
        ref = self.get_reference_feed(breed=breed, age_days=age_days, flock_size=flock_size)
        diff_kg = predicted_kg - ref["reference_feed_kg"]
        diff_pct = (diff_kg / max(ref["reference_feed_kg"], 1e-6)) * 100.0

        thi_val = float(featured_df["thi"].iloc[0])
        thi_info = self.classify_thi(thi_val)

        return {
            "predicted_feed_kg": round(predicted_kg, 2),
            "feed_per_bird_g": round(feed_per_bird_g, 2),
            "reference_feed_kg": round(ref["reference_feed_kg"], 2),
            "reference_feed_per_bird_g": round(ref["reference_feed_per_bird_g"], 2),
            "reference_avg_weight_g": round(ref["reference_avg_weight_g"], 1),
            "diff_vs_reference_kg": round(diff_kg, 2),
            "diff_vs_reference_pct": round(diff_pct, 2),
            "thi": round(thi_val, 2),
            "optimal_temp_c": round(float(featured_df["optimal_temp_c"].iloc[0]), 2),
            "temp_deviation_c": round(float(featured_df["temp_deviation_c"].iloc[0]), 2),
            **thi_info,
            "engineered_features": featured_df[self.feature_columns].iloc[0].to_dict(),
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run batch inference on multi-day/multi-batch data with automatic feature engineering."""
        self.validate_batch_input(df)
        cleaned_df = self._clean_serving_dataframe(df)

        has_explicit_lags = "feed_lag_1" in cleaned_df.columns
        has_history_target = self.config.target_column in cleaned_df.columns

        featured_df = self.processor.engineer_features(cleaned_df, preserve_existing_lags=True)

        if has_explicit_lags or has_history_target:
            preds = np.maximum(
                np.asarray(self.model.predict(featured_df[self.feature_columns]), dtype=float),
                0.0,
            )
            featured_df["predicted_feed_kg"] = np.round(preds, 2)
        else:
            # Recursive day-by-day forecasting per batch when no lag/target history is supplied
            batch_col = self.config.batch_column
            featured_df = featured_df.sort_values(
                by=[batch_col, "age_days", self.config.date_column]
            ).reset_index(drop=True)
            predicted_values = np.zeros(len(featured_df), dtype=float)

            for _, batch_indices in featured_df.groupby(batch_col, sort=False).groups.items():
                history: List[float] = []
                for idx in batch_indices:
                    lag_1 = history[-1] if history else 0.0
                    roll_3 = float(np.mean(history[-3:])) if history else 0.0
                    featured_df.at[idx, "feed_lag_1"] = round(lag_1, 2)
                    featured_df.at[idx, "feed_rolling_mean_3d"] = round(roll_3, 2)

                    row_features = featured_df.loc[[idx], self.feature_columns]
                    pred_val = float(np.maximum(self.model.predict(row_features)[0], 0.0))
                    predicted_values[idx] = round(pred_val, 2)
                    history.append(pred_val)

            featured_df["predicted_feed_kg"] = predicted_values

        featured_df["feed_per_bird_g"] = np.round(
            (featured_df["predicted_feed_kg"] * 1000.0) / np.maximum(featured_df["flock_size"], 1),
            2,
        )

        # Attach biological reference feed & THI classifications
        ref_feeds: List[float] = []
        thi_levels: List[str] = []
        thi_colors: List[str] = []
        thi_recs: List[str] = []

        for row in featured_df.itertuples(index=False):
            ref = self.get_reference_feed(
                breed=str(row.breed),
                age_days=int(row.age_days),
                flock_size=int(row.flock_size),
            )
            ref_feeds.append(round(ref["reference_feed_kg"], 2))
            thi_info = self.classify_thi(float(row.thi))
            thi_levels.append(thi_info["thi_level"])
            thi_colors.append(thi_info["thi_color"])
            thi_recs.append(thi_info["thi_recommendation"])

        featured_df["reference_feed_kg"] = ref_feeds
        featured_df["diff_vs_reference_pct"] = np.round(
            ((featured_df["predicted_feed_kg"] - featured_df["reference_feed_kg"])
             / np.maximum(featured_df["reference_feed_kg"], 1e-6))
            * 100.0,
            2,
        )
        featured_df["thi_level"] = thi_levels
        featured_df["thi_color"] = thi_colors
        featured_df["thi_recommendation"] = thi_recs

        return featured_df

    @staticmethod
    def create_sample_batch_df(
        breed: str = "Ross 308",
        barn_id: str = "BARN_A",
        initial_flock: int = 11200,
        start_date: str = "2025-05-01",
    ) -> pd.DataFrame:
        """Create a realistic 45-day sample batch CSV with a summer heat-wave window for demo uploads."""
        days = 45
        ages = np.arange(1, days + 1)
        dates = pd.date_range(start=start_date, periods=days, freq="D")

        ref_curve = FeedPredictor.get_reference_curve(breed=breed, flock_size=initial_flock, days=days)
        target_temp = PoultryDataGenerator._target_brooding_temp(ages)

        # Inject a realistic 6-day hot weather wave around days 29-34 to showcase THI alerts
        heat_wave = np.where((ages >= 29) & (ages <= 34), 8.5, 1.2)
        temperature_c = np.round(np.clip(target_temp + heat_wave, 19.0, 36.5), 1)
        humidity_pct = np.round(
            np.where((ages >= 29) & (ages <= 34), 78.5, 65.0 + 3.0 * np.sin(ages / 5.0)),
            1,
        )
        lighting_hours = np.where(ages <= 7, 23.0, np.where(ages <= 35, 18.5, 20.5))

        # Smooth realistic daily mortality & surviving flock size
        mortality_count = np.where(ages <= 7, 14, np.where((ages >= 29) & (ages <= 34), 16, 8))
        flock_size = initial_flock - np.cumsum(mortality_count)

        # Approximate prior day intake lags cleanly (Day 1 = 0.0)
        approx_daily_feed = (
            flock_size * ref_curve["reference_feed_per_bird_g"].to_numpy() / 1000.0
        ) * np.where((ages >= 29) & (ages <= 34), 0.90, 1.0)
        feed_series = pd.Series(approx_daily_feed)
        feed_lag_1 = feed_series.shift(1).fillna(0.0).round(2).to_numpy()
        feed_rolling_3d = feed_series.shift(1).rolling(window=3, min_periods=1).mean().fillna(0.0).round(2).to_numpy()

        return pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "batch_id": "DEMO_BATCH_01",
                "barn_id": barn_id,
                "breed": breed,
                "age_days": ages,
                "flock_size": flock_size.astype(int),
                "mortality_count": mortality_count.astype(int),
                "avg_weight_g": ref_curve["reference_avg_weight_g"].to_numpy(),
                "temperature_c": temperature_c,
                "humidity_pct": humidity_pct,
                "lighting_hours": lighting_hours,
                "feed_lag_1": feed_lag_1,
                "feed_rolling_mean_3d": feed_rolling_3d,
            }
        )

    @staticmethod
    def plan_feed_logistics(
        total_feed_kg: float,
        flock_size: int = 11000,
        bag_weight_kg: float = 25.0,
        price_per_kg_vnd: float = 13500.0,
        safety_buffer_pct: float = 5.0,
        batch_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Compute feed bag requirements, safety buffer stock, cost estimate, and weekly plan."""
        if total_feed_kg < 0:
            raise ValueError("Tổng lượng cám dự báo không được âm.")
        if flock_size <= 0:
            raise ValueError("Số lượng đàn (flock_size) phải lớn hơn 0.")
        if bag_weight_kg <= 0:
            raise ValueError("Khối lượng mỗi bao cám (bag_weight_kg) phải lớn hơn 0.")
        if price_per_kg_vnd < 0:
            raise ValueError("Đơn giá cám (price_per_kg_vnd) không được âm.")
        if not (0.0 <= safety_buffer_pct <= 50.0):
            raise ValueError("Tỷ lệ dự trữ an toàn phải nằm trong khoảng [0, 50]%.")

        planned_feed_kg = float(total_feed_kg) * (1.0 + float(safety_buffer_pct) / 100.0)
        buffer_feed_kg = planned_feed_kg - float(total_feed_kg)
        bags_needed = int(math.ceil(planned_feed_kg / float(bag_weight_kg))) if planned_feed_kg > 0 else 0
        estimated_cost_vnd = planned_feed_kg * float(price_per_kg_vnd)
        cost_per_bird_vnd = estimated_cost_vnd / max(int(flock_size), 1)

        weekly_schedule = pd.DataFrame()
        if batch_df is not None and not batch_df.empty and {"age_days", "predicted_feed_kg"}.issubset(batch_df.columns):
            work = batch_df.copy()
            work["week_num"] = ((pd.to_numeric(work["age_days"], errors="coerce") - 1) // 7) + 1
            work["week_label"] = work["week_num"].apply(lambda w: f"Tuần {int(w)}")
            factor = 1.0 + float(safety_buffer_pct) / 100.0

            agg_dict: Dict[str, Any] = {
                "num_days": ("age_days", "count"),
                "forecast_feed_kg": ("predicted_feed_kg", "sum"),
            }
            if "thi" in work.columns:
                agg_dict["avg_thi"] = ("thi", "mean")
                work["is_stress"] = work["thi"] >= 72.0
                agg_dict["stress_days"] = ("is_stress", "sum")

            grouped = work.groupby(["week_num", "week_label"], as_index=False).agg(**agg_dict).sort_values("week_num")
            grouped["planned_feed_kg"] = np.round(grouped["forecast_feed_kg"] * factor, 1)
            grouped["forecast_feed_kg"] = np.round(grouped["forecast_feed_kg"], 1)
            grouped["bags_needed"] = grouped["planned_feed_kg"].apply(
                lambda x: int(math.ceil(x / float(bag_weight_kg))) if x > 0 else 0
            )
            grouped["estimated_cost_million_vnd"] = np.round(
                (grouped["planned_feed_kg"] * float(price_per_kg_vnd)) / 1_000_000.0,
                2,
            )
            if "avg_thi" in grouped.columns:
                grouped["avg_thi"] = np.round(grouped["avg_thi"], 1)
            weekly_schedule = grouped

        return {
            "base_feed_kg": round(float(total_feed_kg), 2),
            "buffer_feed_kg": round(buffer_feed_kg, 2),
            "planned_feed_kg": round(planned_feed_kg, 2),
            "bags_needed": bags_needed,
            "bag_weight_kg": float(bag_weight_kg),
            "estimated_cost_vnd": round(estimated_cost_vnd, 0),
            "estimated_cost_million_vnd": round(estimated_cost_vnd / 1_000_000.0, 2),
            "cost_per_bird_vnd": round(cost_per_bird_vnd, 0),
            "weekly_schedule": weekly_schedule,
        }

    @staticmethod
    def check_intake_anomaly(
        predicted_feed_kg: float,
        actual_feed_kg: float,
        flock_size: int,
        avg_weight_g: float,
        prev_avg_weight_g: float,
        thi: float,
    ) -> Dict[str, Any]:
        """Compare actual daily feed intake against AI forecast to flag health/equipment anomalies & FCR."""
        if predicted_feed_kg <= 0:
            raise ValueError("Lượng thức ăn dự báo AI phải lớn hơn 0.")
        if actual_feed_kg < 0:
            raise ValueError("Lượng thức ăn thực tế đã cho ăn không được âm.")
        if flock_size <= 0:
            raise ValueError("Số lượng đàn (flock_size) phải lớn hơn 0.")

        deviation_kg = float(actual_feed_kg) - float(predicted_feed_kg)
        deviation_pct = (deviation_kg / float(predicted_feed_kg)) * 100.0
        actual_per_bird_g = (float(actual_feed_kg) * 1000.0) / float(flock_size)
        predicted_per_bird_g = (float(predicted_feed_kg) * 1000.0) / float(flock_size)

        daily_gain_g = max(float(avg_weight_g) - float(prev_avg_weight_g), 0.0)
        daily_fcr: Optional[float] = (
            round(actual_per_bird_g / daily_gain_g, 2) if daily_gain_g >= 1.0 else None
        )

        if deviation_pct <= -12.0 and thi >= 78.0:
            status_level = "Giảm ăn mạnh do stress nhiệt"
            status_color = "orange"
            diagnosis = (
                f"Đàn gà ăn giảm {abs(deviation_pct):.1f}% so với dự báo AI trong bối cảnh THI = {thi:.1f} (>= 78). "
                "Kiểm tra ngay giàn làm mát (cooling pad), tốc độ quạt gió, bổ sung nước mát kèm điện giải & Vitamin C."
            )
        elif deviation_pct <= -12.0:
            status_level = "Cảnh báo đỏ: Bỏ ăn bất thường"
            status_color = "red"
            diagnosis = (
                f"Lượng ăn thực tế thấp hơn dự báo AI {abs(deviation_pct):.1f}% dù nhiệt–ẩm không quá nóng (THI = {thi:.1f}). "
                "Cần kiểm tra gấp hệ thống núm uống/đường cám tắc nghẽn, cám bị ẩm mốc hoặc dấu hiệu bệnh hô hấp/tiêu hóa."
            )
        elif deviation_pct <= -5.0:
            status_level = "Giảm ăn nhẹ — Cần theo dõi"
            status_color = "yellow"
            diagnosis = (
                f"Lượng ăn thấp hơn dự báo AI {abs(deviation_pct):.1f}%. Theo dõi phân đàn, mật độ thông gió và lượng nước tiêu thụ."
            )
        elif deviation_pct < 8.0:
            status_level = "Bình thường — Đàn ăn ổn định"
            status_color = "green"
            diagnosis = (
                f"Lượng ăn thực tế bám sát dự báo AI (lệch {deviation_pct:+.1f}%). Sức khỏe đàn và thiết bị cấp cám hoạt động tốt."
            )
        else:
            status_level = "Ăn vượt dự báo (+cao)"
            status_color = "yellow"
            diagnosis = (
                f"Lượng ăn thực tế cao hơn dự báo {deviation_pct:+.1f}%. Kiểm tra thất thoát rơi vãi ở máng ăn, rò rỉ silo "
                "hoặc chuồng đang bị lạnh làm gà tăng tiêu thụ năng lượng sưởi ấm."
            )

        return {
            "predicted_feed_kg": round(float(predicted_feed_kg), 2),
            "actual_feed_kg": round(float(actual_feed_kg), 2),
            "deviation_kg": round(deviation_kg, 2),
            "deviation_pct": round(deviation_pct, 2),
            "actual_per_bird_g": round(actual_per_bird_g, 2),
            "predicted_per_bird_g": round(predicted_per_bird_g, 2),
            "daily_gain_g": round(daily_gain_g, 1),
            "daily_fcr": daily_fcr,
            "status_level": status_level,
            "status_color": status_color,
            "diagnosis": diagnosis,
        }

    def simulate_what_if(
        self,
        base_record: Dict[str, Any],
        vary_param: str,
        values: List[float],
    ) -> pd.DataFrame:
        """Sweep one environmental or flock parameter across scenarios while holding other inputs fixed."""
        supported = {"temperature_c", "humidity_pct", "flock_size"}
        if vary_param not in supported:
            raise ValueError(f"Tham số mô phỏng phải thuộc {sorted(supported)}, nhận được '{vary_param}'.")
        if not values:
            raise ValueError("Danh sách giá trị mô phỏng không được rỗng.")

        base_res = self.predict_single(base_record)
        base_pred = float(base_res["predicted_feed_kg"])

        rows: List[Dict[str, Any]] = []
        for val in values:
            scenario = dict(base_record)
            scenario[vary_param] = int(round(val)) if vary_param == "flock_size" else float(val)
            res = self.predict_single(scenario)
            delta_kg = float(res["predicted_feed_kg"]) - base_pred
            rows.append(
                {
                    "param_value": int(round(val)) if vary_param == "flock_size" else round(float(val), 1),
                    "predicted_feed_kg": res["predicted_feed_kg"],
                    "feed_per_bird_g": res["feed_per_bird_g"],
                    "thi": res["thi"],
                    "thi_level": res["thi_level"],
                    "delta_vs_base_kg": round(delta_kg, 2),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def classify_feed_phase(age_days: int) -> Dict[str, Any]:
        """Map chicken age (days) to commercial broiler feed phase and default unit price."""
        age = int(age_days)
        if age <= 14:
            return {
                "phase_key": "starter",
                "phase_label": "Starter (Khởi động 1–14d)",
                "default_price_vnd": 15000.0,
            }
        if age <= 28:
            return {
                "phase_key": "grower",
                "phase_label": "Grower (Tăng trưởng 15–28d)",
                "default_price_vnd": 13800.0,
            }
        return {
            "phase_key": "finisher",
            "phase_label": "Finisher (Xuất chuồng 29d+)",
            "default_price_vnd": 12800.0,
        }

    @staticmethod
    def create_default_multi_barn_df(target_date: Optional[str] = None) -> pd.DataFrame:
        """Build a realistic active 5-barn farm snapshot across growth stages for multi-barn overview."""
        day_str = target_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        specs = [
            ("BARN_A", "Ross 308", 8, 11850, 14, 29.2, 63.0, 23.0),
            ("BARN_B", "Cobb 500", 19, 11420, 9, 25.8, 67.0, 18.5),
            ("BARN_C", "Ross 308", 28, 11210, 10, 26.5, 72.0, 18.5),
            ("BARN_D", "Cobb 500", 36, 10980, 18, 32.8, 76.0, 20.0),
            ("BARN_E", "Ross 308", 42, 10840, 11, 22.4, 65.0, 21.0),
        ]
        rows: List[Dict[str, Any]] = []
        for barn_id, breed, age, flock, mort, temp_c, hum_pct, light_h in specs:
            curve = FeedPredictor.get_reference_curve(breed=breed, flock_size=flock, days=max(45, age + 1))
            curr_row = curve.loc[curve["age_days"] == age].iloc[0]
            prev_row = curve.loc[curve["age_days"] == max(1, age - 1)].iloc[0]
            lag_window = curve.loc[
                (curve["age_days"] >= max(1, age - 3)) & (curve["age_days"] <= max(1, age - 1)),
                "reference_feed_kg",
            ]
            rows.append(
                {
                    "date": day_str,
                    "barn_id": barn_id,
                    "breed": breed,
                    "age_days": age,
                    "flock_size": flock,
                    "mortality_count": mort,
                    "avg_weight_g": round(float(curr_row["reference_avg_weight_g"]), 1),
                    "prev_avg_weight_g": round(float(prev_row["reference_avg_weight_g"]), 1) if age > 1 else round(float(curr_row["reference_avg_weight_g"]), 1),
                    "temperature_c": temp_c,
                    "humidity_pct": hum_pct,
                    "lighting_hours": light_h,
                    "feed_lag_1": round(float(prev_row["reference_feed_kg"]), 1) if age > 1 else 0.0,
                    "feed_rolling_mean_3d": round(float(lag_window.mean()), 1) if age > 1 else 0.0,
                }
            )
        return pd.DataFrame(rows)

    def predict_multi_barn_today(
        self,
        barns_df: pd.DataFrame,
        bag_weight_kg: float = 25.0,
        price_per_kg_vnd: float = 13500.0,
        safety_buffer_pct: float = 5.0,
    ) -> Dict[str, Any]:
        """Run single-day forecasts, bag logistics, and THI diagnostics across all barns simultaneously."""
        if barns_df.empty:
            raise ValueError("Bảng danh sách chuồng nuôi không được rỗng.")

        records_out: List[Dict[str, Any]] = []
        factor = 1.0 + float(safety_buffer_pct) / 100.0

        for idx, row in barns_df.iterrows():
            rec = row.to_dict()
            res = self.predict_single(rec)
            phase_info = self.classify_feed_phase(int(rec["age_days"]))
            pred_kg = float(res["predicted_feed_kg"])
            planned_kg = round(pred_kg * factor, 2)
            bags = int(math.ceil(planned_kg / float(bag_weight_kg))) if planned_kg > 0 else 0
            cost_vnd = round(planned_kg * float(price_per_kg_vnd), 0)

            records_out.append(
                {
                    "barn_id": str(rec["barn_id"]),
                    "breed": str(rec["breed"]),
                    "age_days": int(rec["age_days"]),
                    "feed_phase": phase_info["phase_label"],
                    "flock_size": int(rec["flock_size"]),
                    "avg_weight_g": float(rec["avg_weight_g"]),
                    "temperature_c": float(rec["temperature_c"]),
                    "humidity_pct": float(rec["humidity_pct"]),
                    "thi": res["thi"],
                    "thi_level": res["thi_level"],
                    "thi_color": res["thi_color"],
                    "predicted_feed_kg": pred_kg,
                    "reference_feed_kg": res["reference_feed_kg"],
                    "diff_vs_reference_pct": res["diff_vs_reference_pct"],
                    "feed_per_bird_g": res["feed_per_bird_g"],
                    "planned_feed_kg": planned_kg,
                    "bags_needed": bags,
                    "estimated_cost_vnd": cost_vnd,
                    "thi_recommendation": res["thi_recommendation"],
                }
            )

        out_df = pd.DataFrame(records_out)
        total_pred_kg = float(out_df["predicted_feed_kg"].sum())
        total_planned_kg = float(out_df["planned_feed_kg"].sum())
        total_bags = int(out_df["bags_needed"].sum())
        total_cost_vnd = float(out_df["estimated_cost_vnd"].sum())
        total_birds = int(out_df["flock_size"].sum())
        alert_barns = int((out_df["thi"] >= float(self.config.thi_thresholds["normal_max"])).sum())
        danger_barns = int((out_df["thi"] >= float(self.config.thi_thresholds["alert_max"])).sum())

        return {
            "barns_df": out_df,
            "summary": {
                "num_barns": len(out_df),
                "total_birds": total_birds,
                "total_predicted_kg": round(total_pred_kg, 2),
                "total_planned_kg": round(total_planned_kg, 2),
                "total_bags": total_bags,
                "total_cost_vnd": round(total_cost_vnd, 0),
                "total_cost_million_vnd": round(total_cost_vnd / 1_000_000.0, 2),
                "alert_barns": alert_barns,
                "danger_barns": danger_barns,
            },
        }

    def forecast_next_days(
        self,
        base_record: Dict[str, Any],
        horizon_days: int = 7,
        temp_delta_c: float = 0.0,
        humidity_delta_pct: float = 0.0,
    ) -> pd.DataFrame:
        """Project next N days forward using Gompertz growth scaling and causal recursive lag updates."""
        self._validate_single_record(base_record)
        horizon = int(horizon_days)
        if not (1 <= horizon <= 21):
            raise ValueError("Số ngày dự báo tới (horizon_days) phải nằm trong khoảng [1, 21].")

        breed = str(base_record["breed"])
        start_age = int(base_record["age_days"])
        start_flock = int(base_record["flock_size"])
        start_date = pd.Timestamp(base_record.get("date", pd.Timestamp.today().normalize()))
        base_weight = float(base_record["avg_weight_g"])

        # Calibrate Gompertz trajectory to the flock's observed starting weight
        curve = self.get_reference_curve(breed=breed, flock_size=start_flock, days=max(60, start_age + horizon + 2))
        ref_start_w = float(curve.loc[curve["age_days"] == start_age, "reference_avg_weight_g"].iloc[0])
        weight_scale = base_weight / max(ref_start_w, 1e-6)

        base_temp = float(base_record["temperature_c"])
        base_hum = float(base_record["humidity_pct"])
        base_mort = max(int(base_record["mortality_count"]), 0)

        # Initialize rolling history buffer with recent prior intake
        lag_1_init = float(base_record.get("feed_lag_1", 0.0) or 0.0)
        roll_3_init = float(base_record.get("feed_rolling_mean_3d", lag_1_init) or lag_1_init)
        history: List[float] = [roll_3_init, roll_3_init, lag_1_init] if lag_1_init > 0 else []

        curr_flock = start_flock
        prev_weight = float(base_record.get("prev_avg_weight_g", base_weight))
        rows: List[Dict[str, Any]] = []

        for step in range(horizon):
            age_t = min(start_age + step, 100)
            date_t = start_date + pd.Timedelta(days=step)
            ref_w_t = float(curve.loc[curve["age_days"] == age_t, "reference_avg_weight_g"].iloc[0])
            weight_t = min(round(ref_w_t * weight_scale, 1), 5500.0)
            if step == 0:
                weight_t = base_weight

            # Smooth weather ramp across forecast horizon
            ramp = 0.0 if horizon == 1 else step / (horizon - 1)
            temp_t = float(np.clip(base_temp + float(temp_delta_c) * ramp, 10.0, 45.0))
            hum_t = float(np.clip(base_hum + float(humidity_delta_pct) * ramp, 20.0, 100.0))

            if step > 0:
                curr_flock = max(curr_flock - base_mort, 1)

            step_lag_1 = history[-1] if history else 0.0
            step_roll_3 = float(np.mean(history[-3:])) if history else 0.0

            rec_t = {
                "date": date_t,
                "batch_id": base_record.get("batch_id", "FORECAST_7D"),
                "barn_id": base_record["barn_id"],
                "breed": breed,
                "age_days": age_t,
                "flock_size": curr_flock,
                "mortality_count": base_mort,
                "avg_weight_g": weight_t,
                "prev_avg_weight_g": prev_weight,
                "temperature_c": round(temp_t, 1),
                "humidity_pct": round(hum_t, 1),
                "lighting_hours": float(base_record["lighting_hours"]),
                "feed_lag_1": round(step_lag_1, 2),
                "feed_rolling_mean_3d": round(step_roll_3, 2),
            }
            res_t = self.predict_single(rec_t)
            pred_kg = float(res_t["predicted_feed_kg"])
            phase = self.classify_feed_phase(age_t)

            rows.append(
                {
                    "day_offset": step + 1,
                    "date": date_t.strftime("%Y-%m-%d"),
                    "age_days": age_t,
                    "feed_phase": phase["phase_label"],
                    "flock_size": curr_flock,
                    "avg_weight_g": weight_t,
                    "temperature_c": round(temp_t, 1),
                    "humidity_pct": round(hum_t, 1),
                    "thi": res_t["thi"],
                    "thi_level": res_t["thi_level"],
                    "predicted_feed_kg": pred_kg,
                    "reference_feed_kg": res_t["reference_feed_kg"],
                    "bags_25kg": int(math.ceil(pred_kg / 25.0)) if pred_kg > 0 else 0,
                }
            )
            history.append(pred_kg)
            prev_weight = weight_t

        return pd.DataFrame(rows)

    @staticmethod
    def evaluate_silo_runway(
        silo_stock_kg: float,
        forecast_df: pd.DataFrame,
        reorder_lead_days: int = 2,
    ) -> Dict[str, Any]:
        """Compute daily silo inventory drawdown, days until depletion, and reorder recommendation."""
        if silo_stock_kg < 0:
            raise ValueError("Tồn kho Silo hiện tại không được âm.")
        if reorder_lead_days < 0:
            raise ValueError("Thời gian giao cám (ngày) không được âm.")
        if forecast_df.empty or "predicted_feed_kg" not in forecast_df.columns:
            raise ValueError("Bảng dự báo chuỗi ngày không hợp lệ.")

        work = forecast_df.copy()
        work["cumulative_feed_kg"] = np.round(work["predicted_feed_kg"].cumsum(), 1)
        work["silo_balance_kg"] = np.round(float(silo_stock_kg) - work["cumulative_feed_kg"], 1)

        depleted_rows = work[work["silo_balance_kg"] <= 0.0]
        if not depleted_rows.empty:
            first_empty = depleted_rows.iloc[0]
            days_remaining = max(int(first_empty["day_offset"]) - 1, 0)
            depletion_date: Optional[str] = str(first_empty["date"])
            deficit_kg = round(abs(float(work["silo_balance_kg"].iloc[-1])), 1) if float(work["silo_balance_kg"].iloc[-1]) < 0 else 0.0
        else:
            avg_daily = max(float(work["predicted_feed_kg"].mean()), 1e-6)
            extra_days = int(float(work["silo_balance_kg"].iloc[-1]) / avg_daily)
            days_remaining = len(work) + extra_days
            depletion_date = None
            deficit_kg = 0.0

        need_reorder_now = (days_remaining <= int(reorder_lead_days) + 1) or (deficit_kg > 0)
        total_horizon_kg = float(work["predicted_feed_kg"].sum())
        shortfall_with_buffer = max((total_horizon_kg * 1.05) - float(silo_stock_kg), 0.0)
        recommended_bags = int(math.ceil(shortfall_with_buffer / 25.0)) if shortfall_with_buffer > 0 else 0

        return {
            "forecast_with_silo_df": work,
            "silo_stock_kg": round(float(silo_stock_kg), 1),
            "total_horizon_feed_kg": round(total_horizon_kg, 1),
            "days_remaining": days_remaining,
            "depletion_date": depletion_date,
            "deficit_kg": deficit_kg,
            "need_reorder_now": need_reorder_now,
            "recommended_order_kg": round(shortfall_with_buffer, 1),
            "recommended_bags_25kg": recommended_bags,
        }

    @staticmethod
    def analyze_batch_economics(
        batch_df: pd.DataFrame,
        starter_price_vnd: float = 15000.0,
        grower_price_vnd: float = 13800.0,
        finisher_price_vnd: float = 12800.0,
        live_chicken_price_vnd: float = 52000.0,
        chick_price_vnd: float = 16000.0,
        overhead_per_bird_vnd: float = 14000.0,
    ) -> Dict[str, Any]:
        """Compute full-cycle FCR, tiered phase feed cost, revenue, and net profit forecast."""
        required_cols = {"age_days", "flock_size", "avg_weight_g", "predicted_feed_kg"}
        missing = [c for c in required_cols if c not in batch_df.columns]
        if missing:
            raise ValueError(f"Thiếu cột bắt buộc để phân tích kinh tế lứa nuôi: {missing}")
        if batch_df.empty:
            raise ValueError("Dữ liệu lứa nuôi rỗng.")

        ordered = batch_df.sort_values("age_days").copy()
        price_map = {
            "starter": float(starter_price_vnd),
            "grower": float(grower_price_vnd),
            "finisher": float(finisher_price_vnd),
        }
        phase_meta = ordered["age_days"].apply(FeedPredictor.classify_feed_phase)
        ordered["phase_key"] = phase_meta.apply(lambda d: d["phase_key"])
        ordered["phase_label"] = phase_meta.apply(lambda d: d["phase_label"])
        ordered["unit_price_vnd"] = ordered["phase_key"].map(price_map)
        ordered["daily_feed_cost_vnd"] = ordered["predicted_feed_kg"] * ordered["unit_price_vnd"]

        phase_breakdown = (
            ordered.groupby(["phase_key", "phase_label"], as_index=False)
            .agg(
                num_days=("age_days", "count"),
                total_feed_kg=("predicted_feed_kg", "sum"),
                total_cost_vnd=("daily_feed_cost_vnd", "sum"),
            )
        )
        order_rank = {"starter": 1, "grower": 2, "finisher": 3}
        phase_breakdown["rank"] = phase_breakdown["phase_key"].map(order_rank)
        phase_breakdown = phase_breakdown.sort_values("rank").drop(columns=["rank"]).reset_index(drop=True)
        phase_breakdown["total_feed_kg"] = np.round(phase_breakdown["total_feed_kg"], 1)
        phase_breakdown["cost_million_vnd"] = np.round(phase_breakdown["total_cost_vnd"] / 1_000_000.0, 2)
        phase_breakdown["bags_25kg"] = phase_breakdown["total_feed_kg"].apply(lambda kg: int(math.ceil(kg / 25.0)))

        initial_birds = int(ordered["flock_size"].iloc[0])
        harvest_birds = int(ordered["flock_size"].iloc[-1])
        final_avg_weight_kg = float(ordered["avg_weight_g"].iloc[-1]) / 1000.0
        total_live_weight_kg = harvest_birds * final_avg_weight_kg

        total_feed_kg = float(ordered["predicted_feed_kg"].sum())
        batch_fcr = total_feed_kg / max(total_live_weight_kg, 1e-6)
        total_feed_cost_vnd = float(ordered["daily_feed_cost_vnd"].sum())
        feed_cost_per_kg_live = total_feed_cost_vnd / max(total_live_weight_kg, 1e-6)

        chick_cost_vnd = float(initial_birds) * float(chick_price_vnd)
        overhead_cost_vnd = float(initial_birds) * float(overhead_per_bird_vnd)
        total_cost_vnd = total_feed_cost_vnd + chick_cost_vnd + overhead_cost_vnd
        total_revenue_vnd = total_live_weight_kg * float(live_chicken_price_vnd)
        net_profit_vnd = total_revenue_vnd - total_cost_vnd
        profit_margin_pct = (net_profit_vnd / max(total_revenue_vnd, 1e-6)) * 100.0

        return {
            "initial_birds": initial_birds,
            "harvest_birds": harvest_birds,
            "survival_rate_pct": round((harvest_birds / max(initial_birds, 1)) * 100.0, 2),
            "final_avg_weight_g": round(final_avg_weight_kg * 1000.0, 1),
            "total_live_weight_kg": round(total_live_weight_kg, 1),
            "total_feed_kg": round(total_feed_kg, 1),
            "batch_fcr": round(batch_fcr, 3),
            "feed_cost_per_kg_live_vnd": round(feed_cost_per_kg_live, 0),
            "total_feed_cost_vnd": round(total_feed_cost_vnd, 0),
            "total_feed_cost_million_vnd": round(total_feed_cost_vnd / 1_000_000.0, 2),
            "chick_cost_million_vnd": round(chick_cost_vnd / 1_000_000.0, 2),
            "overhead_cost_million_vnd": round(overhead_cost_vnd / 1_000_000.0, 2),
            "total_cost_million_vnd": round(total_cost_vnd / 1_000_000.0, 2),
            "total_revenue_million_vnd": round(total_revenue_vnd / 1_000_000.0, 2),
            "net_profit_million_vnd": round(net_profit_vnd / 1_000_000.0, 2),
            "profit_margin_pct": round(profit_margin_pct, 2),
            "phase_breakdown": phase_breakdown,
        }

    def simulate_2d_climate_grid(
        self,
        base_record: Dict[str, Any],
        temperatures: Sequence[float] = (18.0, 22.0, 26.0, 30.0, 34.0, 38.0),
        humidities: Sequence[float] = (45.0, 55.0, 65.0, 75.0, 85.0, 95.0),
    ) -> pd.DataFrame:
        """Evaluate 2D grid of (temperature_c, humidity_pct) combinations for THI & feed heatmap."""
        base_res = self.predict_single(base_record)
        base_feed = max(float(base_res["predicted_feed_kg"]), 1e-6)

        rows: List[Dict[str, Any]] = []
        for temp in temperatures:
            for hum in humidities:
                scen = dict(base_record)
                scen["temperature_c"] = float(temp)
                scen["humidity_pct"] = float(hum)
                res = self.predict_single(scen)
                delta_pct = ((float(res["predicted_feed_kg"]) - base_feed) / base_feed) * 100.0
                rows.append(
                    {
                        "temperature_c": round(float(temp), 1),
                        "humidity_pct": round(float(hum), 1),
                        "thi": res["thi"],
                        "thi_level": res["thi_level"],
                        "predicted_feed_kg": res["predicted_feed_kg"],
                        "delta_vs_base_pct": round(delta_pct, 2),
                    }
                )
        return pd.DataFrame(rows)

    @staticmethod
    def build_daily_feeding_order_markdown(
        record: Dict[str, Any],
        result: Dict[str, Any],
        logistics: Dict[str, Any],
    ) -> str:
        """Generate a clean printable Vietnamese daily farm feeding order & THI checklist."""
        phase = FeedPredictor.classify_feed_phase(int(record["age_days"]))
        return (
            f"# PHIẾU LỆNH CẤP CÁM & KIỂM SOÁT VI KHÍ HẬU HẰNG NGÀY\n\n"
            f"- **Ngày áp dụng:** {str(record['date'])[:10]}\n"
            f"- **Chuồng nuôi:** {record['barn_id']} | **Giống gà:** {record['breed']} | "
            f"**Tuổi gà:** {record['age_days']} ngày ({phase['phase_label']})\n"
            f"- **Quy mô đàn hiện tại:** {int(record['flock_size']):,} con "
            f"(Trọng lượng TB: {float(record['avg_weight_g']):,.1f} g/con)\n\n"
            f"## 1. ĐỊNH MỨC CẤP CÁM ĐỀ XUẤT\n"
            f"- **Dự báo AI tiêu chuẩn:** `{result['predicted_feed_kg']:,.2f} kg/ngày` "
            f"({result['feed_per_bird_g']:.1f} g/con/ngày)\n"
            f"- **So với định mức chuẩn giống:** `{result['diff_vs_reference_pct']:+.1f}%` "
            f"(Chuẩn: {result['reference_feed_kg']:,.2f} kg)\n"
            f"- **Tổng lượng xuất kho (kèm dự phòng):** **`{logistics['planned_feed_kg']:,.1f} kg`** "
            f"→ **`{logistics['bags_needed']} bao`** ({int(logistics['bag_weight_kg'])} kg/bao)\n"
            f"- **Chi phí ước tính trong ngày:** `{logistics['estimated_cost_vnd']:,.0f} VNĐ`\n\n"
            f"## 2. CHỈ SỐ VI KHÍ HẬU & CẢNH BÁO STRESS NHIỆT (THI)\n"
            f"- **Nhiệt độ / Độ ẩm:** `{record['temperature_c']}°C` / `{record['humidity_pct']}%` "
            f"(Độ lệch nhiệt chuẩn tuổi: `{result['temp_deviation_c']:+.1f}°C`)\n"
            f"- **Chỉ số THI:** `{result['thi']:.2f}` — **Mức độ:** `{result['thi_level']}`\n"
            f"- **Khuyến nghị kỹ thuật bắt buộc:** {result['thi_recommendation']}\n"
        )

    def _get_shap_explainer(self) -> Any:
        """Lazily initialize and cache shap.TreeExplainer for the Random Forest regressor."""
        if self._shap_explainer is None:
            import shap

            regressor = self.model.named_steps["regressor"]
            self._shap_explainer = shap.TreeExplainer(regressor)
        return self._shap_explainer

    def explain_single_prediction(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Compute local TreeSHAP waterfall attributions & 156-tree 80% prediction interval."""
        featured_df = self._prepare_single_featured_df(record)
        model_input = featured_df[self.feature_columns]

        preprocessor = self.model.named_steps["preprocessor"]
        regressor = self.model.named_steps["regressor"]
        X_trans = preprocessor.transform(model_input)
        if hasattr(X_trans, "toarray"):
            X_trans = X_trans.toarray()

        explainer = self._get_shap_explainer()
        raw_shap = np.asarray(explainer.shap_values(X_trans)[0], dtype=float)
        base_val = float(np.atleast_1d(explainer.expected_value)[0])
        trans_names = list(preprocessor.get_feature_names_out())

        # Aggregate one-hot columns back to the 19 source features
        grouped_shap: Dict[str, float] = {f: 0.0 for f in self.feature_columns}
        for fname, sval in zip(trans_names, raw_shap):
            clean = fname.split("__", 1)[-1]
            if clean.startswith("barn_id_"):
                grouped_shap["barn_id"] += float(sval)
            elif clean.startswith("breed_"):
                grouped_shap["breed"] += float(sval)
            elif clean in grouped_shap:
                grouped_shap[clean] += float(sval)

        rows: List[Dict[str, Any]] = []
        raw_row = model_input.iloc[0].to_dict()
        for feat, sval in grouped_shap.items():
            val = raw_row[feat]
            val_str = str(val) if isinstance(val, str) else f"{float(val):.2f}"
            rows.append(
                {
                    "feature": feat,
                    "label_vi": FEATURE_LABELS_VI.get(feat, feat),
                    "feature_value": val_str,
                    "shap_kg": round(sval, 2),
                    "abs_shap_kg": round(abs(sval), 2),
                    "direction": "Tăng (+)" if sval >= 0 else "Giảm (−)",
                }
            )
        contrib_df = pd.DataFrame(rows).sort_values("abs_shap_kg", ascending=False).reset_index(drop=True)

        # Tree-ensemble prediction interval across all estimators (e.g. 156 trees)
        if hasattr(regressor, "estimators_"):
            tree_preds = np.array([float(est.predict(X_trans)[0]) for est in regressor.estimators_], dtype=float)
            p10 = float(np.maximum(np.percentile(tree_preds, 10), 0.0))
            p50 = float(np.maximum(np.percentile(tree_preds, 50), 0.0))
            p90 = float(np.maximum(np.percentile(tree_preds, 90), 0.0))
            std_kg = float(tree_preds.std())
        else:
            pred = float(np.maximum(regressor.predict(X_trans)[0], 0.0))
            p10 = p50 = p90 = pred
            std_kg = 0.0

        final_pred = float(np.maximum(base_val + raw_shap.sum(), 0.0))
        return {
            "base_value_kg": round(base_val, 2),
            "predicted_feed_kg": round(final_pred, 2),
            "p10_kg": round(p10, 2),
            "p50_kg": round(p50, 2),
            "p90_kg": round(p90, 2),
            "std_kg": round(std_kg, 2),
            "contributions": contrib_df,
        }

    @staticmethod
    def compute_feeding_and_water_schedule(
        predicted_feed_kg: float,
        flock_size: int,
        temperature_c: float,
        thi: float,
    ) -> Dict[str, Any]:
        """Compute THI-adaptive 4-shift daily feeding schedule & biological water demand."""
        if predicted_feed_kg < 0:
            raise ValueError("Lượng thức ăn dự báo không được âm.")
        if flock_size <= 0:
            raise ValueError("Số lượng đàn (flock_size) phải lớn hơn 0.")

        if thi >= 78.0:
            mode_label = "Chế độ chống nóng (Dồn cữ sáng sớm & chiều tối)"
            splits = [
                ("Cữ 1 — Sáng sớm (05:30 – 07:30)", 0.35, "Cho ăn mạnh khi chuồng mát nhất"),
                ("Cữ 2 — Trưa nắng (11:30 – 13:30)", 0.10, "Cắt giảm tối đa để tránh sốc nhiệt tiêu hóa"),
                ("Cữ 3 — Chiều mát (16:00 – 18:00)", 0.30, "Cho ăn bù sau khi hạ nhiệt giàn cooling pad"),
                ("Cữ 4 — Tối / Đêm (20:30 – 22:30)", 0.25, "Bù năng lượng ban đêm khi nhiệt độ giảm"),
            ]
        elif thi >= 72.0:
            mode_label = "Chế độ điều chỉnh nhẹ (Giảm nhẹ cữ trưa)"
            splits = [
                ("Cữ 1 — Sáng (06:00 – 08:00)", 0.30, "Ưu tiên khẩu phần buổi sáng mát"),
                ("Cữ 2 — Trưa (11:30 – 13:30)", 0.15, "Giảm lượng cám giờ cao điểm nắng"),
                ("Cữ 3 — Chiều (15:30 – 17:30)", 0.30, "Tăng tốc độ rải cám chiều"),
                ("Cữ 4 — Tối (20:00 – 22:00)", 0.25, "Ổn định lượng ăn cuối ngày"),
            ]
        else:
            mode_label = "Chế độ chuẩn (Phân bổ đều 4 cữ)"
            splits = [
                ("Cữ 1 — Sáng (06:00 – 08:00)", 0.25, "Rải cám đồng đều theo máng"),
                ("Cữ 2 — Trưa (11:30 – 13:30)", 0.25, "Duy trì nhịp ăn ổn định"),
                ("Cữ 3 — Chiều (16:00 – 18:00)", 0.25, "Kiểm tra mực nước và máng ăn"),
                ("Cữ 4 — Tối (20:00 – 22:00)", 0.25, "Bổ sung đủ định mức cuối ngày"),
            ]

        rows = [
            {
                "Khung giờ cho ăn": slot,
                "Tỷ lệ (%)": round(pct * 100.0, 0),
                "Lượng cám (kg)": round(float(predicted_feed_kg) * pct, 1),
                "Số bao 25kg": round((float(predicted_feed_kg) * pct) / 25.0, 1),
                "Lưu ý vận hành": note,
            }
            for slot, pct, note in splits
        ]

        # Biological water-to-feed ratio scales upward above 24°C due to evaporative cooling
        temp_excess = max(float(temperature_c) - 24.0, 0.0)
        water_feed_ratio = round(min(1.85 + 0.08 * temp_excess, 3.10), 2)
        water_liters_day = round(float(predicted_feed_kg) * water_feed_ratio, 1)
        water_per_bird_ml = round((water_liters_day * 1000.0) / float(flock_size), 1)

        return {
            "feeding_mode": mode_label,
            "schedule_df": pd.DataFrame(rows),
            "water_feed_ratio": water_feed_ratio,
            "water_liters_day": water_liters_day,
            "water_m3_day": round(water_liters_day / 1000.0, 2),
            "water_per_bird_ml": water_per_bird_ml,
        }

    def compare_models_on_record(self, record: Dict[str, Any]) -> pd.DataFrame:
        """Run inference across all saved frozen models on the same farm record for live comparison."""
        featured_df = self._prepare_single_featured_df(record)
        model_input = featured_df[self.feature_columns]

        candidate_specs: List[Tuple[str, Path, bool]] = [
            ("Random Forest (Optuna Tuned ★ Chính)", self.model_path, True),
            ("XGBoost (Optuna Tuned)", self.config.candidates_dir / "xgboost_tuned.joblib", False),
            ("LightGBM (Optuna Tuned)", self.config.candidates_dir / "lightgbm_tuned.joblib", False),
            ("Ridge Regression (Tuned G3.2)", self.config.candidates_dir / "ridge_tuned.joblib", False),
            ("Ridge Regression (Baseline G2.3)", self.config.models_dir / "baseline_best.joblib", False),
        ]

        rows: List[Dict[str, Any]] = []
        primary_pred: Optional[float] = None
        for label, path, is_primary in candidate_specs:
            if not path.exists():
                continue
            mdl = self.model if is_primary else ModelTrainer.load_model(path)
            raw_val = float(mdl.predict(model_input)[0])
            if is_primary:
                primary_pred = max(raw_val, 0.0)
            note = "An toàn sinh học (>0)" if raw_val > 0 else "Cảnh báo: Dự báo ÂM phi vật lý!"
            rows.append(
                {
                    "Mô hình": label,
                    "Dự báo thô (kg)": round(raw_val, 2),
                    "Dự báo chuẩn hóa (kg)": round(max(raw_val, 0.0), 2),
                    "Hợp lệ sinh học": "✅ Hợp lệ" if raw_val > 0 else "❌ Âm (< 0 kg)",
                    "Ghi chú": note,
                }
            )

        out_df = pd.DataFrame(rows)
        if not out_df.empty and primary_pred is not None:
            out_df["Chênh vs mô hình chính (kg)"] = np.round(out_df["Dự báo thô (kg)"] - primary_pred, 2)
        return out_df

    @staticmethod
    def evaluate_uploaded_batch_actuals(result_df: pd.DataFrame) -> Optional[Dict[str, Any]]:
        """Auto-evaluate forecast accuracy if uploaded CSV includes ground-truth feed_consumption_kg."""
        if "feed_consumption_kg" not in result_df.columns or "predicted_feed_kg" not in result_df.columns:
            return None

        eval_df = result_df.copy()
        eval_df["feed_consumption_kg"] = pd.to_numeric(eval_df["feed_consumption_kg"], errors="coerce")
        eval_df = eval_df.dropna(subset=["feed_consumption_kg", "predicted_feed_kg"]).copy()
        if eval_df.empty:
            return None

        y_true = eval_df["feed_consumption_kg"].to_numpy(dtype=float)
        y_pred = eval_df["predicted_feed_kg"].to_numpy(dtype=float)
        metrics = RegressionEvaluator().evaluate(y_true, y_pred, model_name="Uploaded Batch")

        eval_df["residual_kg"] = np.round(y_true - y_pred, 2)
        eval_df["abs_error_kg"] = np.round(np.abs(y_true - y_pred), 2)
        eval_df["pct_error"] = np.round((eval_df["abs_error_kg"] / np.maximum(np.abs(y_true), 1e-6)) * 100.0, 2)

        worst_cols = [
            c
            for c in ("date", "batch_id", "age_days", "flock_size", "temperature_c", "thi", "feed_consumption_kg", "predicted_feed_kg", "abs_error_kg", "pct_error")
            if c in eval_df.columns
        ]
        top5_errors = eval_df.sort_values("abs_error_kg", ascending=False).head(5)[worst_cols].reset_index(drop=True)

        return {
            "num_rows": len(eval_df),
            "metrics": metrics.to_dict(),
            "mean_bias_kg": round(float(np.mean(y_pred - y_true)), 2),
            "max_error_kg": round(float(eval_df["abs_error_kg"].max()), 2),
            "evaluated_df": eval_df,
            "top5_errors": top5_errors,
        }


class FarmHistoryStore:
    """Lightweight SQLite persistence store for saved farm forecasts in logs/farm_history.db."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None, config: Optional[ProjectConfig] = None) -> None:
        cfg = config or ProjectConfig()
        self.db_path = Path(db_path) if db_path is not None else (cfg.root_dir / "logs" / "farm_history.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS forecast_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    forecast_date TEXT NOT NULL,
                    barn_id TEXT NOT NULL,
                    breed TEXT NOT NULL,
                    age_days INTEGER NOT NULL,
                    flock_size INTEGER NOT NULL,
                    temperature_c REAL NOT NULL,
                    humidity_pct REAL NOT NULL,
                    thi REAL NOT NULL,
                    thi_level TEXT NOT NULL,
                    predicted_feed_kg REAL NOT NULL,
                    bags_25kg INTEGER NOT NULL,
                    feed_per_bird_g REAL NOT NULL
                )
                """
            )
            conn.commit()

    def add_entry(self, entry: Dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO forecast_history (
                    created_at, forecast_date, barn_id, breed, age_days, flock_size,
                    temperature_c, humidity_pct, thi, thi_level, predicted_feed_kg,
                    bags_25kg, feed_per_bird_g
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    str(entry["Ngày"]),
                    str(entry["Chuồng"]),
                    str(entry["Giống"]),
                    int(entry["Tuổi (ngày)"]),
                    int(entry["Đàn (con)"]),
                    float(entry["Nhiệt độ (°C)"]),
                    float(entry["Độ ẩm (%)"]),
                    float(entry["THI"]),
                    str(entry["Cảnh báo THI"]),
                    float(entry["Dự báo (kg)"]),
                    int(entry["Bao 25kg (+5%)"]),
                    float(entry["Định mức (g/con)"]),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_entries(self, limit: int = 100) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT
                    id AS "ID",
                    created_at AS "Thời điểm lưu",
                    forecast_date AS "Ngày dự báo",
                    barn_id AS "Chuồng",
                    breed AS "Giống",
                    age_days AS "Tuổi (ngày)",
                    flock_size AS "Đàn (con)",
                    temperature_c AS "Nhiệt độ (°C)",
                    humidity_pct AS "Độ ẩm (%)",
                    thi AS "THI",
                    thi_level AS "Cảnh báo THI",
                    predicted_feed_kg AS "Dự báo (kg)",
                    bags_25kg AS "Bao 25kg (+5%)",
                    feed_per_bird_g AS "Định mức (g/con)"
                FROM forecast_history
                ORDER BY id DESC
                LIMIT ?
                """,
                conn,
                params=(int(limit),),
            )
        return df

    def delete_entry(self, row_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM forecast_history WHERE id = ?", (int(row_id),))
            conn.commit()

    def clear_all(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM forecast_history")
            conn.commit()
