"""Inference service for chicken feed forecasting with strict train-serving consistency."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.config import ProjectConfig
from src.data_generator import BREED_PROFILES, PoultryDataGenerator
from src.data_processor import FeedDataProcessor
from src.model_trainer import ModelTrainer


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

    def predict_single(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Predict daily feed consumption (kg) and THI diagnostics for a single farm record."""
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

        featured_df = self.processor.engineer_features(df_input, preserve_existing_lags=True)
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
