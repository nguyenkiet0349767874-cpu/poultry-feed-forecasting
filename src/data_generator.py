"""Realistic broiler farm dataset generator calibrated to Ross 308 and Cobb 500 standards."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.config import ProjectConfig


@dataclass(frozen=True)
class BreedProfile:
    """Biological Gompertz growth and feed efficiency parameters per broiler breed."""

    w_inf_g: float
    growth_rate: float
    inflection_day: float
    maintenance_coef: float
    gain_coef: float
    heat_tolerance_offset_c: float
    base_mortality_rate: float


BREED_PROFILES: Dict[str, BreedProfile] = {
    "Ross 308": BreedProfile(
        w_inf_g=5500.0,
        growth_rate=0.049,
        inflection_day=32.3,
        maintenance_coef=56.0,
        gain_coef=0.72,
        heat_tolerance_offset_c=0.0,
        base_mortality_rate=0.034,
    ),
    "Cobb 500": BreedProfile(
        w_inf_g=5720.0,
        growth_rate=0.0505,
        inflection_day=31.7,
        maintenance_coef=54.5,
        gain_coef=0.70,
        heat_tolerance_offset_c=-0.5,
        base_mortality_rate=0.036,
    ),
}


class PoultryDataGenerator:
    """Simulates multi-batch industrial broiler production records with realistic anomalies."""

    BARNS = ("BARN_A", "BARN_B", "BARN_C", "BARN_D", "BARN_E")

    def __init__(self, config: Optional[ProjectConfig] = None) -> None:
        self.config = config or ProjectConfig()

    @staticmethod
    def _target_brooding_temp(age_days: np.ndarray) -> np.ndarray:
        """Compute recommended house temperature schedule from brooding to finisher."""
        return np.where(
            age_days <= 21,
            32.5 - 0.5 * (age_days - 1),
            np.maximum(21.0, 22.5 - 0.06 * (age_days - 21)),
        )

    @staticmethod
    def _lighting_schedule(age_days: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Generate realistic daily lighting duration (hours/day)."""
        base_hours = np.where(
            age_days <= 7,
            23.0,
            np.where(age_days <= 35, 18.5, 20.5),
        )
        jitter = rng.normal(0.0, 0.35, size=age_days.shape)
        return np.clip(np.round(base_hours + jitter, 1), 16.0, 24.0)

    def _simulate_batch(
        self,
        batch_idx: int,
        num_days: int,
        start_date: pd.Timestamp,
        barn_id: str,
        breed: str,
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        profile = BREED_PROFILES[breed]
        ages = np.arange(1, num_days + 1)
        dates = pd.date_range(start=start_date, periods=num_days, freq="D")

        # Seasonal climate curve (tropical/subtropical farm seasonality: warmer May-Sep)
        day_of_year = dates.day_of_year.to_numpy()
        seasonal_temp_wave = 4.2 * np.sin(2.0 * np.pi * (day_of_year - 105) / 365.0)
        seasonal_rh_wave = 9.0 * np.sin(2.0 * np.pi * (day_of_year - 140) / 365.0)

        barn_temp_bias = rng.normal(0.0, 0.7)
        target_temp = self._target_brooding_temp(ages)
        outdoor_influence = np.clip((ages - 7) / 25.0, 0.0, 1.0)
        ambient_temp = (
            target_temp
            + outdoor_influence * (seasonal_temp_wave + 1.8)
            + barn_temp_bias
            + rng.normal(0.0, 1.35, size=num_days)
        )
        temperature_c = np.round(np.clip(ambient_temp, 15.0, 38.5), 1)

        base_rh = 67.0 + seasonal_rh_wave - 0.55 * (temperature_c - 26.0)
        humidity_pct = np.round(
            np.clip(base_rh + rng.normal(0.0, 4.5, size=num_days), 42.0, 92.0), 1
        )
        lighting_hours = self._lighting_schedule(ages, rng)

        # Biological growth curve with batch-level vigor and heat-stress suppression
        batch_vigor = rng.normal(1.0, 0.03)
        excess_heat = np.maximum(
            0.0, temperature_c - (target_temp + 2.5 + profile.heat_tolerance_offset_c)
        )
        humidity_amp = 1.0 + np.maximum(0.0, humidity_pct - 70.0) / 40.0
        heat_stress_factor = np.clip(1.0 - 0.022 * excess_heat * humidity_amp, 0.70, 1.0)
        cold_boost_factor = 1.0 + 0.008 * np.maximum(0.0, target_temp - 2.5 - temperature_c)

        # Gompertz reference weights and daily weight increments
        gompertz_ages = np.arange(0, num_days + 1)
        ref_weights = (
            profile.w_inf_g
            * batch_vigor
            * np.exp(-np.exp(-profile.growth_rate * (gompertz_ages - profile.inflection_day)))
        )

        # Apply slight cumulative slowdown from heat stress on actual bird weights
        daily_gains = np.diff(ref_weights) * np.clip(0.3 + 0.7 * heat_stress_factor, 0.72, 1.02)
        daily_gains = daily_gains * rng.normal(1.0, 0.025, size=num_days)
        avg_weight_g = np.round(ref_weights[0] + np.cumsum(daily_gains), 1)

        # Initial flock size and cumulative daily mortality
        initial_flock = int(rng.integers(8000, 15001))
        age_risk = np.where(ages <= 7, 1.5, np.where(ages >= 33, 1.35, 0.75))
        stress_risk = 1.0 + 0.09 * excess_heat
        daily_mort_prob = (
            (profile.base_mortality_rate / num_days) * age_risk * stress_risk
        )

        flock_size = np.empty(num_days, dtype=int)
        mortality_count = np.empty(num_days, dtype=int)
        alive = initial_flock
        for idx in range(num_days):
            deaths = int(rng.binomial(alive, np.clip(daily_mort_prob[idx], 0.0, 0.05)))
            mortality_count[idx] = deaths
            alive = max(0, alive - deaths)
            flock_size[idx] = alive

        # Daily feed per bird (g): maintenance metabolic weight + growth + env/lighting/mortality
        metabolic_weight = (avg_weight_g / 1000.0) ** 0.75
        base_feed_g = (
            profile.maintenance_coef * metabolic_weight + profile.gain_coef * daily_gains
        )
        lighting_factor = 1.0 + 0.004 * (lighting_hours - 19.0)
        mortality_pct_day = mortality_count / np.maximum(flock_size, 1)
        health_factor = np.clip(1.0 - 6.0 * mortality_pct_day, 0.85, 1.0)

        # Mild AR(1) autocorrelated daily appetite noise
        ar_noise = np.zeros(num_days)
        for idx in range(num_days):
            prev = ar_noise[idx - 1] if idx > 0 else 0.0
            ar_noise[idx] = 0.35 * prev + rng.normal(0.0, 0.022)

        feed_per_bird_g = (
            base_feed_g
            * heat_stress_factor
            * cold_boost_factor
            * lighting_factor
            * health_factor
            * np.clip(1.0 + ar_noise, 0.88, 1.12)
        )
        feed_consumption_kg = np.round((flock_size * feed_per_bird_g) / 1000.0, 2)

        return pd.DataFrame(
            {
                "date": dates,
                "batch_id": f"BATCH_{batch_idx:03d}",
                "barn_id": barn_id,
                "breed": breed,
                "age_days": ages,
                "flock_size": flock_size,
                "mortality_count": mortality_count,
                "avg_weight_g": avg_weight_g,
                "temperature_c": temperature_c,
                "humidity_pct": humidity_pct,
                "lighting_hours": lighting_hours,
                "feed_consumption_kg": feed_consumption_kg,
            }
        )

    def _inject_missing_and_outliers(
        self,
        df: pd.DataFrame,
        rng: np.random.Generator,
        missing_rate: float = 0.025,
        outlier_rate: float = 0.01,
    ) -> pd.DataFrame:
        """Inject controlled sensor NaNs (~2-3%) and measurement/entry outliers (~1%)."""
        corrupted = df.copy()
        n_rows = len(corrupted)

        # 1. Inject ~1% outliers across distinct rows before NaN masking
        n_outliers = max(1, int(round(n_rows * outlier_rate)))
        outlier_indices = rng.choice(n_rows, size=n_outliers, replace=False)

        for k, idx in enumerate(outlier_indices):
            mode = k % 4
            if mode == 0:
                # Temperature sensor spike (e.g., 58-65 C)
                corrupted.loc[idx, "temperature_c"] = round(float(rng.uniform(58.0, 65.0)), 1)
            elif mode == 1:
                # Feed entry error: half negative value, half extreme 5x spike
                if (k // 4) % 2 == 0:
                    corrupted.loc[idx, "feed_consumption_kg"] = round(
                        -float(rng.uniform(25.0, 180.0)), 2
                    )
                else:
                    corrupted.loc[idx, "feed_consumption_kg"] = round(
                        float(corrupted.loc[idx, "feed_consumption_kg"]) * float(rng.uniform(4.5, 6.0)),
                        2,
                    )
            elif mode == 2:
                # Humidity sensor error (>100% or implausibly low)
                corrupted.loc[idx, "humidity_pct"] = round(float(rng.uniform(112.0, 128.0)), 1)
            else:
                # Scale weight glitch (extreme high reading)
                corrupted.loc[idx, "avg_weight_g"] = round(float(rng.uniform(8500.0, 11000.0)), 1)

        # 2. Inject ~2.5% missing values on sensor & weight columns (avoid overwriting outliers)
        available_mask = np.ones(n_rows, dtype=bool)
        available_mask[outlier_indices] = False
        available_indices = np.where(available_mask)[0]

        missing_cols = ("avg_weight_g", "temperature_c", "humidity_pct", "lighting_hours")
        n_missing_per_col = max(1, int(round(n_rows * missing_rate)))
        for col in missing_cols:
            chosen = rng.choice(available_indices, size=n_missing_per_col, replace=False)
            corrupted.loc[chosen, col] = np.nan

        return corrupted

    def generate_dataset(
        self,
        num_batches: int = 25,
        days_per_batch: int = 45,
        missing_rate: float = 0.025,
        outlier_rate: float = 0.01,
        output_path: Optional[Path] = None,
    ) -> pd.DataFrame:
        """Generate the full multi-batch dataset and optionally persist it to CSV."""
        rng = np.random.default_rng(self.config.random_state)
        breeds = list(BREED_PROFILES.keys())
        base_start = pd.Timestamp("2024-01-05")

        frames = []
        for batch_num in range(1, num_batches + 1):
            barn_id = self.BARNS[(batch_num - 1) % len(self.BARNS)]
            breed = breeds[(batch_num - 1) % len(breeds)]
            # Stagger batches across ~13 months so all seasons & overlapping barns appear
            start_offset_days = ((batch_num - 1) // len(self.BARNS)) * 75 + (
                (batch_num - 1) % len(self.BARNS)
            ) * 14
            start_date = base_start + pd.Timedelta(days=int(start_offset_days))

            batch_df = self._simulate_batch(
                batch_idx=batch_num,
                num_days=days_per_batch,
                start_date=start_date,
                barn_id=barn_id,
                breed=breed,
                rng=rng,
            )
            frames.append(batch_df)

        full_df = pd.concat(frames, ignore_index=True)
        full_df = self._inject_missing_and_outliers(
            full_df,
            rng=rng,
            missing_rate=missing_rate,
            outlier_rate=outlier_rate,
        )
        full_df = full_df.sort_values(by=["date", "barn_id", "batch_id"]).reset_index(drop=True)

        target_path = Path(output_path) if output_path is not None else self.config.raw_data_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        full_df.to_csv(target_path, index=False)
        return full_df


if __name__ == "__main__":
    generator = PoultryDataGenerator()
    df_generated = generator.generate_dataset()
    print(f"Generated dataset saved to: {generator.config.raw_data_path}")
    print(f"Shape: {df_generated.shape}")
