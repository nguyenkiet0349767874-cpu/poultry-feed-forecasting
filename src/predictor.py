"""Inference service for predicting daily chicken feed consumption."""

from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import pandas as pd

from src.model_trainer import ModelTrainer


class FeedPredictor:
    """Loads a trained model artifact and generates feed consumption forecasts."""

    def __init__(self, model_path: Union[str, Path]) -> None:
        self.model_path = Path(model_path)
        self.model: Any = ModelTrainer.load_model(self.model_path)

    def predict_batch(self, features: pd.DataFrame) -> np.ndarray:
        """Predict daily feed consumption (kg) for a batch of feature records."""
        if features.empty:
            raise ValueError("Input features dataframe must not be empty.")
        predictions = self.model.predict(features)
        return np.maximum(np.asarray(predictions, dtype=float), 0.0)

    def predict_single(self, record: Dict[str, Any]) -> float:
        """Predict daily feed consumption (kg) for a single daily farm record."""
        df = pd.DataFrame([record])
        return float(self.predict_batch(df)[0])
