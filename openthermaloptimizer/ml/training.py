"""Model training utilities using scikit-learn."""

from pathlib import Path
from typing import Any, Dict, Tuple
import json
import pickle
import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score


class ModelTrainer:
    """Train simple models for efficiency prediction or anomaly detection."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def _load_training_data(self, training_data_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        """Load training data from a simple CSV-like npy files.
        Expects two files: features.npy and targets.npy in training_data_path.
        """
        training_data_path = Path(training_data_path)
        X = np.load(training_data_path / "features.npy")
        y = np.load(training_data_path / "targets.npy")
        return X, y

    def train_model(
        self,
        model_type: str,
        training_data_path: Path,
        epochs: int = 100,
        batch_size: int = 32
    ) -> Tuple[Any, Dict[str, Any]]:
        X, y = self._load_training_data(training_data_path)

        # Simple incremental regressor
        model = SGDRegressor(max_iter=epochs, tol=1e-3)
        model.fit(X, y)

        y_pred = model.predict(X)
        metrics = {
            "rmse": float(mean_squared_error(y, y_pred, squared=False)),
            "r2": float(r2_score(y, y_pred)),
            "samples": int(len(y)),
            "features": int(X.shape[1]) if X.ndim == 2 else 1,
            "model_type": model_type,
        }
        return model, metrics

    def save_model(self, model: Any, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(model, f)

    def load_model(self, path: Path) -> Any:
        with open(path, "rb") as f:
            return pickle.load(f)
