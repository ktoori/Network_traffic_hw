"""Neural network regressor for HH salary prediction."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import gettempdir

import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


EPSILON = 1e-12
PIPELINE_CACHE_DIR = Path(gettempdir()) / "hh_salary_pipeline_cache"


class ModelNotFittedError(RuntimeError):
    """Raised when prediction is requested before fitting."""


@dataclass(slots=True)
class SalaryRegressor:
    """A fully connected neural network for salary regression."""

    hidden_layer_sizes: tuple[int, ...] = (256, 128, 64)
    activation: str = "relu"
    learning_rate_init: float = 1e-3
    alpha: float = 1e-4
    batch_size: int = 128
    max_iter: int = 500
    early_stopping: bool = True
    validation_fraction: float = 0.1
    random_state: int = 42
    model_name: str = "student_fcn"
    _pipeline: Pipeline | None = field(default=None, init=False, repr=False)

    def fit(self, x: np.ndarray, y: np.ndarray) -> SalaryRegressor:
        """Fit the neural network regressor."""
        x_valid, y_valid = self._validate_train_data(x, y)
        self._pipeline = self._build_pipeline()
        self._pipeline.fit(x_valid, y_valid)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict salaries and clip them to non-negative values."""
        if self._pipeline is None:
            raise ModelNotFittedError("Model is not fitted")

        x_valid = self._validate_predict_data(x)
        predictions = self._pipeline.predict(x_valid)
        return np.maximum(np.asarray(predictions, dtype=np.float64).reshape(-1), 0.0)

    def save(self, path: Path) -> None:
        """Persist the trained model to disk."""
        if self._pipeline is None:
            raise ModelNotFittedError("Nothing to save: model is not fitted")

        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hidden_layer_sizes": self.hidden_layer_sizes,
            "activation": self.activation,
            "learning_rate_init": self.learning_rate_init,
            "alpha": self.alpha,
            "batch_size": self.batch_size,
            "max_iter": self.max_iter,
            "early_stopping": self.early_stopping,
            "validation_fraction": self.validation_fraction,
            "random_state": self.random_state,
            "model_name": self.model_name,
            "pipeline": self._pipeline,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: Path) -> SalaryRegressor:
        """Load the trained model from disk."""
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        payload = joblib.load(path)
        model = cls(
            hidden_layer_sizes=tuple(payload["hidden_layer_sizes"]),
            activation=str(payload["activation"]),
            learning_rate_init=float(payload["learning_rate_init"]),
            alpha=float(payload["alpha"]),
            batch_size=int(payload["batch_size"]),
            max_iter=int(payload["max_iter"]),
            early_stopping=bool(payload["early_stopping"]),
            validation_fraction=float(payload["validation_fraction"]),
            random_state=int(payload["random_state"]),
            model_name=str(payload["model_name"]),
        )
        model._pipeline = payload["pipeline"]
        return model

    def _build_pipeline(self) -> Pipeline:
        """Build a preprocessing and neural-network pipeline."""
        PIPELINE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        estimator = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            learning_rate_init=self.learning_rate_init,
            alpha=self.alpha,
            batch_size=self.batch_size,
            max_iter=self.max_iter,
            early_stopping=self.early_stopping,
            validation_fraction=self.validation_fraction,
            random_state=self.random_state,
            shuffle=True,
        )
        return Pipeline(
            memory=str(PIPELINE_CACHE_DIR),
            steps=[
                ("scaler", StandardScaler()),
                ("regressor", estimator),
            ],
        )

    def _validate_train_data(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate feature and target arrays for training."""
        x_valid = self._validate_predict_data(x)
        y_valid = np.asarray(y, dtype=np.float64).reshape(-1)

        if x_valid.shape[0] != y_valid.shape[0]:
            raise ValueError(
                f"X and y length mismatch: {x_valid.shape[0]} != {y_valid.shape[0]}"
            )
        if not np.isfinite(y_valid).all():
            raise ValueError("y contains NaN or infinite values")
        if np.any(y_valid < 0.0):
            raise ValueError("y must contain non-negative salaries")
        return x_valid, y_valid

    def _validate_predict_data(self, x: np.ndarray) -> np.ndarray:
        """Validate feature matrix before prediction or training."""
        x_valid = np.asarray(x, dtype=np.float64)
        if x_valid.ndim == 1:
            x_valid = x_valid.reshape(1, -1)
        if x_valid.ndim != 2:
            raise ValueError(f"X must be 2D, got ndim={x_valid.ndim}")
        if not np.isfinite(x_valid).all():
            raise ValueError("X contains NaN or infinite values")
        if x_valid.shape[0] < 1 or x_valid.shape[1] < 1:
            raise ValueError(f"X has invalid shape: {x_valid.shape}")
        return x_valid


def is_zero(value: float) -> bool:
    """Return ``True`` when the value is close to zero."""
    return abs(value) <= EPSILON
