"""Regression metrics used by the training pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass(frozen=True, slots=True)
class RegressionMetrics:
    """A compact report with the main regression metrics."""

    mae: float
    mse: float
    rmse: float
    r2: float


def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> RegressionMetrics:
    """Calculate regression metrics for true and predicted targets."""
    true_values = np.asarray(y_true, dtype=np.float64).reshape(-1)
    predicted_values = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    if true_values.shape[0] != predicted_values.shape[0]:
        raise ValueError(
            "y_true and y_pred must contain the same number of elements"
        )

    mse = float(mean_squared_error(true_values, predicted_values))
    return RegressionMetrics(
        mae=float(mean_absolute_error(true_values, predicted_values)),
        mse=mse,
        rmse=float(np.sqrt(mse)),
        r2=float(r2_score(true_values, predicted_values)),
    )
