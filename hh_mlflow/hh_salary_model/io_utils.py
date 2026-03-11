"""Utilities for loading and validating NumPy datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class DatasetFormatError(ValueError):
    """Raised when an input dataset has an invalid format."""


FloatArray = np.ndarray


def load_x(path: Path) -> FloatArray:
    """Load a feature matrix from a ``.npy`` file and validate its shape."""
    if not path.exists():
        raise FileNotFoundError(f"X file not found: {path}")

    x = np.load(path, allow_pickle=False)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.ndim != 2:
        raise DatasetFormatError(f"X must be 2D, got ndim={x.ndim}")

    return _validate_numeric_array(x, "X")


def load_y(path: Path) -> FloatArray:
    """Load a target vector from a ``.npy`` file and validate its shape."""
    if not path.exists():
        raise FileNotFoundError(f"y file not found: {path}")

    y = np.load(path, allow_pickle=False)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.reshape(-1)
    if y.ndim != 1:
        raise DatasetFormatError(f"y must be 1D, got ndim={y.ndim}")

    return _validate_numeric_array(y, "y")


def load_xy(x_path: Path, y_path: Path) -> tuple[FloatArray, FloatArray]:
    """Load feature and target arrays and validate that their row counts match."""
    x = load_x(x_path)
    y = load_y(y_path)

    if x.shape[0] != y.shape[0]:
        raise DatasetFormatError(
            f"X and y length mismatch: {x.shape[0]} != {y.shape[0]}"
        )
    return x, y


def _validate_numeric_array(array: np.ndarray, name: str) -> FloatArray:
    """Convert an array to ``float64`` and check finite values."""
    try:
        validated = array.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise DatasetFormatError(f"{name} must be convertible to float64") from exc

    if not np.isfinite(validated).all():
        raise DatasetFormatError(f"{name} contains NaN or infinite values")
    if validated.size == 0:
        raise DatasetFormatError(f"{name} must not be empty")
    return validated
