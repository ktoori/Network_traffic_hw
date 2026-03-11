"""Command-line argument parsing for model inference."""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_MODEL_PATH = Path("resources/model.joblib")


def parse_predict_args() -> argparse.Namespace:
    """Parse CLI arguments for batch inference."""
    parser = argparse.ArgumentParser(
        description="Predict salaries from x_data.npy using a trained FCN model."
    )
    parser.add_argument("x_path", type=Path, help="Path to x_data.npy")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to a trained model (default: {DEFAULT_MODEL_PATH})",
    )
    return parser.parse_args()
