"""Command-line argument parsing for model training."""

from __future__ import annotations

import argparse
from pathlib import Path

from hh_salary_model.training_types import TrainerConfig


DEFAULT_TRACKING_URI = "http://kamnsv.com:55000/"
DEFAULT_EXPERIMENT_NAME = "LIne Regression HH"
DEFAULT_MODEL_OUTPUT = "resources/model.joblib"


def build_train_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for the training script."""
    parser = argparse.ArgumentParser(
        description="Train an FCN regressor for HH salary prediction and log it to MLflow."
    )
    parser.add_argument("x_path", type=Path, help="Path to x_data.npy")
    parser.add_argument("y_path", type=Path, help="Path to y_data.npy")
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Registered model name in MLflow, for example ivanov_ivan_fcn",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=DEFAULT_TRACKING_URI,
        help=f"MLflow tracking URI (default: {DEFAULT_TRACKING_URI})",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=DEFAULT_EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {DEFAULT_EXPERIMENT_NAME})",
    )
    parser.add_argument(
        "--model-out",
        type=str,
        default=DEFAULT_MODEL_OUTPUT,
        help=f"Path to save the trained model (default: {DEFAULT_MODEL_OUTPUT})",
    )
    parser.add_argument(
        "--hidden-layers",
        type=int,
        nargs="+",
        default=[256, 128, 64],
        help="Hidden layer sizes for the FCN model",
    )
    parser.add_argument("--activation", type=str, default="relu")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def parse_train_config() -> tuple[Path, Path, TrainerConfig]:
    """Parse CLI arguments and convert them to a trainer configuration."""
    args = build_train_parser().parse_args()
    config = TrainerConfig(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        registered_model_name=args.model_name,
        model_output_path=args.model_out,
        hidden_layer_sizes=tuple(args.hidden_layers),
        activation=args.activation,
        learning_rate_init=args.learning_rate,
        alpha=args.alpha,
        batch_size=args.batch_size,
        max_iter=args.max_iter,
        test_size=args.test_size,
        random_state=args.seed,
    )
    return args.x_path, args.y_path, config
