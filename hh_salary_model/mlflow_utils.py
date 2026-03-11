"""MLflow helpers for experiment tracking and model logging."""

from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from hh_salary_model.metrics import RegressionMetrics
from hh_salary_model.model import SalaryRegressor
from hh_salary_model.training_types import TrainerConfig


def configure_tracking(tracking_uri: str, experiment_name: str) -> None:
    """Configure the MLflow tracking server and experiment."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_training_run(
    model: SalaryRegressor,
    config: TrainerConfig,
    metrics: RegressionMetrics,
    x_test,
    predictions,
    model_output_path: Path,
) -> str:
    """Log parameters, metrics, artifacts and the trained model to MLflow."""
    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "model_type": "FCN",
                "hidden_layer_sizes": str(config.hidden_layer_sizes),
                "activation": config.activation,
                "learning_rate_init": config.learning_rate_init,
                "alpha": config.alpha,
                "batch_size": config.batch_size,
                "max_iter": config.max_iter,
                "test_size": config.test_size,
                "random_state": config.random_state,
                "model_name": config.registered_model_name,
            }
        )
        mlflow.log_metric("mae_test", metrics.mae)
        mlflow.log_metric("mse_test", metrics.mse)
        mlflow.log_metric("rmse_test", metrics.rmse)
        mlflow.log_metric("r2_score_test", metrics.r2)

        signature = infer_signature(x_test, predictions)
        mlflow.sklearn.log_model(
            sk_model=model._pipeline,
            artifact_path="model",
            signature=signature,
            registered_model_name=config.registered_model_name,
        )
        mlflow.log_artifact(str(model_output_path), artifact_path="artifacts")
        return run.info.run_id
