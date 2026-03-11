"""Training orchestration for the HH salary regression project."""

from __future__ import annotations

from pathlib import Path

from sklearn.model_selection import train_test_split

from hh_salary_model.io_utils import load_xy
from hh_salary_model.metrics import RegressionMetrics, calculate_regression_metrics
from hh_salary_model.mlflow_utils import configure_tracking, log_training_run
from hh_salary_model.model import SalaryRegressor
from hh_salary_model.training_types import TrainerConfig


class SalaryModelTrainer:
    """Train, evaluate, save and log the salary regression model."""

    def __init__(self, config: TrainerConfig) -> None:
        self._config = config

    def run(self, x_path: Path, y_path: Path) -> tuple[RegressionMetrics, str]:
        """Execute the full training workflow and return metrics and run ID."""
        x, y = load_xy(x_path, y_path)
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=self._config.test_size,
            random_state=self._config.random_state,
            shuffle=True,
        )

        model = SalaryRegressor(
            hidden_layer_sizes=self._config.hidden_layer_sizes,
            activation=self._config.activation,
            learning_rate_init=self._config.learning_rate_init,
            alpha=self._config.alpha,
            batch_size=self._config.batch_size,
            max_iter=self._config.max_iter,
            random_state=self._config.random_state,
            model_name=self._config.registered_model_name,
        )
        model.fit(x_train, y_train)

        predictions = model.predict(x_test)
        metrics = calculate_regression_metrics(y_test, predictions)

        model_output_path = Path(self._config.model_output_path)
        model.save(model_output_path)

        configure_tracking(
            tracking_uri=self._config.tracking_uri,
            experiment_name=self._config.experiment_name,
        )
        run_id = log_training_run(
            model=model,
            config=self._config,
            metrics=metrics,
            x_test=x_test,
            predictions=predictions,
            model_output_path=model_output_path,
        )
        return metrics, run_id
