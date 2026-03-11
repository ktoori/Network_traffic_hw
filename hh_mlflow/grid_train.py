"""Train an FCN salary regressor and log the run to MLflow."""

from __future__ import annotations

import logging

from hh_salary_model.cli_train import parse_train_config
from hh_salary_model.io_utils import DatasetFormatError
from hh_salary_model.trainer import SalaryModelTrainer


logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
LOGGER = logging.getLogger("grid_train")


def main() -> int:
    """Run the training workflow."""
    x_path, y_path, config = parse_train_config()
    trainer = SalaryModelTrainer(config)

    try:
        metrics, run_id = trainer.run(x_path=x_path, y_path=y_path)
    except (FileNotFoundError, DatasetFormatError, ValueError) as exc:
        LOGGER.error("Input validation failed: %s", exc)
        return 2
    except RuntimeError as exc:
        LOGGER.error("Training failed: %s", exc)
        return 1

    LOGGER.info("Model name: %s", config.registered_model_name)
    LOGGER.info("r2_score_test: %.6f", metrics.r2)
    LOGGER.info("RUN_ID: %s", run_id)
    LOGGER.info("Saved model path: %s", config.model_output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
