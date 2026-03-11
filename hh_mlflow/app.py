"""CLI entry point for salary prediction."""

from __future__ import annotations

import json
import logging
import sys

from hh_salary_model.cli_predict import parse_predict_args
from hh_salary_model.io_utils import DatasetFormatError, load_x
from hh_salary_model.model import SalaryRegressor


logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
LOGGER = logging.getLogger("app")


def main() -> int:
    """Load a trained model, predict salaries and print JSON to stdout."""
    args = parse_predict_args()

    try:
        model = SalaryRegressor.load(args.model_path)
        x = load_x(args.x_path)
        predictions = model.predict(x)
    except (FileNotFoundError, DatasetFormatError, ValueError) as exc:
        LOGGER.error("Inference input error: %s", exc)
        return 2
    except RuntimeError as exc:
        LOGGER.error("Inference failed: %s", exc)
        return 1

    json.dump([float(value) for value in predictions], sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
