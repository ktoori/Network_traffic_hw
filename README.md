# HH Salary Regression with FCN and MLflow

## Overview

This project solves a salary regression task for the HH.ru dataset.
The final model is a fully connected neural network implemented with `MLPRegressor`.
Training runs, parameters, metrics and artifacts are logged to MLflow.

## MLflow settings required by the assignment

- Tracking URI: `http://kamnsv.com:55000/`
- Experiment name: `LIne Regression HH`
- Test metric name: `r2_score_test`
- Model type for naming: `fcn`

Model name format:

```text
<fio_in_latin>_fcn
```

Example:

```text
ivanov_ivan_fcn
```

## Project structure

```text
.
├── app.py
├── grid_train.py
├── requirements.txt
├── resources/
└── hh_salary_model/
    ├── __init__.py
    ├── cli_predict.py
    ├── cli_train.py
    ├── io_utils.py
    ├── metrics.py
    ├── mlflow_utils.py
    ├── model.py
    ├── trainer.py
    └── training_types.py
```

## Minimal system requirements

- Python 3.11+
- 4 GB RAM or more
- Internet access to reach the MLflow server

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Training

```bash
python grid_train.py path/to/x_data.npy path/to/y_data.npy --model-name ivanov_ivan_fcn
```

Example with explicit hyperparameters:

```bash
python grid_train.py data/x_data.npy data/y_data.npy \
  --model-name ivanov_ivan_fcn \
  --hidden-layers 256 128 64 \
  --learning-rate 0.001 \
  --alpha 0.0001 \
  --batch-size 128 \
  --max-iter 500 \
  --seed 42
```

The script prints:

- registered model name
- `r2_score_test`
- `RUN_ID`
- local path to the saved model

## Inference

```bash
python app.py path/to/x_data.npy --model-path resources/model.joblib
```

Output format:

- JSON array
- `float` values
- one predicted salary per input row

## Tests to run before submission

```bash
python -m compileall .
python grid_train.py path/to/x_data.npy path/to/y_data.npy --model-name ivanov_ivan_fcn
python app.py path/to/x_data.npy --model-path resources/model.joblib
```

## What to submit

After training, open the MLflow UI and take:

- your repository URL
- branch name
- the `RUN_ID` of the run with the highest `r2_score_test`

Submission format example:

```text
Repository: https://github.com/your-login/your-repo
Branch: hw3_mlflow_fcn
Run ID: 1234567890abcdef1234567890abcdef
```
