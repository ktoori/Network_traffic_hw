"""Dataclasses used by the training pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Parameters used for the train-test split."""

    test_size: float = 0.2
    random_state: int = 42


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    """Hyperparameters and paths used by the trainer."""

    tracking_uri: str
    experiment_name: str
    registered_model_name: str
    model_output_path: str
    hidden_layer_sizes: tuple[int, ...]
    activation: str
    learning_rate_init: float
    alpha: float
    batch_size: int
    max_iter: int
    test_size: float
    random_state: int
