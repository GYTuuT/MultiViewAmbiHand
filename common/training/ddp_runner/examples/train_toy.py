"""Run directly or pass this same entry to torchrun, from the repository root."""

import os
import sys
from dataclasses import dataclass
from datetime import datetime

sys.path.insert(0, os.getcwd())

from common.training.ddp_runner import (
    DataLoaderConfig,
    EvaluationPhase,
    TrainingPhase,
    TrainingRecipe,
    run_training,
)
from common.training.ddp_runner.examples.toy_task import (
    ToyDataset,
    ToyRegressor,
    compute_evaluation_step,
    compute_training_step,
)
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True)
class EntrySettings:
    num_epochs: int = 4
    batch_size: int = 16
    learning_rate: float = 1e-3


SETTINGS = EntrySettings()


def build_recipe() -> TrainingRecipe:
    loader = DataLoaderConfig(per_process_batch_size=SETTINGS.batch_size)
    return TrainingRecipe(
        model=ToyRegressor(),
        training_phase=TrainingPhase(
            ToyDataset("train"), loader, compute_training_step
        ),
        evaluation_phase=EvaluationPhase(
            ToyDataset("validation"), loader, compute_evaluation_step
        ),
        experiment_metadata={"task": "toy_regression"},
    )


if __name__ == "__main__":
    run_training(
        build_recipe,
        output_directory=PROJECT_PATH_MANAGER.run_root
        / "ddp_runner_toy"
        / datetime.now().strftime("%Y%m%d_%H%M%S"),
        num_epochs=SETTINGS.num_epochs,
        learning_rate=SETTINGS.learning_rate,
    )
