"""Recipe-driven PyTorch training for local or externally launched execution.

The public API keeps scientific task construction in :class:`TrainingRecipe`
while :func:`run_training` owns distributed setup, numerical policies, exact
metric reduction, and checkpoint ordering. Run an entry script directly for one
process or use ``torchrun`` or another compatible launcher for DDP. The run
configuration can select the PyTorch process-group rendezvous URL without
changing launcher ownership.

Examples
--------
>>> from pathlib import Path
>>> from common.training.ddp_runner import TrainingRunConfig, run_training
>>> config = TrainingRunConfig(output_directory=Path("runs/example"), num_epochs=2)
>>> # run_training(config, build_training_recipe)
"""

from .contracts import (
    DataLoaderConfig,
    EvaluationPhase,
    EvaluationStepOutput,
    MetricContribution,
    TrainingPhase,
    TrainingRecipe,
    TrainingRunConfig,
    TrainingRunResult,
    TrainingStepOutput,
)
from .distributed_context import DistributedRunContext
from .training_runner import run_training

__all__ = [
    "DataLoaderConfig",
    "DistributedRunContext",
    "EvaluationPhase",
    "EvaluationStepOutput",
    "MetricContribution",
    "TrainingPhase",
    "TrainingRecipe",
    "TrainingRunConfig",
    "TrainingRunResult",
    "TrainingStepOutput",
    "run_training",
]
