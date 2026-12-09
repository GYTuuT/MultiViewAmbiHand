"""Recipe-driven single-process or externally launched distributed training.

The public surface is the recipe and batch contract types,
``MetricContribution``, ``TrainingRunResult``, and the single execution
entry ``run_training``. Loader, update, evaluation, reporting, and
checkpoint machinery are internal implementation modules.
"""

from .recipe import (
    DataLoaderConfig,
    EvaluationBatchFn,
    EvaluationBatchOutput,
    EvaluationPhase,
    MetricContribution,
    NonFiniteValueAction,
    PrecisionMode,
    TrainingBatchFn,
    TrainingBatchOutput,
    TrainingPhase,
    TrainingRecipe,
)
from .execution.run import TrainingRunResult, run_training

__all__ = [
    "run_training",
    "TrainingRecipe",
    "TrainingPhase",
    "EvaluationPhase",
    "DataLoaderConfig",
    "TrainingBatchFn",
    "EvaluationBatchFn",
    "TrainingBatchOutput",
    "EvaluationBatchOutput",
    "MetricContribution",
    "PrecisionMode",
    "NonFiniteValueAction",
    "TrainingRunResult",
]
