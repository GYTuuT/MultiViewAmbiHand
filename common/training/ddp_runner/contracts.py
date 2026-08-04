"""Public value and callable contracts for the DDP training runner.

The contracts separate immutable run policy from process-local training objects.
This lets every ``torchrun`` process build ordinary Python models, datasets, and
callables after its distributed device has been selected.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeAlias

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import Dataset

__all__ = [
    "DataLoaderConfig",
    "MetricContribution",
    "TrainingPhase",
    "TrainingRecipe",
    "TrainingRunConfig",
    "TrainingRunResult",
    "TrainingStepOutput",
    "EvaluationPhase",
    "EvaluationStepOutput",
]


PrecisionMode: TypeAlias = Literal["float32", "float16-mixed", "bfloat16-mixed"]
NonFiniteValueAction: TypeAlias = Literal["raise", "skip-update"]
ScalarValue: TypeAlias = torch.Tensor | float | int


@dataclass(frozen=True, slots=True)
class MetricContribution:
    """Represent one batch's additive contribution to a scalar metric.

    Distributed metrics are exact only when ranks reduce sufficient statistics
    rather than pre-averaged batch values. ``total`` is therefore summed across
    batches and ranks, while ``count`` supplies its denominator.

    Parameters
    ----------
    total : torch.Tensor | float | int
        Scalar numerator contributed by the current batch.
    count : torch.Tensor | float | int
        Scalar non-negative denominator contributed by the current batch. A zero
        count records no observation for the metric.
    """

    total: ScalarValue
    count: ScalarValue

    @classmethod
    def from_mean(cls, mean: ScalarValue, count: ScalarValue) -> MetricContribution:
        """Create additive statistics from a mean and its observation count.

        Parameters
        ----------
        mean : torch.Tensor | float | int
            Scalar mean for the current batch or valid subset.
        count : torch.Tensor | float | int
            Number or weight of observations represented by ``mean``.

        Returns
        -------
        MetricContribution
            Contribution whose numerator is ``mean * count``.
        """
        return cls(total=mean * count, count=count)


@dataclass(frozen=True, slots=True)
class TrainingStepOutput:
    """Return the differentiable loss and metric statistics for one batch.

    Parameters
    ----------
    loss : torch.Tensor
        Scalar mean loss for the local batch. The runner preserves its autograd
        graph, averages it over the actual gradient-accumulation window, and lets
        DDP average gradients across ranks.
    metrics : Mapping[str, MetricContribution], default={}
        Detached or detachable reporting statistics. The runner never uses these
        values for backward propagation.
    """

    loss: torch.Tensor
    metrics: Mapping[str, MetricContribution] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvaluationStepOutput:
    """Return additive metric statistics for one evaluation batch.

    Parameters
    ----------
    metrics : Mapping[str, MetricContribution]
        Scalar sufficient statistics reduced over the full evaluation dataset.
    """

    metrics: Mapping[str, MetricContribution]


@dataclass(frozen=True, slots=True)
class DataLoaderConfig:
    """Configure process-local DataLoader resources.

    The runner owns shuffling, distributed sampling, worker seeding, and phase
    ``drop_last`` behavior. This object contains only settings shared by training
    and evaluation loaders.

    Parameters
    ----------
    per_process_batch_size : int
        Number of samples loaded by each process per batch. Must be positive.
    num_workers : int, default=0
        Number of worker processes used by each DataLoader. Must be non-negative.
    pin_memory : bool | None, default=None
        Explicit pin-memory policy. ``None`` enables it on CUDA devices.
    persistent_workers : bool | None, default=None
        Explicit worker-persistence policy. ``None`` enables it when workers are
        present.

    Raises
    ------
    ValueError
        If a numeric setting is invalid or persistent workers are requested with
        no worker processes.
    """

    per_process_batch_size: int
    num_workers: int = 0
    pin_memory: bool | None = None
    persistent_workers: bool | None = None

    def __post_init__(self) -> None:
        if self.per_process_batch_size <= 0:
            raise ValueError("per_process_batch_size must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if self.persistent_workers and self.num_workers == 0:
            raise ValueError(
                "persistent_workers requires at least one DataLoader worker"
            )


TrainingStep: TypeAlias = Callable[[nn.Module, Any], TrainingStepOutput]
EvaluationStep: TypeAlias = Callable[[nn.Module, Any], EvaluationStepOutput]
CollateFunction: TypeAlias = Callable[[list[Any]], Any]


@dataclass(slots=True)
class TrainingPhase:
    """Bind a training dataset to its DataLoader and batch computation.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Map-style dataset sharded by the runner when distributed training is
        active.
    data_loader : DataLoaderConfig
        Process-local batching and worker settings.
    training_step : Callable[[torch.nn.Module, Any], TrainingStepOutput]
        Batch computation called with the DDP-wrapped model during training.
    collate_fn : Callable[[list[Any]], Any] | None, default=None
        Optional DataLoader collation function.
    drop_last_batch : bool, default=True
        Whether each process drops an incomplete final training batch.
    """

    dataset: Dataset[Any]
    data_loader: DataLoaderConfig
    training_step: TrainingStep
    collate_fn: CollateFunction | None = None
    drop_last_batch: bool = True


@dataclass(slots=True)
class EvaluationPhase:
    """Bind an evaluation dataset to exact distributed metric computation.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Map-style dataset partitioned without duplicate padding across ranks.
    data_loader : DataLoaderConfig
        Process-local batching and worker settings.
    evaluation_step : Callable[[torch.nn.Module, Any], EvaluationStepOutput]
        Batch computation called with the unwrapped raw or EMA model.
    collate_fn : Callable[[list[Any]], Any] | None, default=None
        Optional DataLoader collation function.
    """

    dataset: Dataset[Any]
    data_loader: DataLoaderConfig
    evaluation_step: EvaluationStep
    collate_fn: CollateFunction | None = None


OptimizerFactory: TypeAlias = Callable[[nn.Module], Optimizer]
LearningRateSchedulerFactory: TypeAlias = Callable[[Optimizer, int], LRScheduler]


@dataclass(slots=True)
class TrainingRecipe:
    """Collect process-local objects that define one trainable task.

    Keeping task construction in a recipe separates scientific choices from the
    runner's distributed state machine. A recipe is built independently on every
    rank after device selection and process seeding.

    Parameters
    ----------
    model : torch.nn.Module
        Unwrapped model. The runner moves it to the process device and applies DDP
        only for training forward and backward calls.
    training_phase : TrainingPhase
        Required training data and batch computation.
    create_optimizer : callable | None, default=None
        Optional override factory called with the device-resident, unwrapped
        model. When omitted, the runner builds its default AdamW optimizer.
    evaluation_phase : EvaluationPhase | None, default=None
        Optional exact evaluation phase.
    create_learning_rate_scheduler : callable | None, default=None
        Optional override factory receiving the optimizer and total planned
        optimizer updates. When omitted, the runner applies linear warmup followed
        by half-cosine decay using the run configuration's warmup and minimum
        factor. A returned scheduler must support one parameterless ``step`` per
        committed optimizer update.
    experiment_metadata : Mapping[str, Any], default={}
        JSON-serializable, task-owned configuration recorded with the run. Values
        are validated strictly and are not converted with ``str`` fallbacks.
    """

    model: nn.Module
    training_phase: TrainingPhase
    create_optimizer: OptimizerFactory | None = None
    evaluation_phase: EvaluationPhase | None = None
    create_learning_rate_scheduler: LearningRateSchedulerFactory | None = None
    experiment_metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TrainingRunConfig:
    """Define runner-owned policy for one training execution.

    Parameters
    ----------
    output_directory : pathlib.Path
        Final directory for logs, checkpoints, model weights, and run metadata.
    num_epochs : int
        Total number of epochs, including epochs completed before resume.
    learning_rate : float, default=1e-4
        Learning rate used by the default AdamW optimizer. Custom optimizer
        factories remain authoritative over their own learning rates.
    weight_decay : float, default=1e-4
        Weight decay used by the default AdamW optimizer for parameters outside
        the bias and normalization no-decay group.
    minimum_learning_rate_factor : float, default=1e-3
        Minimum multiplier applied to each parameter group's initial learning
        rate by the default half-cosine scheduler.
    warmup_epochs : int | None, default=None
        Linear-warmup duration for the default scheduler. ``None`` selects the
        legacy automatic duration; zero disables warmup.
    random_seed : int, default=3407
        Base seed. Each process derives a distinct seed using its global rank.
    precision : {"float32", "float16-mixed", "bfloat16-mixed"}, default="float32"
        Arithmetic policy. Mixed precision requires a compatible CUDA device.
    gradient_accumulation_steps : int, default=1
        Maximum number of micro-batches in one optimizer update.
    maximum_gradient_norm : float | None, default=1.0
        Global norm limit applied after unscaling and accumulation averaging.
        ``None`` disables clipping.
    exponential_moving_average_decay : float | None, default=None
        EMA decay in ``(0, 1]``. ``None`` disables model averaging.
    non_finite_value_action : {"raise", "skip-update"}, default="raise"
        Collective response to non-finite loss or gradients.
    maximum_skipped_updates : int, default=10
        Maximum skipped optimizer windows before training fails.
    log_every_n_batches : int, default=100
        Process-local progress logging interval in training batches.
    metric_sigfigs : int | None, default=4
        Significant figures used for displayed metrics. ``None`` uses three
        fixed decimal places, matching the legacy metric logger.
    evaluate_every_n_epochs : int, default=1
        Evaluation interval when the recipe supplies an evaluation phase.
    checkpoint_every_n_epochs : int, default=1
        Full-state checkpoint interval. The final epoch is always saved.
    resume_from_checkpoint : pathlib.Path | None, default=None
        Full runner checkpoint to restore strictly before training.
    process_group_initialization_method : str, default="env://"
        PyTorch rendezvous URL used when ``WORLD_SIZE`` is greater than one.
        The external launcher owns endpoint availability and lifecycle.
    process_group_timeout_seconds : int, default=1800
        Timeout for process-group initialization and collectives.

    Raises
    ------
    ValueError
        If a policy value falls outside its documented range.
    """

    output_directory: Path
    num_epochs: int
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    minimum_learning_rate_factor: float = 1e-3
    warmup_epochs: int | None = None
    random_seed: int = 3407
    precision: PrecisionMode = "float32"
    gradient_accumulation_steps: int = 1
    maximum_gradient_norm: float | None = 1.0
    exponential_moving_average_decay: float | None = None
    non_finite_value_action: NonFiniteValueAction = "raise"
    maximum_skipped_updates: int = 10
    log_every_n_batches: int = 100
    metric_sigfigs: int | None = 4
    evaluate_every_n_epochs: int = 1
    checkpoint_every_n_epochs: int = 1
    resume_from_checkpoint: Path | None = None
    process_group_initialization_method: str = "env://"
    process_group_timeout_seconds: int = 1800

    def __post_init__(self) -> None:
        if self.num_epochs <= 0:
            raise ValueError("num_epochs must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if not 0.0 <= self.minimum_learning_rate_factor <= 1.0:
            raise ValueError("minimum_learning_rate_factor must be in [0, 1]")
        if (self.warmup_epochs is not None) and (
            not 0 <= self.warmup_epochs <= self.num_epochs
        ):
            raise ValueError("warmup_epochs must be in [0, num_epochs]")
        if self.precision not in {"float32", "float16-mixed", "bfloat16-mixed"}:
            raise ValueError(f"unsupported precision mode: {self.precision}")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        if (self.maximum_gradient_norm is not None) and (
            self.maximum_gradient_norm <= 0
        ):
            raise ValueError("maximum_gradient_norm must be positive")
        decay = self.exponential_moving_average_decay
        if decay is not None and not (0.0 < decay <= 1.0):
            raise ValueError("exponential_moving_average_decay must be in (0, 1]")
        if self.non_finite_value_action not in {"raise", "skip-update"}:
            raise ValueError(
                "non_finite_value_action must be 'raise' or 'skip-update'"
            )
        if self.maximum_skipped_updates <= 0:
            raise ValueError("maximum_skipped_updates must be positive")
        if self.log_every_n_batches <= 0:
            raise ValueError("log_every_n_batches must be positive")
        if self.metric_sigfigs is not None and self.metric_sigfigs <= 0:
            raise ValueError("metric_sigfigs must be positive when provided")
        if self.evaluate_every_n_epochs <= 0:
            raise ValueError("evaluate_every_n_epochs must be positive")
        if self.checkpoint_every_n_epochs <= 0:
            raise ValueError("checkpoint_every_n_epochs must be positive")
        if self.process_group_timeout_seconds <= 0:
            raise ValueError("process_group_timeout_seconds must be positive")


@dataclass(frozen=True, slots=True)
class TrainingRunResult:
    """Summarize the completed state visible to every participating rank.

    Parameters
    ----------
    output_directory : pathlib.Path
        Directory containing the run's persisted artifacts.
    completed_epochs : int
        Number of epochs represented by the final training state.
    optimizer_steps : int
        Number of committed optimizer updates, including restored updates.
    final_training_metrics : Mapping[str, float]
        Globally reduced metrics from the final executed training epoch.
    final_evaluation_metrics : Mapping[str, float]
        Globally reduced metrics from the most recent evaluation phase.
    """

    output_directory: Path
    completed_epochs: int
    optimizer_steps: int
    final_training_metrics: Mapping[str, float]
    final_evaluation_metrics: Mapping[str, float]
