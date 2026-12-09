"""Business-facing task contracts: recipe, phases, batch outputs, metrics."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import Dataset

__all__ = [
    "DataLoaderConfig",
    "PrecisionMode",
    "NonFiniteValueAction",
    "TrainingBatchFn",
    "EvaluationBatchFn",
    "TrainingPhase",
    "EvaluationPhase",
    "TrainingRecipe",
    "TrainingBatchOutput",
    "EvaluationBatchOutput",
    "MetricContribution",
]

PrecisionMode: TypeAlias = Literal["float32", "float16-mixed", "bfloat16-mixed"]
NonFiniteValueAction: TypeAlias = Literal["raise", "skip-window"]
ScalarValue: TypeAlias = torch.Tensor | float | int
CollateFunction: TypeAlias = Callable[[list[Any]], Any]
OptimizerFactory: TypeAlias = Callable[[nn.Module], Optimizer]
LearningRateSchedulerFactory: TypeAlias = Callable[[Optimizer, int], LRScheduler]


@dataclass(frozen=True, slots=True)
class MetricContribution:
    """One additive statistic supplied by a business batch function.

    Steps report sufficient statistics instead of means so the framework
    can sum numerators and denominators across batches and ranks before
    dividing once; averaging per-batch means would weight batches equally
    regardless of their evidence.

    Attributes
    ----------
    total : torch.Tensor | float | int
        Additive scalar numerator. Tensor values are detached when
        accumulated, so they must not be needed for backpropagation.
    count : torch.Tensor | float | int
        Additive scalar denominator. Expected to be finite and
        non-negative; accumulation rejects violations.
    """

    total: ScalarValue
    count: ScalarValue

    @classmethod
    def from_mean(cls, mean: ScalarValue, count: ScalarValue) -> MetricContribution:
        """Convert a batch mean and its evidence count into a contribution."""
        return cls(total=mean * count, count=count)


@dataclass(frozen=True, slots=True)
class DataLoaderConfig:
    """Per-rank loader resources for one dataset in one phase.

    Attributes
    ----------
    per_process_batch_size : int
        Batch size built for each rank's own shard.
    num_workers : int
        DataLoader worker processes; zero loads in the main process.
    pin_memory : bool | None
        Whether to pin host memory. None resolves to enabled on CUDA.
    persistent_workers : bool | None
        Whether workers survive epochs. None resolves to
        ``num_workers > 0``.
    """

    per_process_batch_size: int
    num_workers: int = 0
    pin_memory: bool | None = None
    persistent_workers: bool | None = None


@dataclass(frozen=True, slots=True)
class TrainingBatchOutput:
    """Gradient source and reporting statistics for one training batch.

    Attributes
    ----------
    loss : torch.Tensor
        Current rank's batch-mean scalar keeping its autograd graph; the
        framework scales, backpropagates, and window-normalizes it.
    metrics : Mapping[str, MetricContribution]
        Reporting-only statistics; they never influence gradients. When
        the key ``training_loss`` is absent, the framework records the
        batch loss with ``count=1`` for each micro-batch that lands in a
        committed window.
    """

    loss: torch.Tensor
    metrics: Mapping[str, MetricContribution] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvaluationBatchOutput:
    """Additive statistics for one evaluation batch.

    Attributes
    ----------
    metrics : Mapping[str, MetricContribution]
        Statistics accumulated across the epoch and reduced across
        ranks; the framework collects no predictions or identifiers.
    """

    metrics: Mapping[str, MetricContribution]


TrainingBatchFn: TypeAlias = Callable[[nn.Module, Any], TrainingBatchOutput]
EvaluationBatchFn: TypeAlias = Callable[[nn.Module, Any], EvaluationBatchOutput]


@dataclass(slots=True)
class TrainingPhase:
    """Training dataset participation for one recipe.

    Attributes
    ----------
    dataset : Dataset[Any]
        Map-style dataset; the framework handles only generic indexing
        and loading, never business fields.
    loader_config : DataLoaderConfig
        Loader resources for this phase.
    training_batch_fn : TrainingBatchFn
        Batch computation returning loss and metric contributions.
    collate_fn : CollateFunction | None
        Consumer collation passed through to the DataLoader unchanged.
    drop_last_batch : bool
        Whether to drop shard tails for equal-length rank iteration;
        False lets the sampler pad shards with repeated indices so ranks
        stay aligned.
    """

    dataset: Dataset[Any]
    loader_config: DataLoaderConfig
    training_batch_fn: TrainingBatchFn
    collate_fn: CollateFunction | None = None
    drop_last_batch: bool = True


@dataclass(slots=True)
class EvaluationPhase:
    """In-training evaluation dataset participation for one recipe.

    Attributes
    ----------
    dataset : Dataset[Any]
        Map-style dataset sharded across ranks without padding
        duplicates, keeping incomplete final batches.
    loader_config : DataLoaderConfig
        Loader resources for this phase.
    evaluation_batch_fn : EvaluationBatchFn
        Gradient-free batch computation returning metric contributions.
    collate_fn : CollateFunction | None
        Consumer collation passed through to the DataLoader unchanged.
    """

    dataset: Dataset[Any]
    loader_config: DataLoaderConfig
    evaluation_batch_fn: EvaluationBatchFn
    collate_fn: CollateFunction | None = None


@dataclass(slots=True)
class TrainingRecipe:
    """A model, its phases, and optional authoritative component factories.

    The recipe separates business decisions (what to train, on which
    data, with which update components) from framework execution: the
    runner calls factories at the right lifecycle points and their
    products are authoritative, so entry-level defaults never override
    them.

    Parameters
    ----------
    model : nn.Module
        Business model moved to the run device and DDP-wrapped by the
        runner; factories and checkpoints always see the raw model.
    training_phase : TrainingPhase
        Dataset and batch computation that drive parameter updates.
    create_optimizer : OptimizerFactory | None
        Receives the device-resident raw model after DDP setup. None
        builds the default AdamW; when provided, its parameter groups win
        and entry-level learning rate and weight decay are ignored.
    evaluation_phase : EvaluationPhase | None
        Optional in-training observation phase; None disables
        evaluation.
    create_learning_rate_scheduler : LearningRateSchedulerFactory | None
        Receives the optimizer and the planned total update count. None
        builds the default linear-warmup plus half-cosine schedule.
    experiment_metadata : Mapping[str, Any]
        JSON-serializable business settings recorded in the run
        snapshot; they describe the experiment and never control
        execution.
    """

    model: nn.Module
    training_phase: TrainingPhase
    create_optimizer: OptimizerFactory | None = None
    evaluation_phase: EvaluationPhase | None = None
    create_learning_rate_scheduler: LearningRateSchedulerFactory | None = None
    experiment_metadata: Mapping[str, Any] = field(default_factory=dict)
