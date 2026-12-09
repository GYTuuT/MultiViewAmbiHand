"""Typed run settings and effective-configuration facts for one invocation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .recipe import NonFiniteValueAction, PrecisionMode

__all__ = ["EffectiveConfiguration", "LoaderFacts", "RunSettings"]


@dataclass(frozen=True, slots=True)
class RunSettings:
    """Entry-level run settings before any loader or component is built.

    This is the internal typed form of the ``run_training`` keyword
    arguments. It keeps configuration reads explicit and gives the run
    snapshot a single serialization point.
    """

    output_directory: Path
    num_epochs: int
    updates_per_epoch: int | None
    learning_rate: float
    weight_decay: float
    minimum_learning_rate_factor: float
    warmup_epochs: int | None
    random_seed: int
    precision: PrecisionMode
    gradient_accumulation_steps: int
    maximum_gradient_norm: float | None
    exponential_moving_average_decay: float | None
    non_finite_value_action: NonFiniteValueAction
    maximum_consecutive_skipped_windows: int
    log_every_n_updates: int
    metric_significant_figures: int | None
    resume_from_checkpoint: Path | None
    process_group_initialization_method: str
    process_group_timeout_seconds: int

    def to_json(self) -> dict[str, Any]:
        """Return the JSON-safe ``run_settings`` snapshot section."""
        return {
            "output_directory": str(self.output_directory),
            "num_epochs": self.num_epochs,
            "updates_per_epoch": self.updates_per_epoch,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "minimum_learning_rate_factor": self.minimum_learning_rate_factor,
            "warmup_epochs": self.warmup_epochs,
            "random_seed": self.random_seed,
            "precision": self.precision,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "maximum_gradient_norm": self.maximum_gradient_norm,
            "exponential_moving_average_decay": (
                self.exponential_moving_average_decay
            ),
            "non_finite_value_action": self.non_finite_value_action,
            "maximum_consecutive_skipped_windows": (
                self.maximum_consecutive_skipped_windows
            ),
            "log_every_n_updates": self.log_every_n_updates,
            "metric_significant_figures": self.metric_significant_figures,
            "resume_from_checkpoint": (
                str(self.resume_from_checkpoint)
                if self.resume_from_checkpoint is not None
                else None
            ),
            "process_group_initialization_method": (
                self.process_group_initialization_method
            ),
            "process_group_timeout_seconds": self.process_group_timeout_seconds,
        }


@dataclass(frozen=True, slots=True)
class LoaderFacts:
    """Observed loader configuration for one phase."""

    batches_per_rank: int
    batch_size_per_process: int
    num_workers: int
    pin_memory: bool
    persistent_workers: bool
    drop_last_batch: bool
    samples: int | None = None

    def to_json(self) -> dict[str, Any]:
        """Return the JSON-safe loader snapshot."""
        return {
            "batches_per_rank": self.batches_per_rank,
            "batch_size_per_process": self.batch_size_per_process,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "persistent_workers": self.persistent_workers,
            "drop_last_batch": self.drop_last_batch,
            **({"samples": self.samples} if self.samples is not None else {}),
        }


@dataclass(frozen=True, slots=True)
class EffectiveConfiguration:
    """Components and data facts that actually took effect in this run."""

    rank: int
    world_size: int
    device: str
    model_class: str
    model_parameters: int
    trainable_parameters: int
    training_loader: LoaderFacts
    evaluation_loader: LoaderFacts | None
    minimum_training_batches_per_rank: int
    required_training_batches_per_rank: int
    global_batch_size_per_update: int
    updates_per_epoch: int
    optimizer: str
    optimizer_source: str
    optimizer_parameter_groups: list[dict[str, Any]]
    scheduler: str
    scheduler_source: str
    gradient_scaler_enabled: bool
    evaluation_weight_source: str
    training_processes: list[dict[str, int | str]]
    warmup_epochs: int | None = None
    minimum_learning_rate_factor: float | None = None

    def to_json(self) -> dict[str, Any]:
        """Return the JSON-safe ``effective_configuration`` snapshot section."""
        payload: dict[str, Any] = {
            "rank": self.rank,
            "world_size": self.world_size,
            "device": self.device,
            "model_class": self.model_class,
            "model_parameters": self.model_parameters,
            "trainable_parameters": self.trainable_parameters,
            "training_loader": self.training_loader.to_json(),
            "evaluation_loader": (
                self.evaluation_loader.to_json()
                if self.evaluation_loader is not None
                else None
            ),
            "minimum_training_batches_per_rank": (
                self.minimum_training_batches_per_rank
            ),
            "required_training_batches_per_rank": (
                self.required_training_batches_per_rank
            ),
            "global_batch_size_per_update": self.global_batch_size_per_update,
            "updates_per_epoch": self.updates_per_epoch,
            "optimizer": self.optimizer,
            "optimizer_source": self.optimizer_source,
            "optimizer_parameter_groups": self.optimizer_parameter_groups,
            "scheduler": self.scheduler,
            "scheduler_source": self.scheduler_source,
            "gradient_scaler_enabled": self.gradient_scaler_enabled,
            "evaluation_weight_source": self.evaluation_weight_source,
            "training_processes": self.training_processes,
        }
        if self.warmup_epochs is not None:
            payload["warmup_epochs"] = self.warmup_epochs
        if self.minimum_learning_rate_factor is not None:
            payload["minimum_learning_rate_factor"] = (
                self.minimum_learning_rate_factor
            )
        return payload
