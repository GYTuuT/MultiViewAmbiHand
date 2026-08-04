"""Render rank-zero training logs for the recipe-driven runner."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping, Sized
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import cast

from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from .contracts import TrainingRecipe, TrainingRunConfig
from .distributed_context import DistributedRunContext
from .optimization import OptimizationRuntime

__all__: list[str] = []


_DIVIDER_LENGTH = 70

class _MetricFormatter:
    """Render runner-owned scalar metrics in the established log style."""

    def __init__(self, metric_sigfigs: int | None) -> None:
        self._metric_sigfigs = metric_sigfigs
        self._maximum_display_value = (
            1000 if metric_sigfigs is None else 10 ** (metric_sigfigs - 1)
        )
        self._value_width = 0

    def format(self, metrics: Mapping[str, float]) -> str:
        formatted = {
            metric_name: self._format_value(value)
            for metric_name, value in metrics.items()
        }
        if not formatted:
            return ""
        self._value_width = max(
            self._value_width, max(len(value) for value in formatted.values())
        )
        return " | ".join(
            f"{metric_name}: {formatted[metric_name].rjust(self._value_width)}"
            for metric_name in sorted(formatted)
        )

    def _format_value(self, value: float) -> str:
        if math.isnan(value) or math.isinf(value):
            return str(value)
        if abs(value) > self._maximum_display_value:
            return (
                f">{self._maximum_display_value}"
                if value > 0
                else f"<-{self._maximum_display_value}"
            )
        if self._metric_sigfigs is None:
            return f"{value:.3f}"
        return _format_significant(value, self._metric_sigfigs)


class TrainingRunLogger:
    """Own rank-aware handlers and user-facing training message formatting.

    The runner and phase executors report semantic events to this object instead
    of formatting messages themselves. Rank zero writes the same message body to
    the console and ``training.log``; other ranks retain a null handler. Metric
    rendering is owned by a runner-local formatter so log presentation has no
    dependency on another training package.

    Parameters
    ----------
    output_directory : pathlib.Path
        Existing run directory that owns ``training.log``.
    context : DistributedRunContext
        Rank identity controlling handler and message ownership.
    metric_sigfigs : int | None
        Significant-figure policy used by the runner metric formatter.

    Side Effects
    ------------
    Opens console and file handlers on rank zero.
    """

    def __init__(
        self,
        output_directory: Path,
        context: DistributedRunContext,
        metric_sigfigs: int | None,
    ) -> None:
        self.context = context
        self._logger = _create_rank_logger(output_directory, context)
        self._metric_formatter = _MetricFormatter(metric_sigfigs)

    def log_resolved_configuration(
        self,
        config: TrainingRunConfig,
        recipe: TrainingRecipe,
        model: nn.Module,
        training_data_loader: DataLoader[object],
        evaluation_data_loader: DataLoader[object] | None,
        optimization: OptimizationRuntime,
        next_epoch_index: int,
    ) -> None:
        """Log the resolved task, resource, and optimization configuration."""
        if not self.context.is_main_process:
            return
        training_phase = recipe.training_phase
        evaluation_phase = recipe.evaluation_phase
        global_batch_size = (
            training_phase.data_loader.per_process_batch_size
            * self.context.world_size
            * config.gradient_accumulation_steps
        )
        trainable_parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        optimizer_source = (
            "runner default" if recipe.create_optimizer is None else "custom factory"
        )
        scheduler_source = (
            "runner default: linear warmup + half-cosine"
            if recipe.create_learning_rate_scheduler is None
            else "custom factory"
        )
        scheduler = optimization.learning_rate_scheduler
        scheduler_name = (
            type(scheduler).__name__ if scheduler is not None else "disabled"
        )
        amp_status = "enabled" if config.precision != "float32" else "disabled"
        scaler_status = (
            "enabled" if optimization.gradient_scaler.is_enabled() else "disabled"
        )
        resume_path = config.resume_from_checkpoint

        lines = [
            "=" * _DIVIDER_LENGTH,
            f"Run directory: {config.output_directory}",
            (
                f"Rank/World size: {self.context.global_rank}/"
                f"{self.context.world_size}"
            ),
            f"Device: {self.context.device}",
            f"Epochs: {config.num_epochs}",
            (
                "Batch size (per process): "
                f"{training_phase.data_loader.per_process_batch_size}"
            ),
            f"Effective global batch size: {global_batch_size}",
            (f"Training samples: {len(cast(Sized, training_phase.dataset)):,}"),
            (
                f"Evaluation samples: {len(cast(Sized, evaluation_phase.dataset)):,}"
                if evaluation_phase is not None
                else "Evaluation samples: disabled"
            ),
            (f"Training batches per epoch: {len(training_data_loader):,}"),
            (
                f"Evaluation batches per epoch: {len(evaluation_data_loader):,}"
                if evaluation_data_loader is not None
                else "Evaluation batches per epoch: disabled"
            ),
            (
                "Optimizer steps per epoch: "
                f"{optimization.optimizer_steps_per_epoch:,}"
            ),
            (
                f"Optimizer: {type(optimization.optimizer).__name__} "
                f"({optimizer_source})"
            ),
            f"Scheduler: {scheduler_name} ({scheduler_source})",
            (
                "Learning rate (current): "
                f"{_format_learning_rate_range(optimization.optimizer)}"
            ),
        ]
        if recipe.create_learning_rate_scheduler is None:
            initial_learning_rates = [
                float(group.get("initial_lr", group["lr"]))
                for group in optimization.optimizer.param_groups
            ]
            minimum_learning_rates = [
                learning_rate * config.minimum_learning_rate_factor
                for learning_rate in initial_learning_rates
            ]
            lines.extend(
                [
                    (
                        "Learning rate (peak -> minimum): "
                        f"{_format_numeric_range(initial_learning_rates)} -> "
                        f"{_format_numeric_range(minimum_learning_rates)}"
                    ),
                    (f"Warmup epochs: {optimization.resolved_warmup_epochs()}"),
                ]
            )
        lines.extend(
            [
                f"Gradient accumulation: {config.gradient_accumulation_steps}",
                (
                    f"Precision: {config.precision} "
                    f"(AMP: {amp_status}, scaler: {scaler_status})"
                ),
                (
                    f"EMA decay: {config.exponential_moving_average_decay}"
                    if config.exponential_moving_average_decay is not None
                    else "EMA decay: disabled"
                ),
                f"Seed: {config.random_seed}",
                f"Resume path: {resume_path if resume_path else 'none'}",
                f"Trainable parameters: {trainable_parameters:,}",
                "=" * _DIVIDER_LENGTH,
            ]
        )

        for line in lines:
            self._logger.info(line)

        if config.resume_from_checkpoint is not None:
            self._logger.info(
                "Training resumed: checkpoint=%s | next epoch index: %d | "
                "optimizer steps: %d",
                config.resume_from_checkpoint.name,
                next_epoch_index,
                optimization.optimizer_steps,
            )

    def log_training_loop_started(self) -> None:
        """Log entry into the epoch loop."""
        if self.context.is_main_process:
            self._logger.info("Starting training loop")

    def log_training_started(
        self, epoch_index: int, num_epochs: int, optimizer: Optimizer
    ) -> None:
        """Log one training epoch's start and current learning-rate range."""
        if self.context.is_main_process:
            self._logger.info(
                "[Epoch %d/%d] Training started - LR: %s",
                epoch_index + 1,
                num_epochs,
                _format_learning_rate_range(optimizer),
            )

    def log_training_progress(
        self,
        completed_batches: int,
        total_batches: int,
        metrics: Mapping[str, float],
    ) -> None:
        """Log interval-local metrics and batch completion percentage."""
        if not self.context.is_main_process:
            return
        metric_text = self._format_metrics(metrics)
        progress = 100.0 * completed_batches / total_batches
        timestamp = time.strftime("%H:%M:%S", time.localtime())
        message = f"{timestamp} [{progress:5.1f}%]"
        if metric_text:
            message += f" | {metric_text}"
        self._logger.info(message)

    def log_training_completed(self, epoch_index: int, num_epochs: int) -> None:
        """Log completion of one training epoch."""
        if not self.context.is_main_process:
            return
        self._logger.info(
            "[Epoch %d/%d] Training completed", epoch_index + 1, num_epochs
        )

    def log_evaluation_started(
        self, epoch_index: int, num_epochs: int, uses_averaged_model: bool
    ) -> None:
        """Log evaluation start and the selected inference-weight source."""
        if not self.context.is_main_process:
            return
        weight_source = (
            "exponential moving average" if uses_averaged_model else "raw model"
        )
        self._logger.info(
            "[Epoch %d/%d] Evaluation started - weights: %s",
            epoch_index + 1,
            num_epochs,
            weight_source,
        )

    def log_evaluation_completed(self, metrics: Mapping[str, float]) -> None:
        """Log the globally reduced evaluation summary."""
        if not self.context.is_main_process:
            return
        metric_text = self._format_metrics(metrics)
        message = "Evaluation completed"
        if metric_text:
            message += f" - {metric_text}"
        self._logger.info(message)

    def log_skipped_optimizer_update(
        self, skipped_updates: int, maximum_skipped_updates: int, reason: str
    ) -> None:
        """Warn that a non-finite accumulation window was discarded."""
        if self.context.is_main_process:
            self._logger.warning(
                "Warning: skipped optimizer update %d/%d: %s",
                skipped_updates,
                maximum_skipped_updates,
                reason,
            )

    def log_epoch_completed(
        self,
        completed_epoch_number: int,
        num_epochs: int,
        duration_seconds: float,
        checkpoint_path: Path | None,
    ) -> None:
        """Log total epoch duration and an optional checkpoint publication."""
        if not self.context.is_main_process:
            return
        message = (
            f"Epoch {completed_epoch_number}/{num_epochs} finished in "
            f"{duration_seconds:.1f}s"
        )
        if checkpoint_path is not None:
            message += f" | checkpoint: {checkpoint_path.name}"
        self._logger.info(message)
        self._logger.info("-" * _DIVIDER_LENGTH)

    def log_run_completed(self, completed_epochs: int, optimizer_steps: int) -> None:
        """Log the final successful-run banner and progress counters."""
        if not self.context.is_main_process:
            return
        self._logger.info("=" * _DIVIDER_LENGTH)
        self._logger.info("Training completed successfully!")
        self._logger.info(
            "Completed epochs: %d | Optimizer steps: %d",
            completed_epochs,
            optimizer_steps,
        )
        self._logger.info("=" * _DIVIDER_LENGTH)

    def log_training_failure(
        self, next_epoch_index: int, optimizer_steps: int
    ) -> None:
        """Record the active epoch and update counter with the exception trace."""
        if self.context.is_main_process:
            self._logger.exception(
                "Training failed at epoch_index=%d optimizer_steps=%d",
                next_epoch_index,
                optimizer_steps,
            )

    def close(self) -> None:
        """Close and detach all rank-local logging handlers."""
        _close_logger(self._logger)

    def _format_metrics(self, metrics: Mapping[str, float]) -> str:
        return self._metric_formatter.format(metrics)

def _format_significant(value: float, significant_figures: int) -> str:
    try:
        decimal_value = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return format(value, f".{significant_figures}g")

    if decimal_value == 0:
        decimals_needed = max(significant_figures - 1, 0)
        return "0" if decimals_needed == 0 else "0." + ("0" * decimals_needed)

    absolute_value = decimal_value.copy_abs()
    _, digits, exponent = absolute_value.as_tuple()
    integer_digits = max(len(digits) + int(exponent), 1)

    quantizer = Decimal("1").scaleb(integer_digits - significant_figures)
    try:
        rounded = decimal_value.quantize(quantizer, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        return format(value, f".{significant_figures}g")

    rounded_absolute_value = rounded.copy_abs()
    _, rounded_digits, rounded_exponent = rounded_absolute_value.as_tuple()
    rounded_integer_digits = max(len(rounded_digits) + int(rounded_exponent), 1)
    decimals_needed = max(significant_figures - rounded_integer_digits, 0)
    return f"{rounded:.{decimals_needed}f}"


def _create_rank_logger(
    output_directory: Path, context: DistributedRunContext
) -> logging.Logger:
    logger = logging.getLogger(
        f"common.training.ddp_runner.rank_{context.global_rank}"
    )
    logger.setLevel(logging.INFO)
    logger.propagate = False
    _close_logger(logger)

    if not context.is_main_process:
        logger.addHandler(logging.NullHandler())
        return logger

    formatter = logging.Formatter("%(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(
        output_directory / "training.log", mode="a", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def _close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def _format_learning_rate_range(optimizer: Optimizer) -> str:
    learning_rates = [
        float(parameter_group["lr"]) for parameter_group in optimizer.param_groups
    ]
    return _format_numeric_range(learning_rates)


def _format_numeric_range(values: list[float]) -> str:
    if not values:
        return "unavailable"
    minimum_value = min(values)
    maximum_value = max(values)
    if minimum_value == maximum_value:
        return f"{minimum_value:.2e}"
    return f"{minimum_value:.2e} - {maximum_value:.2e}"
