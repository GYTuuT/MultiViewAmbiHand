"""Execute training and evaluation epochs against shared runner services."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .contracts import (
    EvaluationPhase,
    EvaluationStepOutput,
    MetricContribution,
    TrainingPhase,
    TrainingRunConfig,
    TrainingStepOutput,
)
from .data_loading import set_training_sampler_epoch
from .distributed_context import DistributedRunContext
from .metric_reduction import MetricAccumulator
from .optimization import OptimizationRuntime
from .run_logging import TrainingRunLogger

__all__: list[str] = []


class TrainingEpochExecutor:
    """Execute accumulation-aware training epochs and report exact metrics.

    This boundary owns batch iteration, DDP ``no_sync`` windows, collective
    handling of invalid losses, skipped-window accounting, and the distinction
    between interval and epoch metrics. Parameter-update mechanics remain in the
    shared optimization runtime, so an epoch can request a commit without
    duplicating optimizer, scheduler, scaler, or EMA state.

    Parameters
    ----------
    config : TrainingRunConfig
        Epoch, accumulation, non-finite, precision, and logging policy.
    context : DistributedRunContext
        Process device and collective decision authority.
    phase : TrainingPhase
        Task-owned dataset computation callable.
    training_model : torch.nn.Module
        Raw model for one process or DDP-wrapped model for distributed training.
    data_loader : torch.utils.data.DataLoader
        Process-local training batches.
    optimization : OptimizationRuntime
        Sole owner of mutable optimization state and update commits.
    run_logger : TrainingRunLogger
        Rank-aware user-facing event logger.

    Attributes
    ----------
    skipped_optimizer_updates : int
        Number of invalid accumulation windows discarded in this run.
    """

    def __init__(
        self,
        config: TrainingRunConfig,
        context: DistributedRunContext,
        phase: TrainingPhase,
        training_model: nn.Module,
        data_loader: DataLoader[Any],
        optimization: OptimizationRuntime,
        run_logger: TrainingRunLogger,
    ) -> None:
        self.config = config
        self.context = context
        self.phase = phase
        self.training_model = training_model
        self.data_loader = data_loader
        self.optimization = optimization
        self.run_logger = run_logger
        self.skipped_optimizer_updates = 0

    def run_epoch(self, epoch_index: int) -> dict[str, float]:
        """Run one training epoch and return globally reduced metric means.

        Parameters
        ----------
        epoch_index : int
            Zero-based epoch index used for sampler shuffling and log labels.

        Returns
        -------
        dict[str, float]
            Metric means reduced from committed windows across all ranks.

        Raises
        ------
        FloatingPointError
            If configured non-finite policy or the skipped-window limit stops
            training.
        RuntimeError
            If any rank cannot fetch its corresponding training batch.

        Side Effects
        ------------
        Advances the training sampler, model, optimization state, and logs.
        """
        set_training_sampler_epoch(self.data_loader, epoch_index)
        self.training_model.train()
        self.optimization.zero_grad()

        epoch_metrics = MetricAccumulator()
        progress_metrics = MetricAccumulator()
        window_metrics = MetricAccumulator()
        window_micro_batches = 0
        window_is_invalid = False
        invalid_reason = ""
        total_batches = len(self.data_loader)
        data_iterator = iter(self.data_loader)

        self.run_logger.log_training_started(
            epoch_index, self.config.num_epochs, self.optimization.optimizer
        )

        for batch_index in range(total_batches):
            batch = self._fetch_training_batch(
                data_iterator, epoch_index, batch_index
            )
            is_window_end = (
                (batch_index + 1) % self.config.gradient_accumulation_steps == 0
                or batch_index + 1 == total_batches
            )

            if not window_is_invalid:
                batch = _move_batch_to_device(batch, self.context.device)
                synchronization_context = self._gradient_sync_context(is_window_end)
                with synchronization_context:
                    with _autocast_context(self.config, self.context):
                        step_output = self.phase.training_step(
                            self.training_model, batch
                        )
                    loss = _validate_training_step_output(step_output)
                    local_non_finite = not bool(torch.isfinite(loss.detach()).item())
                    if self.context.any_rank_true(local_non_finite):
                        invalid_reason = "non-finite training loss"
                        if self.config.non_finite_value_action == "raise":
                            self.optimization.zero_grad()
                            raise FloatingPointError(invalid_reason)
                        window_is_invalid = True
                    else:
                        self.optimization.backward(loss)
                        window_micro_batches += 1
                        reported_metrics = dict(step_output.metrics)
                        reported_metrics.setdefault(
                            "training_loss",
                            MetricContribution.from_mean(loss.detach(), 1),
                        )
                        window_metrics.add(reported_metrics)

            if is_window_end:
                did_commit = False
                if window_is_invalid:
                    self.optimization.zero_grad()
                    self._record_skipped_update(invalid_reason)
                elif window_micro_batches > 0:
                    did_commit = self.optimization.commit_optimizer_update(
                        window_micro_batches
                    )
                    if not did_commit:
                        self._record_skipped_update("non-finite gradients")

                if did_commit:
                    epoch_metrics.merge(window_metrics)
                    progress_metrics.merge(window_metrics)
                window_metrics = MetricAccumulator()
                window_micro_batches = 0
                window_is_invalid = False
                invalid_reason = ""

            should_log = (
                (batch_index + 1) % self.config.log_every_n_batches == 0
                or batch_index + 1 == total_batches
            )
            if should_log:
                self.run_logger.log_training_progress(
                    batch_index + 1, total_batches, progress_metrics.mean_values()
                )
                progress_metrics = MetricAccumulator()

        reduced_metrics = epoch_metrics.reduce(self.context)
        self.run_logger.log_training_completed(epoch_index, self.config.num_epochs)
        return reduced_metrics

    def _record_skipped_update(self, reason: str) -> None:
        self.skipped_optimizer_updates += 1
        self.run_logger.log_skipped_optimizer_update(
            self.skipped_optimizer_updates,
            self.config.maximum_skipped_updates,
            reason,
        )
        if self.skipped_optimizer_updates > self.config.maximum_skipped_updates:
            raise FloatingPointError(
                "maximum_skipped_updates exceeded after " + reason
            )

    def _fetch_training_batch(
        self, data_iterator: Any, epoch_index: int, batch_index: int
    ) -> Any:
        local_error: Exception | None = None
        batch: Any = None
        try:
            batch = next(data_iterator)
        except Exception as error:
            local_error = error

        if self.context.any_rank_true(local_error is not None):
            if local_error is not None:
                raise RuntimeError(
                    "failed to fetch training batch "
                    f"epoch={epoch_index} batch={batch_index}"
                ) from local_error
            raise RuntimeError(
                "a distributed peer failed to fetch training batch "
                f"epoch={epoch_index} batch={batch_index}"
            )
        return batch

    def _gradient_sync_context(
        self, is_window_end: bool
    ) -> AbstractContextManager[Any]:
        if isinstance(self.training_model, DistributedDataParallel) and (
            not is_window_end
        ):
            return self.training_model.no_sync()
        return nullcontext()


class EvaluationEpochExecutor:
    """Evaluate raw or EMA weights with exact distributed metric reduction.

    Evaluation has a distinct synchronization contract from training: the
    selected model's buffers are broadcast once from rank zero, while each rank
    then evaluates a non-padding dataset shard and reduces additive metric totals
    and counts. Keeping this behavior in a dedicated executor prevents inference
    model selection and uneven-shard semantics from leaking into orchestration.

    Parameters
    ----------
    config : TrainingRunConfig
        Precision and epoch-label policy.
    context : DistributedRunContext
        Process device and collective authority.
    phase : EvaluationPhase
        Task-owned evaluation dataset and step callable.
    data_loader : torch.utils.data.DataLoader
        Stable non-padding process-local evaluation shard.
    model : torch.nn.Module
        Raw device-resident training model.
    optimization : OptimizationRuntime
        Owner of the optional EMA model used in preference to raw weights.
    run_logger : TrainingRunLogger
        Rank-aware user-facing event logger.
    """

    def __init__(
        self,
        config: TrainingRunConfig,
        context: DistributedRunContext,
        phase: EvaluationPhase,
        data_loader: DataLoader[Any],
        model: nn.Module,
        optimization: OptimizationRuntime,
        run_logger: TrainingRunLogger,
    ) -> None:
        self.config = config
        self.context = context
        self.phase = phase
        self.data_loader = data_loader
        self.model = model
        self.optimization = optimization
        self.run_logger = run_logger

    def run_epoch(self, epoch_index: int) -> dict[str, float]:
        """Run one inference-only evaluation and return global metric means.

        Parameters
        ----------
        epoch_index : int
            Zero-based training epoch associated with the evaluation.

        Returns
        -------
        dict[str, float]
            Metric means over the full evaluation dataset.

        Side Effects
        ------------
        Broadcasts model buffers, switches the selected model to evaluation mode,
        performs distributed reductions, and writes rank-zero log events.
        """
        averaged_model = self.optimization.averaged_model
        evaluation_model = (
            averaged_model if averaged_model is not None else self.model
        )
        self._synchronize_evaluation_model_buffers(evaluation_model)
        evaluation_model.eval()
        metrics = MetricAccumulator()

        self.run_logger.log_evaluation_started(
            epoch_index,
            self.config.num_epochs,
            uses_averaged_model=averaged_model is not None,
        )

        with torch.inference_mode():
            for batch in self.data_loader:
                batch = _move_batch_to_device(batch, self.context.device)
                with _autocast_context(self.config, self.context):
                    step_output = self.phase.evaluation_step(evaluation_model, batch)
                _validate_evaluation_step_output(step_output)
                metrics.add(step_output.metrics)

        reduced_metrics = metrics.reduce(self.context)
        self.run_logger.log_evaluation_completed(reduced_metrics)
        return reduced_metrics

    def _synchronize_evaluation_model_buffers(
        self, evaluation_model: nn.Module
    ) -> None:
        if not self.context.is_distributed:
            return
        for buffer in evaluation_model.buffers():
            dist.broadcast(buffer, src=0)


def _autocast_context(
    config: TrainingRunConfig, context: DistributedRunContext
) -> AbstractContextManager[Any]:
    if config.precision == "float32":
        return nullcontext()
    dtype = torch.float16 if config.precision == "float16-mixed" else torch.bfloat16
    return torch.autocast(device_type=context.device.type, dtype=dtype)


def _validate_training_step_output(output: object) -> torch.Tensor:
    if not isinstance(output, TrainingStepOutput):
        raise TypeError("training_step must return TrainingStepOutput")
    if not isinstance(output.loss, torch.Tensor):
        raise TypeError("TrainingStepOutput.loss must be a torch.Tensor")
    if output.loss.numel() != 1:
        raise ValueError("TrainingStepOutput.loss must be scalar")
    _validate_metric_contributions(output.metrics)
    return output.loss.reshape(())


def _validate_evaluation_step_output(output: object) -> None:
    if not isinstance(output, EvaluationStepOutput):
        raise TypeError("evaluation_step must return EvaluationStepOutput")
    _validate_metric_contributions(output.metrics)


def _validate_metric_contributions(
    metrics: Mapping[str, MetricContribution],
) -> None:
    if not isinstance(metrics, Mapping):
        raise TypeError("step metrics must be a mapping")
    for metric_name, contribution in metrics.items():
        if not isinstance(metric_name, str) or not metric_name:
            raise TypeError("step metric names must be non-empty strings")
        if not isinstance(contribution, MetricContribution):
            raise TypeError(f"metric '{metric_name}' must be MetricContribution")


def _move_batch_to_device(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(device=device, non_blocking=True)
    if isinstance(batch, Mapping):
        return {
            key: _move_batch_to_device(value, device) for key, value in batch.items()
        }
    if isinstance(batch, tuple):
        moved_values = tuple(_move_batch_to_device(value, device) for value in batch)
        if hasattr(batch, "_fields"):
            return type(batch)(*moved_values)
        return moved_values
    if isinstance(batch, list):
        return [_move_batch_to_device(value, device) for value in batch]
    return batch
