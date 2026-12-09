"""Training epoch loop, accumulation windows, and batch fetching."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from ..optimization.precision import autocast_context
from ..optimization.state import TrainingState
from ..optimization.update import backward, commit_window
from ..process import ProcessContext
from ..recipe import (
    MetricContribution,
    NonFiniteValueAction,
    PrecisionMode,
    TrainingPhase,
)
from ..reporting.metrics import MetricAccumulator
from ..reporting.run_log import RunLog
from .budget import TrainingBudget
from .data import create_training_iterator, move_batch_to_device

__all__ = ["EpochResult", "run_training_epoch"]


@dataclass(frozen=True, slots=True)
class EpochResult:
    """Global metrics and counters produced by one training epoch."""

    metrics: dict[str, float]
    updates_this_epoch: int
    consumed_batches: int
    skipped_windows: int


def run_training_epoch(
    model: nn.Module,
    phase: TrainingPhase,
    loader: DataLoader[Any],
    state: TrainingState,
    process: ProcessContext,
    run_log: RunLog,
    epoch_index: int,
    precision: PrecisionMode,
    budget: TrainingBudget,
    maximum_gradient_norm: float | None,
    non_finite_value_action: NonFiniteValueAction,
    maximum_consecutive_skipped_windows: int,
    log_every_n_updates: int,
) -> EpochResult:
    """Run one training epoch until the update target is committed."""
    model.train()
    state.optimizer.zero_grad(set_to_none=True)
    epoch_metrics = MetricAccumulator()
    progress_metrics = MetricAccumulator()
    window_metrics = MetricAccumulator()
    update_count_at_epoch_start = state.update_count
    skipped_windows = 0
    consecutive_skipped_windows = 0
    window_rejection: str | None = None
    iterator = create_training_iterator(loader, epoch_index)
    for batch_index in range(budget.capacity_batches_per_rank):
        batch = _fetch_training_batch(iterator, process, epoch_index, batch_index)
        window_end = (batch_index + 1) % budget.accumulation_steps == 0
        if window_rejection is None:
            window_rejection = _run_micro_batch(
                model,
                phase,
                state,
                process,
                precision,
                batch,
                window_end,
                non_finite_value_action,
                window_metrics,
            )
        if not window_end:
            continue
        loss_rejected = window_rejection is not None
        if not loss_rejected and not commit_window(
            state,
            process,
            budget.accumulation_steps,
            maximum_gradient_norm,
            non_finite_value_action,
        ):
            window_rejection = "non-finite gradients"
        if window_rejection is not None:
            if loss_rejected:
                # commit_window clears gradients for its own rejection.
                state.optimizer.zero_grad(set_to_none=True)
            skipped_windows += 1
            consecutive_skipped_windows += 1
            run_log.warn_skipped_window(
                consecutive_skipped_windows,
                maximum_consecutive_skipped_windows,
                window_rejection,
            )
            if consecutive_skipped_windows > maximum_consecutive_skipped_windows:
                raise FloatingPointError(
                    f"maximum_consecutive_skipped_windows exceeded at update "
                    f"{state.update_count} after {window_rejection}"
                )
            window_rejection = None
        else:
            consecutive_skipped_windows = 0
            epoch_metrics.merge(window_metrics)
            progress_metrics.merge(window_metrics)
            updates_this_epoch = state.update_count - update_count_at_epoch_start
            if (
                state.update_count % log_every_n_updates == 0
                or updates_this_epoch == budget.updates_per_epoch
            ):
                run_log.log_update_progress(
                    updates_this_epoch,
                    budget.updates_per_epoch,
                    progress_metrics.mean_values(),
                )
                progress_metrics = MetricAccumulator()
            if updates_this_epoch == budget.updates_per_epoch:
                return EpochResult(
                    metrics=epoch_metrics.reduce(process),
                    updates_this_epoch=updates_this_epoch,
                    consumed_batches=batch_index + 1,
                    skipped_windows=skipped_windows,
                )
        window_metrics = MetricAccumulator()
    raise RuntimeError(
        f"Training DataLoader exhausted its complete windows in epoch "
        f"{epoch_index + 1}: target {budget.updates_per_epoch} successful "
        f"updates, committed {state.update_count - update_count_at_epoch_start}, "
        f"skipped {skipped_windows}, consumed "
        f"{budget.capacity_batches_per_rank} batches per rank. Reduce "
        "updates_per_epoch or provide more batches to accommodate skipped "
        "updates."
    )


def _run_micro_batch(
    model: nn.Module,
    phase: TrainingPhase,
    state: TrainingState,
    process: ProcessContext,
    precision: PrecisionMode,
    batch: Any,
    window_end: bool,
    non_finite_value_action: NonFiniteValueAction,
    window_metrics: MetricAccumulator,
) -> str | None:
    """Run forward/backward for one micro-batch and report a rejection."""
    batch = move_batch_to_device(batch, process.device)
    sync = (
        model.no_sync()
        if isinstance(model, DistributedDataParallel) and not window_end
        else nullcontext()
    )
    with sync:
        with autocast_context(precision, process.device):
            step_output = phase.training_batch_fn(model, batch)
        loss = step_output.loss.reshape(())
        if process.any_rank_true(~torch.isfinite(loss.detach())):
            if non_finite_value_action == "raise":
                state.optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError("non-finite training loss")
            if isinstance(model, DistributedDataParallel) and window_end:
                # Finish the reducer started by this synchronized forward.
                # All gradients in the rejected window are discarded below.
                backward(state, loss)
            return "non-finite training loss"
        backward(state, loss)
        metrics = dict(step_output.metrics)
        metrics.setdefault("training_loss", MetricContribution(loss.detach(), 1))
        window_metrics.add(metrics)
        return None


def _fetch_training_batch(
    iterator: Any, process: ProcessContext, epoch_index: int, batch_index: int
) -> Any:
    """Fetch the next batch, failing together when any rank cannot."""
    local_error: Exception | None = None
    batch = None
    try:
        batch = next(iterator)
    except Exception as error:
        local_error = error
    if process.any_rank_true(local_error is not None):
        if local_error is not None:
            raise RuntimeError(
                f"failed to fetch training batch epoch={epoch_index} batch={batch_index}"
            ) from local_error
        raise RuntimeError(
            f"a distributed peer failed to fetch training batch epoch={epoch_index} batch={batch_index}"
        )
    return batch
