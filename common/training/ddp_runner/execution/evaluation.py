"""Evaluation invoked by the training epoch schedule."""

from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader

from ..optimization.precision import autocast_context
from ..process import ProcessContext
from ..recipe import EvaluationPhase, PrecisionMode
from ..reporting.metrics import MetricAccumulator
from ..reporting.run_log import RunLog
from .data import move_batch_to_device

__all__: list[str] = []


def run_evaluation_epoch(
    model: nn.Module,
    phase: EvaluationPhase,
    loader: DataLoader[Any],
    process: ProcessContext,
    precision: PrecisionMode,
    run_log: RunLog,
) -> dict[str, float]:
    """Evaluate the selected model once over a pre-built loader.

    The model is the plain raw or EMA module rather than the DDP
    wrapper, so ranks with unequal or empty shards never block on
    implicit forward collectives. Buffers are broadcast from rank zero
    first, keeping every replica's normalization or averaged state
    identical before scoring.

    Parameters
    ----------
    model : nn.Module
        Raw or EMA model to evaluate; not DDP wrapped.
    phase : EvaluationPhase
        Supplies the evaluation step.
    loader : DataLoader[Any]
        Non-padded shard loader built by the orchestrator.
    process : ProcessContext
        Device, distributed flag, and reduction context.
    precision : PrecisionMode
        Autocast mode wrapping the evaluation step.
    run_log : RunLog
        Rank-zero local progress every 100 batches and at the final batch,
        plus the global-reduction stage.

    Returns
    -------
    dict[str, float]
        Global means after summing numerators and denominators across
        ranks. Metrics with zero global count are omitted, and ranks
        without local samples still join the reduction.

    Side Effects
    ------------
    Overwrites model buffers in place when distributed and switches the
    model to eval mode; the training loop restores train mode for the
    next epoch.
    """
    if process.is_distributed:
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)
    model.eval()
    metrics = MetricAccumulator()
    total_batches = len(loader)
    with torch.inference_mode():
        for completed_batches, batch in enumerate(loader, start=1):
            batch = move_batch_to_device(batch, process.device)
            with autocast_context(precision, process.device):
                output = phase.evaluation_batch_fn(model, batch)
            metrics.add(output.metrics)
            if completed_batches % 100 == 0 or completed_batches == total_batches:
                run_log.log_evaluation_progress(completed_batches, total_batches)
    run_log.log_evaluation_reduction()
    return metrics.reduce(process)
