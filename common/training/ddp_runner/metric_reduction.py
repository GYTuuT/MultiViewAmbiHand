"""Accumulate and reduce scalar sufficient statistics across training ranks."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import torch.distributed as dist

from .contracts import MetricContribution, ScalarValue
from .distributed_context import DistributedRunContext

__all__: list[str] = []


class MetricAccumulator:
    """Accumulate metric numerators and denominators without averaging twice."""

    def __init__(self) -> None:
        self._totals: dict[str, float] = {}
        self._counts: dict[str, float] = {}

    def add(self, metrics: Mapping[str, MetricContribution]) -> None:
        """Add one batch's metric contributions."""
        for metric_name, contribution in metrics.items():
            if not metric_name:
                raise ValueError("metric names must be non-empty")
            total = _to_scalar_float(contribution.total, metric_name, "total")
            count = _to_scalar_float(contribution.count, metric_name, "count")
            if not math.isfinite(count) or count < 0:
                raise ValueError(
                    f"metric '{metric_name}' count must be finite and non-negative"
                )
            self._totals[metric_name] = self._totals.get(metric_name, 0.0) + total
            self._counts[metric_name] = self._counts.get(metric_name, 0.0) + count

    def merge(self, other: MetricAccumulator) -> None:
        """Merge another accumulator into this instance."""
        for metric_name, total in other._totals.items():
            self._totals[metric_name] = self._totals.get(metric_name, 0.0) + total
            self._counts[metric_name] = (
                self._counts.get(metric_name, 0.0) + (other._counts[metric_name])
            )

    def mean_values(self) -> dict[str, float]:
        """Return local means for metrics with a positive accumulated count."""
        return {
            metric_name: total / self._counts[metric_name]
            for metric_name, total in self._totals.items()
            if self._counts[metric_name] > 0
        }

    def reduce(self, context: DistributedRunContext) -> dict[str, float]:
        """Reduce totals and counts across ranks and return global means."""
        metric_names = _collect_metric_names(self._totals, context)
        reduced: dict[str, float] = {}
        for metric_name in metric_names:
            statistics = torch.tensor(
                [
                    self._totals.get(metric_name, 0.0),
                    self._counts.get(metric_name, 0.0),
                ],
                dtype=torch.float64,
                device=context.device,
            )
            if context.is_distributed:
                dist.all_reduce(statistics, op=dist.ReduceOp.SUM)
            total = float(statistics[0].item())
            count = float(statistics[1].item())
            if count > 0:
                reduced[metric_name] = total / count
        return reduced


def _collect_metric_names(
    local_totals: Mapping[str, float], context: DistributedRunContext
) -> list[str]:
    local_names = sorted(local_totals)
    if not context.is_distributed:
        return local_names

    gathered_names: list[list[str] | None] = [None] * context.world_size
    dist.all_gather_object(gathered_names, local_names)
    return sorted(
        {
            metric_name
            for rank_names in gathered_names
            if rank_names is not None
            for metric_name in rank_names
        }
    )


def _to_scalar_float(value: ScalarValue, metric_name: str, field_name: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"metric '{metric_name}' {field_name} must be a scalar tensor"
            )
        return float(value.detach().item())
    return float(value)
