"""Label mixture evaluation rows and reduce additive metrics across the primary test sources."""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from common.training.ddp_runner import EvaluationBatchOutput, MetricContribution

from .frame import FrameMixtureDataset
from .temporal import TemporalMixtureDataset

type EvaluationBatchFn = Callable[[nn.Module, Any], EvaluationBatchOutput]


class SourceLabeledTestMixture(Dataset[dict[str, Any]]):
    """Attach the configured source name to every mixture sample."""

    def __init__(
        self, dataset: FrameMixtureDataset | TemporalMixtureDataset
    ) -> None:
        self._dataset = dataset
        self.separate_metric_sources = dataset.separate_metric_sources
        self._source_names = dataset.source_names
        self._source_ends = np.asarray(dataset.cumulative_sizes, dtype=np.int64)

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        source = int(np.searchsorted(self._source_ends, index, side="right"))
        return {**self._dataset[index], "dataset_name": self._source_names[source]}


def split_evaluation_step_by_source(
    evaluation_batch_fn: EvaluationBatchFn,
    *,
    separate_metric_sources: frozenset[str] = frozenset(),
) -> EvaluationBatchFn:
    """Wrap one evaluation step to report metrics per test source.

    Each batch is split along its leading dimension by the collated
    ``dataset_name`` field; the wrapped step runs once per source present
    in the batch and its metric keys are prefixed ``"<source>/<metric>"``.
    Plain metrics sum the original evaluation sources. Wild pseudo-labels
    contribute only to metrics prefixed with their configured branch name.

    Side Effects
    ------------
    Leaves the input batch unchanged; source labels are not passed to the model.
    """

    def step_by_source(
        model: nn.Module, batch: dict[str, Any]
    ) -> EvaluationBatchOutput:
        sample_sources = batch["dataset_name"]
        metrics: dict[str, MetricContribution] = {}
        totals: dict[str, Any] = {}
        counts: dict[str, Any] = {}
        for source in dict.fromkeys(sample_sources):
            rows = torch.as_tensor(
                [
                    row
                    for row, sample_source in enumerate(sample_sources)
                    if sample_source == source
                ],
                dtype=torch.long,
            )
            source_batch = {
                key: value[rows.to(value.device)]
                for key, value in batch.items()
                if key != "dataset_name"
            }
            for metric_name, contribution in evaluation_batch_fn(
                model, source_batch
            ).metrics.items():
                metrics[f"{source}/{metric_name}"] = contribution
                if source in separate_metric_sources:
                    continue
                totals[metric_name] = totals.get(metric_name, 0) + contribution.total
                counts[metric_name] = counts.get(metric_name, 0) + contribution.count
        for metric_name, total in totals.items():
            metrics[metric_name] = MetricContribution(total, counts[metric_name])
        return EvaluationBatchOutput(metrics=metrics)

    return step_by_source
