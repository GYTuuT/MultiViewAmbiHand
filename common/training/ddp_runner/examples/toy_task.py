"""A deterministic regression dataset and ordinary PyTorch batch computations."""

from typing import Literal

import torch
from torch import nn
from torch.utils.data import Dataset

from .. import EvaluationBatchOutput, MetricContribution, TrainingBatchOutput

__all__ = [
    "ToyDataset",
    "ToyRegressor",
    "compute_training_step",
    "compute_evaluation_step",
]


class ToyDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, split: Literal["train", "validation"]) -> None:
        self.inputs = torch.linspace(
            -1, 1, 128 if split == "train" else 35
        ).unsqueeze(1)
        self.targets = 2 * self.inputs + 0.5

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[index], self.targets[index]


class ToyRegressor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(inputs)


def compute_training_step(
    model: nn.Module, batch: tuple[torch.Tensor, torch.Tensor]
) -> TrainingBatchOutput:
    inputs, targets = batch
    loss = (model(inputs) - targets).square().mean()
    return TrainingBatchOutput(
        loss,
        {"mean_squared_error": MetricContribution.from_mean(loss, targets.numel())},
    )


def compute_evaluation_step(
    model: nn.Module, batch: tuple[torch.Tensor, torch.Tensor]
) -> EvaluationBatchOutput:
    inputs, targets = batch
    squared_error = (model(inputs) - targets).square()
    return EvaluationBatchOutput(
        {
            "mean_squared_error": MetricContribution(
                squared_error.sum(), squared_error.numel()
            )
        }
    )
