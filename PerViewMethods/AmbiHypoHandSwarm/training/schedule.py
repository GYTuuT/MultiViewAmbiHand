"""Drive Motion's multi-edge supervision from the committed LR scheduler step."""

import math

from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from common.training.ddp_runner import TrainingBatchOutput

from .configs import MotionLossConfig
from .steps import motion_training_step

_DEFAULT_LOSS = MotionLossConfig()


class ScheduledMotionStep:
    """Drive learning-rate warmup and multi-edge supervision by successful updates.

    Parameters
    ----------
    num_epochs : int
        Planned training epoch count.
    loss : MotionLossConfig
        Motion objective weights and multi-edge ramp.
    warmup_epochs : int
        Number of initial training epochs for linear learning-rate warmup.
    """

    def __init__(
        self,
        num_epochs: int,
        loss: MotionLossConfig = _DEFAULT_LOSS,
        *,
        warmup_epochs: int,
    ):
        self.loss = loss
        self.warmup_fraction = warmup_epochs / num_epochs
        self.scheduler: LambdaLR
        self.total_updates: int

    def create_learning_rate_scheduler(
        self, optimizer: Optimizer, total_updates: int
    ) -> LambdaLR:
        """Bind the runner-owned scheduler before the first batch or resume."""
        self.total_updates = total_updates
        warmup = self.warmup_fraction

        def lr_factor(update: int) -> float:
            progress = update / total_updates
            if progress < warmup:
                return 0.001 + 0.999 * progress / warmup
            if warmup == 1:
                return 1.0
            phase = min((progress - warmup) / (1 - warmup), 1)
            return 0.001 + 0.999 * (1 + math.cos(math.pi * phase)) / 2

        self.scheduler = LambdaLR(optimizer, lr_factor)
        return self.scheduler

    @property
    def multi_edge_weight(self) -> float:
        progress = self.scheduler.last_epoch / self.total_updates
        ramp_progress = (
            progress - self.loss.multi_edge_start_fraction
        ) / self.loss.multi_edge_ramp_fraction
        return self.loss.weight_multi_edge_product * min(max(ramp_progress, 0), 1)

    def __call__(
        self, model: nn.Module, batch: dict[str, Tensor]
    ) -> TrainingBatchOutput:
        return motion_training_step(
            model,
            batch,
            weight_rotation_delta=self.loss.weight_rotation_delta,
            weight_joint_reconstruction=self.loss.weight_joint_reconstruction,
            weight_multi_edge_product=self.multi_edge_weight,
            weight_rotation_scale=self.loss.weight_rotation_scale,
        )
