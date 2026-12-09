"""Live optimization state shared by the update and checkpoint paths."""

from dataclasses import dataclass

from torch import nn
from torch.amp import GradScaler
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.optim.swa_utils import AveragedModel

__all__ = ["TrainingState"]


@dataclass(slots=True)
class TrainingState:
    """Optimization components and progress counters for one training run.

    The state bundles the raw model, its update components, and the
    progress counters so committing, resuming, and serializing see one
    consistent snapshot. The model is always the raw module, so saved
    state dicts never carry a DDP wrapper prefix. :func:`commit_window`
    is the only place that advances ``update_count``; the training loop
    advances ``next_epoch_index`` once per completed epoch.

    Attributes
    ----------
    raw_model : nn.Module
        Unwrapped business model holding the current parameters.
    optimizer : Optimizer
        Parameter update rule applied by committed windows.
    learning_rate_scheduler : LRScheduler | None
        Stepped once per committed window; None leaves the learning rate
        under the optimizer's own control.
    gradient_scaler : GradScaler
        Scales float16 losses and unscales gradients before the update;
        disabled for float32 and bfloat16.
    ema_model : AveragedModel | None
        Exponential moving average of parameters and buffers; None
        disables EMA tracking.
    next_epoch_index : int
        Zero-based index of the next training epoch.
    update_count : int
        Number of successfully committed update windows, including
        resumed history.
    """

    raw_model: nn.Module
    optimizer: Optimizer
    learning_rate_scheduler: LRScheduler | None
    gradient_scaler: GradScaler
    ema_model: AveragedModel | None = None
    next_epoch_index: int = 0
    update_count: int = 0
