"""Construction of optimizer, learning-rate scheduler, and EMA components."""

import math
from functools import partial

import torch
from torch import nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from ..recipe import LearningRateSchedulerFactory, OptimizerFactory

__all__ = [
    "create_ema_model",
    "create_learning_rate_scheduler",
    "create_optimizer",
    "resolve_warmup_epochs",
]


def create_optimizer(
    raw_model: nn.Module,
    factory: OptimizerFactory | None,
    learning_rate: float,
    weight_decay: float,
) -> Optimizer:
    """Return the recipe factory's optimizer or the default AdamW.

    Parameters
    ----------
    raw_model : nn.Module
        Device-resident raw model whose parameters are grouped.
    factory : OptimizerFactory | None
        Business factory owning parameter groups and their settings;
        its product is returned unchanged.
    learning_rate : float
        Default-branch learning rate; ignored when factory is provided.
    weight_decay : float
        Default-branch weight decay; ignored when factory is provided.

    Returns
    -------
    Optimizer
        The factory product, or AdamW whose trainable parameters with
        names containing ``bias``, ``norm``, ``bn``, or ``ln`` form a
        zero-decay group.
    """
    if factory is not None:
        return factory(raw_model)
    decay, no_decay = [], []
    for name, parameter in raw_model.named_parameters():
        if parameter.requires_grad:
            group = (
                no_decay
                if any(part in name for part in ("bias", "norm", "bn", "ln"))
                else decay
            )
            group.append(parameter)
    return AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def create_learning_rate_scheduler(
    optimizer: Optimizer,
    factory: LearningRateSchedulerFactory | None,
    updates_per_epoch: int,
    num_epochs: int,
    warmup_epochs: int | None,
    minimum_learning_rate_factor: float,
) -> LRScheduler:
    """Return the recipe factory's scheduler or the warmup-cosine default.

    The default anneals linearly from the minimum factor during warmup,
    then follows a half cosine to the minimum factor at the epoch
    target, stepped once per committed window. A factory scheduler is
    returned unchanged and the default-branch parameters below are
    ignored.

    Parameters
    ----------
    optimizer : Optimizer
        Optimizer whose learning rates the schedule mutates.
    factory : LearningRateSchedulerFactory | None
        Business factory receiving the optimizer and the planned total
        update count ``updates_per_epoch * num_epochs``.
    updates_per_epoch : int
        Planned committed windows per epoch.
    num_epochs : int
        Total epoch target including resumed epochs.
    warmup_epochs : int | None
        Default-branch warmup length; None resolves to
        ``min(max(int(0.1 * num_epochs), 1), 5)``.
    minimum_learning_rate_factor : float
        Default-branch floor as a fraction of the base learning rate.

    Returns
    -------
    LRScheduler
        The factory product or the default LambdaLR schedule.

    Raises
    ------
    TypeError
        If the factory returns an object that is not an LRScheduler.
    ValueError
        If the resolved default warmup or factor lies outside its valid
        range.
    """
    if factory is not None:
        scheduler = factory(optimizer, updates_per_epoch * num_epochs)
        if not isinstance(scheduler, LRScheduler):
            raise TypeError("create_learning_rate_scheduler must return LRScheduler")
        return scheduler
    warmup = resolve_warmup_epochs(warmup_epochs, num_epochs)
    if not 0 <= warmup <= num_epochs:
        raise ValueError("warmup_epochs must be in [0, num_epochs]")
    if not 0.0 <= minimum_learning_rate_factor <= 1.0:
        raise ValueError("minimum_learning_rate_factor must be in [0, 1]")
    return LambdaLR(
        optimizer,
        lr_lambda=partial(
            _half_cosine_learning_rate_factor,
            updates_per_epoch=updates_per_epoch,
            num_epochs=num_epochs,
            warmup_epochs=warmup,
            minimum_learning_rate_factor=minimum_learning_rate_factor,
        ),
    )


def resolve_warmup_epochs(warmup_epochs: int | None, num_epochs: int) -> int:
    """Resolve explicit warmup epochs or the tenth-epoch default in [1, 5]."""
    return (
        warmup_epochs
        if warmup_epochs is not None
        else min(max(int(0.1 * num_epochs), 1), 5)
    )


def _half_cosine_learning_rate_factor(
    scheduler_tick: int,
    *,
    updates_per_epoch: int,
    num_epochs: int,
    warmup_epochs: int,
    minimum_learning_rate_factor: float,
) -> float:
    progress = scheduler_tick / updates_per_epoch
    if warmup_epochs and progress < warmup_epochs:
        return (
            minimum_learning_rate_factor
            + (1.0 - minimum_learning_rate_factor) * progress / warmup_epochs
        )
    effective_epochs = max(num_epochs - warmup_epochs, 1)
    cosine_progress = min(
        max((progress - warmup_epochs) / effective_epochs, 0.0), 1.0
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * cosine_progress))
    return (
        minimum_learning_rate_factor + (1.0 - minimum_learning_rate_factor) * cosine
    )


def create_ema_model(
    raw_model: nn.Module, device: torch.device, decay: float | None
) -> AveragedModel | None:
    """Build the EMA companion model, or None to disable averaging.

    Parameters
    ----------
    raw_model : nn.Module
        Raw model whose parameters and buffers are tracked.
    device : torch.device
        Device the averaged copy lives on.
    decay : float | None
        EMA decay in (0, 1]; None disables EMA entirely.

    Returns
    -------
    AveragedModel | None
        Averaging model, or None when disabled.

    Raises
    ------
    ValueError
        If decay is provided outside (0, 1].
    """
    if decay is None:
        return None
    if not 0.0 < decay <= 1.0:
        raise ValueError("exponential_moving_average_decay must be in (0, 1]")
    return AveragedModel(
        raw_model,
        device=device,
        multi_avg_fn=get_ema_multi_avg_fn(decay),
        use_buffers=True,
    )
