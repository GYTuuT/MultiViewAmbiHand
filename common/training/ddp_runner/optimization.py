"""Own optimization components and the ordered parameter-update lifecycle."""

from __future__ import annotations

import math
from functools import partial

import torch
from torch import nn
from torch.amp import GradScaler
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .contracts import TrainingRecipe, TrainingRunConfig
from .distributed_context import DistributedRunContext

__all__: list[str] = []


_NO_WEIGHT_DECAY_NAME_FRAGMENTS = ("bias", "norm", "bn", "ln")


class OptimizationRuntime:
    """Own mutable optimization state and commit parameter updates.

    Keeping the optimizer, scheduler, scaler, EMA model, and committed-update
    counter in one runtime gives the numerically significant update order a
    single owner. Training phase execution supplies differentiable losses and
    completed accumulation-window sizes; this object applies the configured
    gradient-scaling and update policy without owning epoch or batch iteration.

    Parameters
    ----------
    config : TrainingRunConfig
        Runner-owned optimization and precision policy.
    context : DistributedRunContext
        Process device and collective decision authority.
    recipe : TrainingRecipe
        Task-owned optional optimizer and scheduler factories.
    model : torch.nn.Module
        Device-resident raw model whose parameters and gradients are optimized.
    optimizer_steps_per_epoch : int
        Planned number of accumulation windows in each training epoch.

    Attributes
    ----------
    optimizer : torch.optim.Optimizer
        Custom or runner-default optimizer for ``model``.
    learning_rate_scheduler : torch.optim.lr_scheduler.LRScheduler | None
        Per-update learning-rate scheduler.
    gradient_scaler : torch.amp.GradScaler
        Float16 scaler, disabled for other precision modes.
    averaged_model : torch.optim.swa_utils.AveragedModel | None
        Optional EMA copy used for evaluation and inference export.
    optimizer_steps : int
        Number of successfully committed parameter updates.
    """

    def __init__(
        self,
        config: TrainingRunConfig,
        context: DistributedRunContext,
        recipe: TrainingRecipe,
        model: nn.Module,
        optimizer_steps_per_epoch: int,
    ) -> None:
        self.config = config
        self.context = context
        self.model = model
        self.optimizer_steps_per_epoch = optimizer_steps_per_epoch

        self.optimizer = self._create_optimizer(recipe)
        total_optimizer_steps = optimizer_steps_per_epoch * config.num_epochs
        self.learning_rate_scheduler = self._create_learning_rate_scheduler(
            recipe, total_optimizer_steps
        )
        self.gradient_scaler = GradScaler(
            device="cuda", enabled=config.precision == "float16-mixed"
        )
        self.averaged_model = self._create_averaged_model()
        self.optimizer_steps = 0

    def zero_grad(self) -> None:
        """Clear all optimizer-owned gradients without materializing zeros."""
        self.optimizer.zero_grad(set_to_none=True)

    def backward(self, loss: torch.Tensor) -> None:
        """Backpropagate one accumulation micro-batch under scaler policy.

        Parameters
        ----------
        loss : torch.Tensor
            Scalar differentiable loss. Accumulation averaging is deferred until
            the window commits so a short final window uses its actual size.

        Side Effects
        ------------
        Accumulates scaled or unscaled gradients on ``model`` parameters.
        """
        if self.gradient_scaler.is_enabled():
            self.gradient_scaler.scale(loss).backward()
        else:
            loss.backward()

    def commit_optimizer_update(self, micro_batch_count: int) -> bool:
        """Commit one valid accumulation window in numerical dependency order.

        Gradients are unscaled before averaging, checked collectively before
        clipping, and then applied. Only a successful optimizer step advances the
        scheduler, EMA model, and committed-update counter.

        Parameters
        ----------
        micro_batch_count : int
            Actual number of backward calls in the accumulation window.

        Returns
        -------
        bool
            ``True`` when parameters were updated; ``False`` when configured
            non-finite handling skipped the window.

        Raises
        ------
        FloatingPointError
            If gradients are non-finite and the configured action is ``raise``.

        Side Effects
        ------------
        Mutates gradients, optimizer, scheduler, scaler, EMA, and the committed
        optimizer-step counter.
        """
        if self.gradient_scaler.is_enabled():
            self.gradient_scaler.unscale_(self.optimizer)

        _divide_gradients(self.model, micro_batch_count)
        local_non_finite = _has_non_finite_gradient(self.model)
        if self.context.any_rank_true(local_non_finite):
            if self.config.non_finite_value_action == "raise":
                self.zero_grad()
                raise FloatingPointError("non-finite gradients")
            if self.gradient_scaler.is_enabled():
                self.gradient_scaler.update()
            self.zero_grad()
            return False

        if self.config.maximum_gradient_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.config.maximum_gradient_norm
            )

        if self.gradient_scaler.is_enabled():
            self.gradient_scaler.step(self.optimizer)
            self.gradient_scaler.update()
        else:
            self.optimizer.step()
        self.zero_grad()

        if self.learning_rate_scheduler is not None:
            self.learning_rate_scheduler.step()
        if self.averaged_model is not None:
            self.averaged_model.update_parameters(self.model)
        self.optimizer_steps += 1
        return True

    def restore_optimizer_steps(self, optimizer_steps: int) -> None:
        """Restore the checkpoint-owned committed-update counter.

        Parameters
        ----------
        optimizer_steps : int
            Non-negative update count already validated by checkpoint loading.

        Side Effects
        ------------
        Replaces the runtime's committed optimizer-step count.
        """
        self.optimizer_steps = optimizer_steps

    def resolved_warmup_epochs(self) -> int:
        """Return the configured or legacy-compatible automatic warmup length."""
        if self.config.warmup_epochs is not None:
            return self.config.warmup_epochs
        return min(max(int(0.1 * self.config.num_epochs), 1), 5)

    def _create_optimizer(self, recipe: TrainingRecipe) -> Optimizer:
        factory = recipe.create_optimizer
        if factory is not None:
            optimizer = factory(self.model)
            if not isinstance(optimizer, Optimizer):
                raise TypeError("create_optimizer must return torch.optim.Optimizer")
            return optimizer

        decay_parameters: list[nn.Parameter] = []
        no_decay_parameters: list[nn.Parameter] = []
        for parameter_name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if any(
                fragment in parameter_name
                for fragment in _NO_WEIGHT_DECAY_NAME_FRAGMENTS
            ):
                no_decay_parameters.append(parameter)
            else:
                decay_parameters.append(parameter)

        parameter_groups = [
            {"params": decay_parameters, "weight_decay": self.config.weight_decay},
            {"params": no_decay_parameters, "weight_decay": 0.0},
        ]
        return AdamW(
            parameter_groups,
            lr=self.config.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

    def _create_learning_rate_scheduler(
        self, recipe: TrainingRecipe, total_optimizer_steps: int
    ) -> LRScheduler | None:
        factory = recipe.create_learning_rate_scheduler
        if factory is None:
            factor = partial(
                _half_cosine_learning_rate_factor,
                optimizer_steps_per_epoch=self.optimizer_steps_per_epoch,
                num_epochs=self.config.num_epochs,
                warmup_epochs=self.resolved_warmup_epochs(),
                minimum_learning_rate_factor=(
                    self.config.minimum_learning_rate_factor
                ),
            )
            return LambdaLR(self.optimizer, lr_lambda=factor)
        scheduler = factory(self.optimizer, total_optimizer_steps)
        if not isinstance(scheduler, LRScheduler):
            raise TypeError(
                "create_learning_rate_scheduler must return "
                "torch.optim.lr_scheduler.LRScheduler"
            )
        return scheduler

    def _create_averaged_model(self) -> AveragedModel | None:
        decay = self.config.exponential_moving_average_decay
        if decay is None:
            return None
        return AveragedModel(
            self.model,
            device=self.context.device,
            multi_avg_fn=get_ema_multi_avg_fn(decay),
            use_buffers=True,
        )


def _half_cosine_learning_rate_factor(
    scheduler_step: int,
    *,
    optimizer_steps_per_epoch: int,
    num_epochs: int,
    warmup_epochs: int,
    minimum_learning_rate_factor: float,
) -> float:
    """Compute the legacy DDP warmup and half-cosine learning-rate factor.

    Expressing progress in fractional epochs reproduces the legacy
    ``HalfCosineLrAdjuster`` curve while allowing ``LambdaLR`` to own scheduler
    state and checkpoint restoration.
    """
    progress = scheduler_step / optimizer_steps_per_epoch
    if warmup_epochs and progress < warmup_epochs:
        warmup_ratio = progress / warmup_epochs
        return (
            minimum_learning_rate_factor
            + (1.0 - minimum_learning_rate_factor) * warmup_ratio
        )

    effective_epochs = max(num_epochs - warmup_epochs, 1)
    cosine_progress = min(
        max((progress - warmup_epochs) / effective_epochs, 0.0), 1.0
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * cosine_progress))
    return (
        minimum_learning_rate_factor + (1.0 - minimum_learning_rate_factor) * cosine
    )


def _divide_gradients(model: nn.Module, divisor: int) -> None:
    if divisor <= 1:
        return
    scale = float(divisor)
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(scale)


def _has_non_finite_gradient(model: nn.Module) -> bool:
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        if not bool(torch.isfinite(parameter.grad).all().item()):
            return True
    return False
