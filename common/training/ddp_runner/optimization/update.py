"""Backward passes and committed accumulation windows."""

import torch

from ..process import ProcessContext
from ..recipe import NonFiniteValueAction
from .state import TrainingState

__all__ = ["backward", "commit_window"]


def backward(state: TrainingState, loss: torch.Tensor) -> None:
    """Backpropagate the loss scaled by the state's gradient scaler."""
    state.gradient_scaler.scale(loss).backward()


def commit_window(
    state: TrainingState,
    process: ProcessContext,
    micro_batch_count: int,
    maximum_gradient_norm: float | None,
    non_finite_value_action: NonFiniteValueAction,
) -> bool:
    """Commit one accumulation window; the only ``update_count`` advance.

    The window keeps DDP gradients equivalent to one averaged batch:
    scaled gradients are unscaled, averaged over the window's micro-batch
    count, and checked for finiteness on every rank before any rank steps.
    On success the order is unscale, normalize, optional clip, optimizer
    step, gradient clear, scheduler step, EMA update, counter increment; a
    skipped window advances none of these.

    Parameters
    ----------
    state : TrainingState
        Mutated in place; see side effects.
    process : ProcessContext
        Used for the all-rank finiteness decision.
    micro_batch_count : int
        Micro-batches actually accumulated in this window.
    maximum_gradient_norm : float | None
        Global-norm clip threshold; None disables clipping.
    non_finite_value_action : NonFiniteValueAction
        ``raise`` aborts training on non-finite gradients;
        ``skip-window`` discards the window instead.

    Returns
    -------
    bool
        True when the window committed and counters advanced.

    Raises
    ------
    FloatingPointError
        If gradients are non-finite and the action is ``raise``.

    Side Effects
    ------------
    Clears gradients in every outcome. On success steps the optimizer
    and scheduler, updates the EMA model, and increments ``update_count``.
    Joins one collective reduction when distributed.
    """
    scaler, optimizer = state.gradient_scaler, state.optimizer
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
    if micro_batch_count > 1:
        for parameter in state.raw_model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(micro_batch_count)
    grads = [
        parameter.grad
        for parameter in state.raw_model.parameters()
        if parameter.grad is not None
    ]
    gradient_inf_norm = torch.nn.utils.get_total_norm(
        grads, norm_type=float("inf"), error_if_nonfinite=False
    )
    local_non_finite = ~torch.isfinite(gradient_inf_norm)
    if process.any_rank_true(local_non_finite):
        optimizer.zero_grad(set_to_none=True)
        if non_finite_value_action == "raise":
            raise FloatingPointError("non-finite gradients")
        if scaler.is_enabled():
            scaler.update()
        return False
    if maximum_gradient_norm is not None:
        torch.nn.utils.clip_grad_norm_(
            state.raw_model.parameters(), maximum_gradient_norm
        )
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    if state.learning_rate_scheduler is not None:
        state.learning_rate_scheduler.step()
    if state.ema_model is not None:
        state.ema_model.update_parameters(state.raw_model)
    state.update_count += 1
    return True
