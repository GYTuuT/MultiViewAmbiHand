"""Shared covariance algebra and constant-acceleration model for Kalman filters."""

import torch
from torch import Tensor


def _symmetrize(covariance: Tensor) -> Tensor:
    return (covariance + covariance.transpose(-2, -1)) * 0.5


def _solve_spd(matrix: Tensor, right: Tensor) -> Tensor:
    """Solve after diagonal equilibration, without adding statistical noise."""
    scale = matrix.diagonal(dim1=-2, dim2=-1).sqrt()
    normalized = matrix / (scale[..., :, None] * scale[..., None, :])
    factor = torch.linalg.cholesky(normalized)
    return (
        torch.cholesky_solve(right / scale[..., :, None], factor)
        / scale[..., :, None]
    )


def _bootstrap_covariance(
    jacobian: Tensor,
    variances: Tensor,
    transition: Tensor,
    first_process: Tensor,
    second_process: Tensor,
) -> Tensor:
    """Propagate three observation errors and both warmup process increments.

    The initializer Jacobian maps stacked observation errors to the final state
    error. Observations select the first m components of a 3m-dimensional state.
    A first-interval disturbance affects observation 1, observation 2 and the
    true final state; a second-interval disturbance affects only the latter two.
    Subtracting the true state response preserves these correlations.
    """
    dimension = jacobian.shape[-1]
    observed = dimension // 3
    zeros = torch.zeros_like(jacobian[..., :, observed:])
    middle = torch.cat((jacobian[..., :, observed : 2 * observed], zeros), -1)
    last = torch.cat((jacobian[..., :, 2 * observed :], zeros), -1)
    identity = torch.eye(dimension, dtype=jacobian.dtype, device=jacobian.device)
    first_error = middle + (last - identity) @ transition
    second_error = last - identity
    return _symmetrize(
        (jacobian * variances[..., None, :]) @ jacobian.transpose(-2, -1)
        + first_error @ first_process @ first_error.transpose(-2, -1)
        + second_error @ second_process @ second_error.transpose(-2, -1)
    )


def _build_constant_acceleration_model(
    reference: Tensor, delta_time: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the exact transition and integrated unit spectral densities."""
    h = delta_time
    transition = reference.new_tensor([[1, h, h * h / 2], [0, 1, h], [0, 0, 1]])
    velocity = reference.new_tensor(
        [[h**3 / 3, h * h / 2, 0], [h * h / 2, h, 0], [0, 0, 0]]
    )
    acceleration = reference.new_tensor(
        [
            [h**5 / 20, h**4 / 8, h**3 / 6],
            [h**4 / 8, h**3 / 3, h * h / 2],
            [h**3 / 6, h * h / 2, h],
        ]
    )
    return transition, velocity, acceleration
