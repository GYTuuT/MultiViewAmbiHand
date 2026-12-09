"""Tensor and scalar adapters for the private Kalman operator schemas."""

import torch
from torch import Tensor

from . import operator

# Match filtering::Model in tensor/kalman_model.h.
POSITION, EKF, UKF = range(3)


def noise_options(
    reference: Tensor, value: Tensor | None, default: float, name: str
) -> Tensor:
    """Expand an optional per-track noise value to a scalar or (J,) vector."""
    if value is None:
        return reference.new_tensor(default)
    if value.ndim and value.shape != reference.shape[:1]:
        raise ValueError(f"{name} must be scalar or have shape (J,)")
    return value.to(reference)


def legacy(
    measurements: Tensor,
    seconds: Tensor | None,
    observed: Tensor | None,
    measurement_noise: Tensor | None,
    process_noise: tuple[Tensor, Tensor] | None,
    default_noise: float,
    default_velocity: float,
    default_acceleration: float,
    dt: float,
    *,
    smooth: bool,
    rotation: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Dispatch the legacy complete/masked batch API."""
    if (
        not rotation
        and observed is None
        and measurements.dtype not in (torch.float32, torch.float64)
    ):
        measurements = measurements.to(torch.get_default_dtype())
    return operator("kalman_legacy", measurements)(
        measurements,
        seconds,
        observed,
        measurement_noise,
        *(process_noise or (None, None)),
        default_noise,
        default_velocity,
        default_acceleration,
        dt,
        smooth,
        rotation,
    )


def bootstrap(
    measured: list[Tensor],
    noise: list[Tensor],
    densities: list[tuple[Tensor, Tensor]],
    intervals: list[float],
    *,
    rotation: bool,
) -> tuple[Tensor, Tensor]:
    """Stack the three warm-up observations and dispatch the bootstrap schema."""
    reference = measured[-1]
    velocity, acceleration = zip(*densities, strict=True)
    return operator("kalman_bootstrap", reference)(
        torch.stack(measured),
        torch.stack(noise),
        torch.stack([value.expand(len(reference)) for value in velocity]),
        torch.stack([value.expand(len(reference)) for value in acceleration]),
        *intervals,
        rotation,
    )
