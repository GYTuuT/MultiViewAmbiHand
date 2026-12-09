"""Observation-gap planning and measurement noise on filtering timelines."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ._kalman import _build_constant_acceleration_model


@dataclass(frozen=True)
class _GapPlan:
    """Geometry-free timeline: 0 absent, 1 real, 2 interpolated, 3 extrapolated."""

    source: Tensor
    left: Tensor
    right: Tensor
    fraction: Tensor
    run_ids: Tensor


def _plan_observation_gaps(seconds, observed, max_span, max_age):
    """Plan bounded internal interpolation and only physical-segment tail prediction."""
    if seconds.shape != observed.shape or seconds.ndim != 1:
        raise ValueError("seconds and observed must have the same (T,) shape")
    if not torch.isfinite(seconds).all() or not (seconds.diff() > 0).all():
        raise ValueError("seconds must be finite and strictly increasing")
    source = observed.long().clone()
    left = torch.full_like(source, -1)
    right = left.clone()
    fraction = torch.zeros_like(seconds)
    runs = left.clone()
    indices = torch.where(observed)[0].tolist()
    run = 0
    for offset, a in enumerate(indices):
        runs[a] = run
        if offset + 1 == len(indices):
            tail = (seconds > seconds[a]) & (seconds - seconds[a] <= max_age + 1e-10)
            source[tail] = 3
            runs[tail] = run
            break
        b = indices[offset + 1]
        span = seconds[b] - seconds[a]
        if float(span) > max_span + 1e-10:
            run += 1
            continue
        source[a + 1 : b] = 2
        runs[a + 1 : b] = run
        left[a + 1 : b] = a
        right[a + 1 : b] = b
        fraction[a + 1 : b] = (seconds[a + 1 : b] - seconds[a]) / span
    return _GapPlan(source, left, right, fraction, runs)


def _interpolation_variance(noise, seconds, plan, densities, override=None):
    """Assign finite pseudo-observation weights without overwriting real variances.

    Densities are two (T-1,J) continuous CA driving terms. Endpoint-derived
    pseudo measurements are correlated; this is a weight model, not calibration.
    """
    if override is not None and override.shape != noise.shape:
        raise ValueError("interpolation_noise must have shape (T,J)")
    result = noise.clone()
    result[plan.source != 1] = torch.nan
    for a in torch.unique(plan.left[plan.source == 2]).tolist():
        rows = torch.where((plan.source == 2) & (plan.left == a))[0]
        b = int(plan.right[rows[0]])
        if override is not None:
            result[rows] = override[rows]
            continue
        covariance = noise.new_zeros(noise.shape[1], 3, 3)
        for k in range(a, b):
            f, qv, qa = _build_constant_acceleration_model(
                noise, float(seconds[k + 1] - seconds[k])
            )
            covariance = (
                f @ covariance @ f.T
                + densities[0][k, :, None, None] * qv
                + densities[1][k, :, None, None] * qa
            )
        u = plan.fraction[rows].to(noise)[:, None]
        result[rows] = (
            torch.maximum(noise[a], noise[b]) + 4 * u * (1 - u) * covariance[:, 0, 0]
        )
    active = (plan.source == 1) | (plan.source == 2)
    if not torch.isfinite(result[active]).all() or not (result[active] > 0).all():
        raise ValueError(
            "consumed observation variances must be finite and positive"
        )
    return result


def _trajectory_noise(
    measurements, seconds, observed, measurement_noise, process_noise, defaults
):
    """Normalize timeline noise axes without broadcasting mismatched tracks."""
    count, joints = measurements.shape[:2]
    if seconds.shape != (count,) or observed.shape != (count,):
        raise ValueError("time and observation mask must have one entry per frame")
    noise = (
        measurements.new_full((count, joints), defaults[2])
        if measurement_noise is None
        else measurement_noise.to(measurements)
    )
    if noise.shape != (count, joints):
        raise ValueError("measurement_noise must have shape (T,J)")
    densities = (
        tuple(
            measurements.new_full((max(count - 1, 0), joints), value)
            for value in defaults[:2]
        )
        if process_noise is None
        else tuple(value.to(measurements) for value in process_noise)
    )
    if any(value.shape != (max(count - 1, 0), joints) for value in densities):
        raise ValueError("process_noise tensors must have shape (T-1,J)")
    if not torch.isfinite(noise[observed]).all() or not (noise[observed] > 0).all():
        raise ValueError("real observation variances must be finite and positive")
    return noise, densities
