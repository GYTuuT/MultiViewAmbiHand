"""Shared finite-window Gaussian averaging and bounded observation timelines."""

import math
from typing import cast

import torch
from torch import Tensor
from torch.nn import functional as F

from ._timeline import _GapPlan, _plan_observation_gaps
from .native import Backend, operator, select_backend


def _validate_sigma(sigma_s: float) -> None:
    if not math.isfinite(sigma_s) or sigma_s < 0:
        raise ValueError("sigma_s must be finite and nonnegative")


def _average(
    values: Tensor, seconds: Tensor, sigma_s: float, causal: bool
) -> Tensor:
    """Convolve regular samples, or gather real-time windows for irregular ones."""
    count = len(values)
    if count < 2 or sigma_s == 0:
        return values.clone()
    tolerance = 4 * torch.finfo(seconds.dtype).eps * float(seconds.abs().max())
    relative = seconds - seconds[0]
    step = relative[-1] / (count - 1)
    grid = torch.arange(count, device=seconds.device) * step
    flat = values.flatten(1)
    if bool(((relative - grid).abs() <= tolerance).all()):
        radius = min(count - 1, math.floor((3 * sigma_s + tolerance) / float(step)))
        offsets = torch.arange(
            -radius,
            1 if causal else radius + 1,
            device=values.device,
            dtype=values.dtype,
        )
        kernel = (-(offsets * step.to(values)).square() / (2 * sigma_s**2)).exp()[
            None, None
        ]
        padding = (radius, 0 if causal else radius)
        data = F.pad(flat.T[:, None], padding)
        denominator = F.conv1d(F.pad(values.new_ones(1, 1, count), padding), kernel)
        return (F.conv1d(data, kernel) / denominator).squeeze(1).T.reshape_as(values)
    left = torch.searchsorted(seconds, seconds - 3 * sigma_s - tolerance)
    right = torch.searchsorted(
        seconds, seconds if causal else seconds + 3 * sigma_s + tolerance, right=True
    )
    offsets = torch.arange(int((right - left).max()), device=seconds.device)
    indices = left[:, None] + offsets
    supported = indices < right[:, None]
    indices = indices.clamp(max=count - 1)
    gaps = seconds[:, None] - seconds[indices]
    weights = (-gaps.to(values).square() / (2 * sigma_s**2)).exp() * supported
    weights = weights / weights.sum(-1, keepdim=True)
    return torch.einsum("tw,twc->tc", weights, flat[indices]).reshape_as(values)


def _interpolate(
    left: Tensor, right: Tensor, fraction: Tensor, rotation: bool
) -> Tensor:
    if not rotation:
        return left + fraction * (right - left)
    dot = (left * right).sum(-1, keepdim=True)
    right = torch.where(dot < 0, -right, right)
    angle = dot.abs().clamp(max=1).acos()
    denominator = torch.sinc(angle / math.pi)
    a = (1 - fraction) * torch.sinc((1 - fraction) * angle / math.pi) / denominator
    b = fraction * torch.sinc(fraction * angle / math.pi) / denominator
    result = a * left + b * right
    return result / result.norm(dim=-1, keepdim=True)


def _filter_values(
    measurements: Tensor,
    seconds: Tensor,
    observed: Tensor,
    sigma_s: float,
    max_span: float,
    causal: bool,
    rotation: bool,
) -> tuple[Tensor, _GapPlan]:
    seconds = seconds.to(device=measurements.device, dtype=torch.float64)
    observed = observed.to(device=measurements.device)
    if bool(observed.all()):
        # Complete tracks need no per-observation gap planning.
        if seconds.shape != observed.shape or seconds.ndim != 1:
            raise ValueError("seconds and observed must have the same (T,) shape")
        if not torch.isfinite(seconds).all() or not (seconds.diff() > 0).all():
            raise ValueError("seconds must be finite and strictly increasing")
        missing = torch.full_like(observed, -1, dtype=torch.long)
        boundaries = torch.zeros_like(observed, dtype=torch.long)
        boundaries[1:] = seconds.diff() > max_span + 1e-10
        plan = _GapPlan(
            observed.long(),
            missing,
            missing.clone(),
            torch.zeros_like(seconds),
            boundaries.long().cumsum(0),
        )
    else:
        plan = _plan_observation_gaps(seconds, observed, max_span, 0.0)
    values = measurements.clone()
    if rotation:
        values[observed] = values[observed] / values[observed].norm(
            dim=-1, keepdim=True
        )
    interpolated = plan.source == 2
    values[interpolated] = _interpolate(
        values[plan.left[interpolated]],
        values[plan.right[interpolated]],
        plan.fraction[interpolated].to(values)[:, None, None],
        rotation,
    )
    output = torch.full_like(values, torch.nan)
    if sigma_s == 0:
        output[plan.source > 0] = values[plan.source > 0]
        if causal:
            output[~observed] = torch.nan
        return output, plan
    for run in torch.unique_consecutive(plan.run_ids).tolist():
        if run < 0:
            continue
        rows = torch.where(plan.run_ids == run)[0]
        current = values[rows]
        features = (
            current[..., :, None] * current[..., None, :] if rotation else current
        )
        mean = _average(features, seconds[rows], sigma_s, causal)
        if rotation:
            mean = torch.linalg.eigh(mean).eigenvectors[..., -1]
            mean = torch.where(
                (mean * current).sum(-1, keepdim=True) < 0, -mean, mean
            )
        output[rows] = mean
    if causal:
        # Filled historical samples affect later real outputs, never missing outputs.
        output[~observed] = torch.nan
    return output, plan


class _GaussianStream:
    """Keep a finite causal window and its short-gap interpolation anchor."""

    def __init__(
        self,
        sigma_s: float,
        max_interpolation_span_s: float,
        rotation: bool,
        *,
        backend: Backend,
    ):
        _validate_sigma(sigma_s)
        self._backend = select_backend(backend)
        self.sigma_s = sigma_s
        self.max_interpolation_span_s = max_interpolation_span_s
        self._rotation = rotation
        self.reset()

    def reset(self) -> None:
        """Discard all samples and the acquisition clock."""
        self._times: list[float] = []
        self._values: list[Tensor | None] = []
        self._native_history: Tensor | None = None
        self._native_clock: Tensor | None = None
        self._native_mask: Tensor | None = None

    def advance(self, measurement: Tensor | None, seconds: float) -> Tensor | None:
        """Emit only real-time observations; later endpoints fill history only."""
        if self._backend == "native":
            if self._native_clock is None or self._native_mask is None:
                self._native_clock = torch.empty(
                    0, dtype=torch.float64, device="cpu"
                )
                self._native_mask = torch.empty(0, dtype=torch.bool, device="cpu")
            reference = (
                measurement if measurement is not None else self._native_history
            )
            if reference is None:
                reference = self._native_clock
            result, self._native_history, self._native_clock, self._native_mask = (
                operator("gaussian_advance", reference)(
                    measurement,
                    self._native_history,
                    self._native_clock,
                    self._native_mask,
                    seconds,
                    self.sigma_s,
                    self.max_interpolation_span_s,
                    self._rotation,
                )
            )
            return result
        if self._times and seconds <= self._times[-1]:
            raise ValueError("Gaussian stream seconds must be strictly increasing")
        self._times.append(seconds)
        self._values.append(None if measurement is None else measurement.clone())
        cutoff = seconds - max(3 * self.sigma_s, self.max_interpolation_span_s)
        while len(self._times) > 1 and self._times[1] < cutoff:
            self._times.pop(0)
            self._values.pop(0)
        if measurement is None:
            return None
        values = torch.stack(
            [
                torch.full_like(measurement, torch.nan) if value is None else value
                for value in self._values
            ]
        )
        times = torch.tensor(
            self._times, dtype=torch.float64, device=measurement.device
        )
        observed = torch.tensor(
            [value is not None for value in self._values], device=measurement.device
        )
        result, _ = _filter_values(
            values,
            times,
            observed,
            self.sigma_s,
            self.max_interpolation_span_s,
            True,
            self._rotation,
        )
        return result[-1].clone()

    def step(self, measurement: Tensor, seconds: float) -> Tensor:
        """Advance a genuine observation; the result is always available."""
        return cast(Tensor, self.advance(measurement, seconds))
