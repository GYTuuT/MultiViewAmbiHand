import math
from collections.abc import Callable

import torch
from torch import Tensor

from .native import Backend, operator, select_backend


def _validate_parameters(
    min_cutoff_hz: float, beta: float, derivative_cutoff_hz: float
) -> None:
    if not math.isfinite(min_cutoff_hz) or min_cutoff_hz <= 0:
        raise ValueError("min_cutoff_hz must be finite and positive")
    if not math.isfinite(derivative_cutoff_hz) or derivative_cutoff_hz <= 0:
        raise ValueError("derivative_cutoff_hz must be finite and positive")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")


def _alpha(cutoff_hz: float | Tensor, dt_s: float) -> float | Tensor:
    scaled_cutoff = math.tau * dt_s * cutoff_hz
    return scaled_cutoff / (1 + scaled_cutoff)


def _filter_sequence(
    measurements: Tensor,
    seconds: Tensor,
    components: int,
    step: Callable[[Tensor, float], Tensor],
) -> Tensor:
    if measurements.ndim != 3 or measurements.shape[-1] != components:
        raise ValueError(f"measurements must have shape (T, J, {components})")
    if seconds.shape != measurements.shape[:1]:
        raise ValueError("seconds must have shape (T,) matching measurements")
    if not len(measurements):
        return measurements.clone()
    return torch.stack(
        [
            step(measurement, timestamp)
            for measurement, timestamp in zip(
                measurements.unbind(0), seconds.tolist(), strict=True
            )
        ]
    )


class _OneEuroStream:
    """Carry the previous estimate, filtered derivative and acquisition time."""

    _components: int

    def __init__(
        self,
        min_cutoff_hz: float = 1.0,
        beta: float = 0.0,
        derivative_cutoff_hz: float = 1.0,
        *,
        backend: Backend = "native",
    ) -> None:
        _validate_parameters(min_cutoff_hz, beta, derivative_cutoff_hz)
        self._backend = select_backend(backend)
        self._min_cutoff_hz = min_cutoff_hz
        self._beta = beta
        self._derivative_cutoff_hz = derivative_cutoff_hz
        self._state: tuple[float, Tensor, Tensor] | None = None

    def reset(self) -> None:
        """Discard the estimate, derivative and clock for a new track segment."""
        self._state = None

    def _native_step(
        self, measurement: Tensor, seconds: float, *, rotation: bool
    ) -> Tensor:
        previous_seconds, previous, velocity = self._state or (None, None, None)
        filtered, velocity = operator("one_euro_step", measurement)(
            measurement,
            previous,
            velocity,
            seconds,
            previous_seconds,
            self._min_cutoff_hz,
            self._beta,
            self._derivative_cutoff_hz,
            rotation,
        )
        self._state = seconds, filtered.clone(), velocity
        return filtered

    def _step(
        self,
        measurement: Tensor,
        seconds: float,
        difference: Callable[[Tensor, Tensor], Tensor],
        apply_increment: Callable[[Tensor, Tensor], Tensor],
    ) -> Tensor:
        if measurement.ndim != 2 or measurement.shape[-1] != self._components:
            raise ValueError(f"measurement must have shape (J, {self._components})")
        if not math.isfinite(seconds):
            raise ValueError("One Euro stream seconds must be finite")
        if self._state is None:
            filtered = measurement.clone()
            velocity = torch.zeros_like(measurement[..., :3])
        else:
            previous_seconds, previous, previous_velocity = self._state
            dt_s = seconds - previous_seconds
            if dt_s <= 0:
                raise ValueError(
                    "One Euro stream seconds must be strictly increasing"
                )
            if measurement.shape != previous.shape:
                raise ValueError(
                    "measurement must retain its track shape until reset"
                )
            if measurement.dtype != previous.dtype:
                raise ValueError("measurement must retain its dtype until reset")
            residual = difference(measurement, previous)
            velocity_alpha = _alpha(self._derivative_cutoff_hz, dt_s)
            velocity = previous_velocity + velocity_alpha * (
                residual / dt_s - previous_velocity
            )
            speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
            cutoff_hz = self._min_cutoff_hz + self._beta * speed
            filtered = apply_increment(previous, _alpha(cutoff_hz, dt_s) * residual)
        self._state = seconds, filtered.clone(), velocity
        return filtered
