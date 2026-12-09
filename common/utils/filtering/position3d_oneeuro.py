"""Causal One Euro filtering of independent three-dimensional position tracks."""

import torch
from torch import Tensor

from ._oneeuro import _filter_sequence, _OneEuroStream, _validate_parameters
from .native import Backend, operator, select_backend

__all__ = ["PositionOneEuroFilter", "PositionOneEuroStream"]


class PositionOneEuroFilter:
    """Filter a complete position trajectory using speed-adaptive gains.

    The norm of the filtered velocity estimate sets one gain for all three
    coordinates of each track, so changing the coordinate basis preserves the
    strength of the smoothing.

    Parameters
    ----------
    min_cutoff_hz : float, default=1.0
        Finite positive cutoff frequency in Hz at zero estimated speed.
    beta : float, default=0.0
        Finite nonnegative gain in Hz per (coordinate unit/s).
        Zero gives a fixed cutoff.
    derivative_cutoff_hz : float, default=1.0
        Finite positive cutoff frequency in Hz for the velocity estimate.
    backend : {"native", "torch"}, default="native"
        Use lazily built C++/CUDA operators or the PyTorch reference.
    """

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
        self._parameters = min_cutoff_hz, beta, derivative_cutoff_hz

    def filter_online_timestamps(
        self, measurements: Tensor, seconds: Tensor
    ) -> Tensor:
        """Run the causal recurrence on a fresh segment.

        Parameters
        ----------
        measurements : Tensor
            Finite floating positions of shape (T, J, 3). Track order,
            coordinate units and reference frame are fixed for the segment.
        seconds : Tensor
            Finite, strictly increasing acquisition times of shape (T,) in
            seconds. Use float64 for timestamps with a large time origin.

        Returns
        -------
        Tensor
            Filtered positions of the same shape, dtype and device as
            measurements. The first observation initializes the output.
        """
        if self._backend == "native":
            return operator("one_euro_sequence", measurements)(
                measurements, seconds, *self._parameters, False
            )
        stream = PositionOneEuroStream(*self._parameters, backend="torch")
        return _filter_sequence(measurements, seconds, 3, stream.step)


class PositionOneEuroStream(_OneEuroStream):
    """Update independent position tracks in acquisition order.

    The first observation initializes the position and a zero velocity.
    Reset the stream at identity or reference-frame changes.

    Parameters
    ----------
    min_cutoff_hz, beta, derivative_cutoff_hz : float
        Cutoffs and position speed gain as in `PositionOneEuroFilter`.
    backend : {"native", "torch"}, default="native"
        See `PositionOneEuroFilter`.
    """

    _components = 3

    def step(self, measurement: Tensor, seconds: float) -> Tensor:
        """Update the current position estimate using the latest observation.

        Parameters
        ----------
        measurement : Tensor
            Finite floating positions of shape (J, 3), in the same track
            order, units, reference frame, dtype and device as previous steps.
        seconds : float
            Finite acquisition time in seconds, increasing within the stream.

        Returns
        -------
        Tensor
            Filtered positions with the measurement's shape, dtype and device.
        """
        if self._backend == "native":
            return self._native_step(measurement, seconds, rotation=False)
        return self._step(measurement, seconds, torch.sub, torch.add)
