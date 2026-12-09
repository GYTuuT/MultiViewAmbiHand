"""Causal One Euro filtering along shortest arcs on SO(3)."""

from torch import Tensor

from ..geometry.quaternion_ops import quaternion_raw_multiply
from ._oneeuro import _filter_sequence, _OneEuroStream, _validate_parameters
from ._so3 import _normalize, _rotation_difference, _rotation_exp
from .native import Backend, operator, select_backend

__all__ = ["RotationOneEuroFilter", "RotationOneEuroStream"]


def _apply_increment(reference: Tensor, delta_rad: Tensor) -> Tensor:
    return _normalize(quaternion_raw_multiply(_rotation_exp(delta_rad), reference))


class RotationOneEuroFilter:
    """Filter a complete rotation trajectory with angular-speed-adaptive gains.

    Estimate angular velocity in each track's output coordinate frame from the
    full-angle SO(3) residual. The speed sets the fraction of the shortest arc
    used to update that track.

    Parameters
    ----------
    min_cutoff_hz : float, default=1.0
        Finite positive cutoff frequency in Hz at zero estimated angular speed.
    beta : float, default=0.0
        Finite nonnegative gain in Hz per (rad/s).
        Zero gives a fixed cutoff.
    derivative_cutoff_hz : float, default=1.0
        Finite positive cutoff frequency in Hz for the angular velocity estimate.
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
        """Run the causal SO(3) recurrence on a fresh segment.

        Parameters
        ----------
        measurements : Tensor
            Finite, normalizable floating wxyz quaternions of shape (T, J, 4).
            Track order and coordinate frames are fixed for the segment.
        seconds : Tensor
            Finite, strictly increasing acquisition times of shape (T,) in
            seconds. Use float64 for timestamps with a large time origin.

        Returns
        -------
        Tensor
            Unit wxyz quaternions of the same shape, dtype and device as
            measurements. The first output represents the first observation.
        """
        if self._backend == "native":
            return operator("one_euro_sequence", measurements)(
                measurements, seconds, *self._parameters, True
            )
        stream = RotationOneEuroStream(*self._parameters, backend="torch")
        return _filter_sequence(measurements, seconds, 4, stream.step)


class RotationOneEuroStream(_OneEuroStream):
    """Update independent rotations along shortest arcs in acquisition order.

    The first observation initializes the orientation and zero angular
    velocity. Reset the stream at identity or coordinate-frame changes.
    The motion estimate uses the principal angle between the last estimate
    and current observation, with angles bounded by pi.

    Parameters
    ----------
    min_cutoff_hz, beta, derivative_cutoff_hz : float
        Cutoffs and angular speed gain as in `RotationOneEuroFilter`.
    backend : {"native", "torch"}, default="native"
        See `RotationOneEuroFilter`.
    """

    _components = 4

    def step(self, measurement: Tensor, seconds: float) -> Tensor:
        """Move the current orientation towards the latest observed rotation.

        Parameters
        ----------
        measurement : Tensor
            Finite, normalizable floating wxyz quaternions of shape (J, 4),
            with the established track order, coordinate frames, dtype and device.
        seconds : float
            Finite acquisition time in seconds, increasing within the stream.

        Returns
        -------
        Tensor
            Unit wxyz quaternions with the measurement's shape, dtype and device.
        """
        if self._backend == "native":
            return self._native_step(measurement, seconds, rotation=True)
        return self._step(
            _normalize(measurement), seconds, _rotation_difference, _apply_increment
        )
