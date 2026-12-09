"""Constant-acceleration Kalman filtering and RTS smoothing for 3D positions.

Each track carries [position, velocity, acceleration]. Independent XYZ axes
share a 3x3 covariance. The continuous model is dp=v dt,
dv=a dt+sqrt(q_v) dW_v, da=sqrt(q_a) dW_a. Noise densities are per second;
measurement_noise is a variance per observation, computed by the caller.

Legacy Tensor-returning sequence methods bootstrap from three observations, with
measurement and process uncertainty propagated through the polynomial fit.
Online output preserves the first three observations; RTS preserves the first
two. New filter_*_trajectory methods and advance() with explicit derivative
priors initialize at the first genuine observation. Online gaps advance inertia;
offline gaps use linear pseudo observations before KF/RTS. Their result includes
validity, covariance and measurement provenance. No covariance floor or hidden process noise is added. R must be positive,
q_v and q_a nonnegative. Tensor value ranges are caller preconditions.

Runtime tensors inherit observation dtype/device. Fixed-length bound sequence
methods can be compiled externally with torch.compile(fullgraph=True,
dynamic=False). Reuse and warm the compiled callable; first-call compilation
cost is separate from steady-state latency. Timestamp conversion and stream
state management remain eager. See tests/common/utils/filtering/benchmark_kalman_compile.py.
"""

import math
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

from ._kalman import (
    _bootstrap_covariance,
    _solve_spd,
    _symmetrize,
    _build_constant_acceleration_model,
)
from ._timeline import (
    _plan_observation_gaps,
    _interpolation_variance,
    _trajectory_noise,
)
from .native import Backend, operator, select_backend
from .native import kalman_ops as native_kalman

__all__ = [
    "PositionKalmanFilterBase",
    "PositionKalmanFilterKF",
    "PositionKalmanFilterRTS",
    "PositionKalmanStream",
    "PositionFilterResult",
    "PositionEstimate",
]


@dataclass
class PositionFilterResult:
    """Position estimates on a timeline that can contain missing measurements.

    Attributes
    ----------
    position : Tensor
        (T,J,3) positions in the measurement frame, dtype and device. Invalid
        rows are NaN; observed warmup rows pass through.
    variance : Tensor
        (T,J) isotropic position variances, in squared position units.
    valid : Tensor
        Boolean (T,) mask. Missing rows before the third observation are false.
    """

    position: Tensor
    variance: Tensor
    valid: Tensor


def _build_process_covariance(
    velocity_noise: Tensor,
    acceleration_noise: Tensor,
    velocity_covariance_basis: Tensor,
    acceleration_covariance_basis: Tensor,
) -> Tensor:
    """Combine independent velocity and acceleration driving noise densities."""
    return (
        velocity_noise[..., None, None] * velocity_covariance_basis
        + acceleration_noise[..., None, None] * acceleration_covariance_basis
    )


def _initialize_variable_step(
    measurements: Tensor,
    intervals: list[float],
    measurement_variances: Tensor,
    process_covariances: list[Tensor],
) -> tuple[Tensor, Tensor]:
    """Fit a quadratic at t2 and propagate all three observations and both Qs.

    Inputs are track-major (J,3,3), intervals in seconds, (J,3) measurement
    variances, and two broadcastable (...,3,3) process covariances. With a diffuse
    initial state prior this is the linear Gaussian posterior at observation 2.
    """
    h0, h1 = intervals
    acceleration = measurements.new_tensor(
        [2 / (h0 * (h0 + h1)), -2 / (h0 * h1), 2 / (h1 * (h0 + h1))]
    )
    velocity = measurements.new_tensor([0, -1 / h1, 1 / h1]) + h1 / 2 * acceleration
    jacobian = torch.stack(
        (measurements.new_tensor([0, 0, 1]), velocity, acceleration)
    )
    transition, _, _ = _build_constant_acceleration_model(measurements, h1)
    covariance = _bootstrap_covariance(
        jacobian, measurement_variances, transition, *process_covariances
    )
    return jacobian @ measurements, covariance


def _predict(
    state: Tensor, covariance: Tensor, transition: Tensor, process_covariance: Tensor
) -> tuple[Tensor, Tensor]:
    return transition @ state, _symmetrize(
        transition @ covariance @ transition.transpose(-2, -1) + process_covariance
    )


def _update(
    measurement: Tensor,
    predicted_state: Tensor,
    predicted_covariance: Tensor,
    measurement_noise: Tensor,
    identity: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply the standard gain and Joseph covariance with the declared R."""
    residual = measurement - predicted_state[..., 0, :]
    innovation = predicted_covariance[..., 0, 0] + measurement_noise
    gain = predicted_covariance[..., :, 0] / innovation[..., None]
    state = predicted_state + gain[..., :, None] * residual[..., None, :]
    factor = identity.expand_as(predicted_covariance).clone()
    factor[..., :, 0] -= gain
    covariance = (
        factor @ predicted_covariance @ factor.transpose(-2, -1)
        + measurement_noise[..., None, None]
        * gain[..., :, None]
        * gain[..., None, :]
    )
    return state, _symmetrize(covariance)


def _smooth(
    filtered_state: Tensor,
    filtered_covariance: Tensor,
    predicted_state: Tensor,
    predicted_covariance: Tensor,
    next_smoothed_state: Tensor,
    next_smoothed_covariance: Tensor,
    transition: Tensor,
) -> tuple[Tensor, Tensor]:
    gain = _solve_spd(
        predicted_covariance, transition @ filtered_covariance
    ).transpose(-2, -1)
    state = filtered_state + gain @ (next_smoothed_state - predicted_state)
    covariance = filtered_covariance + gain @ (
        next_smoothed_covariance - predicted_covariance
    ) @ gain.transpose(-2, -1)
    return state, _symmetrize(covariance)


class PositionKalmanFilterBase:
    """Configure independent position tracks under a continuous CA model.

    Parameters
    ----------
    velocity_noise_density, acceleration_noise_density : float
        Finite nonnegative continuous driving noise densities, default 1e-3.
        Units are position_unit^2/s^3 and position_unit^2/s^5, respectively.
        These replace per-step process_noise_velocity/acceleration variances.
    measurement_noise : float
        Positive finite isotropic per-observation variance, default 1e-3,
        in position_unit^2. Quality-to-variance calibration belongs to callers.
    default_delta_time : float
        Positive finite interval in seconds, default 1.0.
    backend : {"native", "torch"}, default="native"
        Use lazily built C++/CUDA operators or the PyTorch reference.

    Notes
    -----
    All four settings are writable scalar attributes. Initial covariance is
    derived from the first three observation variances and two process densities;
    the former initial_covariance and epsilon parameters have been removed.
    Old per-step noise values cannot be reused as densities without calibration.
    For a reference interval h, q_old/h matches the directly driven component's
    marginal variance only, not the old full process covariance.
    """

    def __init__(
        self,
        velocity_noise_density: float = 1e-3,
        acceleration_noise_density: float = 1e-3,
        measurement_noise: float = 1e-3,
        default_delta_time: float = 1.0,
        *,
        backend: Backend = "native",
    ) -> None:
        self._backend = select_backend(backend)
        for name, value in (
            ("velocity_noise_density", velocity_noise_density),
            ("acceleration_noise_density", acceleration_noise_density),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        self._validate_positive_scalar("measurement_noise", measurement_noise)
        self._validate_positive_scalar("default_delta_time", default_delta_time)
        self.velocity_noise_density = float(velocity_noise_density)
        self.acceleration_noise_density = float(acceleration_noise_density)
        self.measurement_noise = float(measurement_noise)
        self.default_delta_time = float(default_delta_time)

    @staticmethod
    def _validate_positive_scalar(name: str, value: float) -> None:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    def _get_delta_time(self, delta_time: float | None) -> float:
        dt = self.default_delta_time if delta_time is None else delta_time
        self._validate_positive_scalar("delta_time", dt)
        return float(dt)

    def filter_masked_timestamps(
        self,
        measurements: Tensor,
        seconds: Tensor,
        observed: Tensor,
        measurement_noise: Tensor,
        *,
        smooth: bool,
    ) -> PositionFilterResult:
        """Estimate a fixed set of tracks without updating on missing rows.

        Three genuine observations initialize the state. Earlier missing rows
        remain unavailable. RTS records every initialized time, including pure
        predictions, so later measurements can condition an internal gap.

        Parameters
        ----------
        measurements : Tensor
            Floating (T,J,3) positions in one fixed frame. Masked values are
            never consumed. Dtype/device are retained.
        seconds : Tensor
            Float64 (T,) strictly increasing acquisition seconds.
        observed : Tensor
            Boolean (T,) measurement mask shared by the J tracks.
        measurement_noise : Tensor
            (T,J) positive measurement variances; masked entries are unused.
        smooth : bool
            Apply backward RTS when true; otherwise return causal estimates.

        Returns
        -------
        PositionFilterResult
            Full timeline positions, variances and availability. Segmentation
            and extrapolation limits belong to the caller. Process densities
            remain constant over this call, including warmup gaps.
        """
        if self._backend == "native":
            return PositionFilterResult(
                *native_kalman.legacy(
                    measurements,
                    seconds,
                    observed,
                    measurement_noise,
                    None,
                    self.measurement_noise,
                    self.velocity_noise_density,
                    self.acceleration_noise_density,
                    self.default_delta_time,
                    smooth=smooth,
                    rotation=False,
                )
            )
        stream = PositionKalmanStream(
            self.velocity_noise_density,
            self.acceleration_noise_density,
            self.measurement_noise,
            self.default_delta_time,
            backend="torch",
        )
        position = torch.full_like(measurements, torch.nan)
        variance = torch.full_like(measurement_noise, torch.nan)
        valid = observed.clone()
        history: list[tuple[int, Tensor, Tensor]] = []
        predictions: list[tuple[Tensor, Tensor, Tensor]] = []
        for t, time in enumerate(self._timestamps(seconds)):
            initialized = stream.state.numel() > 0
            if bool(observed[t]):
                position[t] = stream.step(
                    measurements[t], time, measurement_noise[t]
                )
                variance[t] = measurement_noise[t]
            elif initialized:
                position[t] = stream.predict(time)
                valid[t] = True
            if stream.state.numel():
                variance[t] = stream.covariance[:, 0, 0]
                if smooth:
                    history.append((t, stream.state, stream.covariance))
                    if initialized:
                        predictions.append(
                            (
                                stream.predicted_state,
                                stream.predicted_covariance,
                                stream.transition,
                            )
                        )
        if smooth and history:
            _, state, covariance = history[-1]
            for i in range(len(history) - 2, -1, -1):
                t, filtered, posterior = history[i]
                predicted, prior, transition = predictions[i]
                state, covariance = _smooth(
                    filtered,
                    posterior,
                    predicted,
                    prior,
                    state,
                    covariance,
                    transition,
                )
                position[t] = state[:, 0]
                variance[t] = covariance[:, 0, 0]
        return PositionFilterResult(position, variance, valid)

    def _filter_sequence(
        self,
        measurements: Tensor,
        seconds: Tensor | None,
        measurement_noise: Tensor | None,
        process_noise: tuple[Tensor, Tensor] | None,
        *,
        smooth: bool,
        delta_time: float | None = None,
    ) -> Tensor:
        if self._backend == "native":
            return native_kalman.legacy(
                measurements,
                seconds,
                None,
                measurement_noise,
                process_noise,
                self.measurement_noise,
                self.velocity_noise_density,
                self.acceleration_noise_density,
                self._get_delta_time(delta_time) if seconds is None else 0.0,
                smooth=smooth,
                rotation=False,
            )[0]
        times = (
            self._uniform_times(len(measurements), delta_time)
            if seconds is None
            else self._timestamps(seconds)
        )
        if measurements.ndim != 3 or measurements.shape[-1] != 3:
            raise ValueError("measurements must have shape (T,J,3)")
        if len(measurements) < 3:
            raise ValueError("measurements must contain at least three frames")
        if len(times) != len(measurements):
            raise ValueError("timestamps must have one value per observation")
        if measurements.dtype not in (torch.float32, torch.float64):
            measurements = measurements.to(torch.get_default_dtype())
        if measurement_noise is not None:
            if measurement_noise.shape != measurements.shape[:2]:
                raise ValueError("measurement_noise must have shape (T,J)")
            measurement_noise = measurement_noise.to(measurements)
        if process_noise is not None:
            velocity, acceleration = process_noise
            for value in (velocity, acceleration):
                if value.shape != (len(measurements) - 1, measurements.shape[1]):
                    raise ValueError("process_noise tensors must have shape (T-1,J)")
            process_noise = velocity.to(measurements), acceleration.to(measurements)
        stream = PositionKalmanStream(
            self.velocity_noise_density,
            self.acceleration_noise_density,
            self.measurement_noise,
            self.default_delta_time,
            backend="torch",
        )
        outputs: list[Tensor] = []
        states: list[Tensor] = []
        covariances: list[Tensor] = []
        predictions: list[tuple[Tensor, Tensor, Tensor]] = []
        for index, time in enumerate(times):
            outputs.append(
                stream.step(
                    measurements[index],
                    time,
                    None if measurement_noise is None else measurement_noise[index],
                    None
                    if process_noise is None or index == 0
                    else (process_noise[0][index - 1], process_noise[1][index - 1]),
                )
            )
            if smooth and index >= 2:
                states.append(stream.state)
                covariances.append(stream.covariance)
                if index >= 3:
                    predictions.append(
                        (
                            stream.predicted_state,
                            stream.predicted_covariance,
                            stream.transition,
                        )
                    )
        if smooth:
            state, covariance = states[-1], covariances[-1]
            for index in range(len(states) - 2, -1, -1):
                predicted, predicted_covariance, transition = predictions[index]
                state, covariance = _smooth(
                    states[index],
                    covariances[index],
                    predicted,
                    predicted_covariance,
                    state,
                    covariance,
                    transition,
                )
                outputs[index + 2] = state[:, 0].clone()
        return torch.stack(outputs)

    def _uniform_times(self, count: int, delta_time: float | None) -> list[float]:
        dt = self._get_delta_time(delta_time)
        return [i * dt for i in range(count)]

    @staticmethod
    def _timestamps(seconds: Tensor) -> list[float]:
        if seconds.ndim != 1:
            raise ValueError("seconds must have shape (T,)")
        return seconds.tolist()


class PositionKalmanFilterKF(PositionKalmanFilterBase):
    """Apply causal filtering with fresh state for each sequence.

    See Also
    --------
    PositionKalmanFilterBase : Parameters and continuous noise units.
    """

    def filter_online_trajectory(
        self,
        measurements: Tensor,
        seconds: Tensor,
        observed: Tensor,
        *,
        initial_velocity_variance: float,
        initial_acceleration_variance: float,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
        max_prediction_age_s: float = 0.3,
    ) -> "PositionEstimate":
        """Replay the causal stream on the full acquisition timeline.

        Parameters
        ----------
        measurements, seconds, observed
            (T,J,3) positions, float64 (T,) acquisition seconds and Boolean (T,)
            real-observation mask. Missing values are ignored, not zeroed.
        initial_velocity_variance, initial_acceleration_variance
            Positive first-observation derivative priors in unit²/s² and unit²/s⁴.
        measurement_noise, process_noise
            (T,J) real observation variances and two (T-1,J) incoming densities.
            None uses constructor defaults; dtype/device follow measurements.
        max_prediction_age_s
            Maximum terminal prediction age in seconds.

        Returns
        -------
        PositionEstimate
            Full timeline means, uncertainty and observation provenance.
        """
        return _position_trajectory(
            self,
            measurements,
            seconds,
            observed,
            initial_velocity_variance=initial_velocity_variance,
            initial_acceleration_variance=initial_acceleration_variance,
            measurement_noise=measurement_noise,
            process_noise=process_noise,
            max_prediction_age_s=max_prediction_age_s,
        )

    def filter_online(
        self,
        measurements: Tensor,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
        delta_time: float | None = None,
    ) -> Tensor:
        """Filter fixed-interval positions without accessing future observations.

        Parameters
        ----------
        measurements : Tensor
            (T,J,3), T >= 3, in one fixed coordinate frame. Float32/float64 retain
            dtype/device; other dtypes promote to the default floating dtype.
        measurement_noise : Tensor or None
            Optional positive finite (T,J) isotropic measurement variances.
        process_noise : tuple[Tensor, Tensor] or None
            Optional nonnegative finite velocity/acceleration densities, each
            (T-1,J). Entry i drives interval i to i+1, including warmup.
        delta_time : float or None
            Positive seconds between frames; None uses default_delta_time.

        Returns
        -------
        Tensor
            Owned (T,J,3) output, preserving the first three observations.
            Noise tensors are converted to the observation dtype/device.
            Tensor value ranges are preconditions, not scanned at runtime.
        """
        return self._filter_sequence(
            measurements,
            None,
            measurement_noise,
            process_noise,
            smooth=False,
            delta_time=delta_time,
        )

    def filter_online_timestamps(
        self,
        measurements: Tensor,
        seconds: Tensor,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Filter using finite increasing (T,) acquisition seconds.

        Parameters
        ----------
        seconds : Tensor
            One native acquisition time per observation.
            Use float64 for large absolute timestamps to preserve intervals.
        measurements, measurement_noise, process_noise
            See filter_online for shapes, noise units and output ownership.

        Returns
        -------
        Tensor
            Causal (T,J,3) positions, with the first three observations unchanged.
        """
        return self._filter_sequence(
            measurements, seconds, measurement_noise, process_noise, smooth=False
        )


class PositionKalmanFilterRTS(PositionKalmanFilterBase):
    """Smooth an entire valid segment with constant-acceleration RTS.

    See Also
    --------
    PositionKalmanFilterBase : Parameters and continuous noise units.
    """

    def filter_offline_trajectory(
        self,
        measurements: Tensor,
        seconds: Tensor,
        observed: Tensor,
        *,
        initial_velocity_variance: float,
        initial_acceleration_variance: float,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
        max_prediction_age_s: float = 0.3,
        max_interpolation_span_s: float = 0.3,
        interpolation_noise: Tensor | None = None,
    ) -> "PositionEstimate":
        """Interpolate finite-variance pseudo observations, then apply KF and RTS.

        Parameters
        ----------
        measurements, seconds, observed
            (T,J,3) positions, float64 (T,) acquisition seconds and Boolean (T,)
            real-observation mask. Missing values are ignored, not zeroed.
        initial_velocity_variance, initial_acceleration_variance
            Positive first-observation derivative priors in unit²/s² and unit²/s⁴.
        measurement_noise, process_noise
            (T,J) real observation variances and two (T-1,J) incoming densities.
            None uses constructor defaults; dtype/device follow measurements.
        max_prediction_age_s
            Maximum terminal prediction age in seconds.
        max_interpolation_span_s, interpolation_noise
            Maximum real-endpoint span and optional (T,J) pseudo variances.
            None derives finite weights from endpoint R and integrated Q.

        Returns
        -------
        PositionEstimate
            Full timeline means, uncertainty and observation provenance.
        """
        return _position_trajectory(
            self,
            measurements,
            seconds,
            observed,
            initial_velocity_variance=initial_velocity_variance,
            initial_acceleration_variance=initial_acceleration_variance,
            measurement_noise=measurement_noise,
            process_noise=process_noise,
            max_prediction_age_s=max_prediction_age_s,
            max_interpolation_span_s=max_interpolation_span_s,
            interpolation_noise=interpolation_noise,
        )

    def filter_offline(
        self,
        measurements: Tensor,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
        delta_time: float | None = None,
    ) -> Tensor:
        """Use past and future observations while preserving the first two rows.

        Parameters
        ----------
        measurements, measurement_noise, process_noise, delta_time
            See PositionKalmanFilterKF.filter_online for shapes and noise units.

        Returns
        -------
        Tensor
            Owned (T,J,3) smoothed positions. Forward history uses O(T*J) storage.
            Inputs are not mutated and float32/float64 dtype/device are retained.
        """
        return self._filter_sequence(
            measurements,
            None,
            measurement_noise,
            process_noise,
            smooth=True,
            delta_time=delta_time,
        )

    def filter_offline_timestamps(
        self,
        measurements: Tensor,
        seconds: Tensor,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Smooth positions with distinct transitions at actual acquisition times.

        Parameters
        ----------
        measurements, measurement_noise, process_noise
            See PositionKalmanFilterKF.filter_online for shapes and noise units.
        seconds : Tensor
            Finite increasing (T,) acquisition seconds.

        Returns
        -------
        Tensor
            Owned (T,J,3) positions; first two rows pass through. Timestamp and
            uniform-interval entry points use the same forward/backward kernels.
        """
        return self._filter_sequence(
            measurements, seconds, measurement_noise, process_noise, smooth=True
        )


class PositionKalmanStream(PositionKalmanFilterBase):
    """Carry causal state between observations of a fixed set of tracks.

    Parameters
    ----------
    velocity_noise_density, acceleration_noise_density, measurement_noise,
    default_delta_time : float
        See PositionKalmanFilterBase. Each step uses actual elapsed seconds.
    backend : {"native", "torch"}, default="native"
        See PositionKalmanFilterBase.

    Attributes
    ----------
    state, covariance : Tensor
        (J,3,3) position/velocity/acceleration XYZ state and shared-axis covariance,
        available at observation three. Callers must not mutate these tensors.
    predicted_state, predicted_covariance, transition : Tensor
        Last prediction and transition, available at observation four.

    Notes
    -----
    Reset at coordinate frame or track identity changes. Once initialized,
    missing observations can advance the state with ``predict``.
    Inference uses O(J) storage; use no_grad externally if inputs carry gradients
    and an unbounded computation history is unwanted. Repeated exact intervals
    and scalar settings reuse F and Q; timestamps are never rounded.
    """

    def __init__(
        self,
        velocity_noise_density: float = 1e-3,
        acceleration_noise_density: float = 1e-3,
        measurement_noise: float = 1e-3,
        default_delta_time: float = 1.0,
        *,
        initial_velocity_variance: float | None = None,
        initial_acceleration_variance: float | None = None,
        max_prediction_age_s: float = 0.3,
        backend: Backend = "native",
    ) -> None:
        super().__init__(
            velocity_noise_density,
            acceleration_noise_density,
            measurement_noise,
            default_delta_time,
            backend=backend,
        )
        self.initial_velocity_variance = initial_velocity_variance
        self.initial_acceleration_variance = initial_acceleration_variance
        self.max_prediction_age_s = max_prediction_age_s
        self.reset()

    def reset(self) -> None:
        """Clear time, warmup observations and filter state for a new segment."""
        self._measurements: list[Tensor] = []
        self._variances: list[Tensor] = []
        self._processes: list[Tensor] = []
        self._densities: list[tuple[Tensor, Tensor]] = []
        self._intervals: list[float] = []
        self._seconds: float | None = None
        self._last_real_seconds: float | None = None
        self._last_step_seconds: float | None = None
        self.state = torch.empty(0)
        self.covariance = torch.empty(0)
        self.predicted_state = torch.empty(0)
        self.predicted_covariance = torch.empty(0)
        self.transition = torch.empty(0)
        self._identity = torch.empty(0)
        self._velocity_basis = torch.empty(0)
        self._acceleration_basis = torch.empty(0)
        self._process_covariance = torch.empty(0)
        self._model_key: tuple[float, float, float] | None = None

    def step(
        self,
        measurement: Tensor,
        seconds: float,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Consume one observation, including its uncertainty during warmup.

        Parameters
        ----------
        measurement : Tensor
            Float32/float64 (J,3) in one fixed frame; track order, dtype and device
            remain fixed until reset. Inputs are not mutated.
        seconds : float
            Finite strictly increasing acquisition time in seconds.
        measurement_noise : Tensor or None
            Positive finite scalar or (J,) variance in squared position units.
        process_noise : tuple[Tensor, Tensor] or None
            Nonnegative finite scalar or (J,) velocity/acceleration densities
            for the incoming interval; unused on the first observation.

        Returns
        -------
        Tensor
            Owned current (J,3) position. First three observations pass through.

        Side Effects
        ------------
        Advances the state using only current and preceding observations.
        """
        if measurement.ndim != 2 or measurement.shape[-1] != 3:
            raise ValueError("measurement must have shape (J,3)")
        if self._measurements and measurement.shape != self._measurements[0].shape:
            raise ValueError("track count must remain fixed until reset")
        if not math.isfinite(seconds):
            raise ValueError("seconds must be finite")
        noise = (
            measurement.new_tensor(self.measurement_noise)
            if measurement_noise is None
            else measurement_noise.to(measurement)
        )
        if noise.ndim != 0 and noise.shape != measurement.shape[:1]:
            raise ValueError("measurement_noise must be scalar or have shape (J,)")
        dt = (
            None
            if self._seconds is None
            else self._get_delta_time(seconds - self._seconds)
        )
        if self._backend == "native":
            if not self.state.numel():
                measured = operator("kalman_warm_measurement", measurement)(
                    measurement, False
                )
                measurements = [*self._measurements, measured]
                variances = [
                    *self._variances,
                    noise.expand(len(measurement)).clone(),
                ]
                intervals = self._intervals
                densities = self._densities
                if dt is not None:
                    velocity, acceleration = self._native_densities(
                        measurement, process_noise
                    )
                    intervals = [*intervals, dt]
                    densities = [
                        *densities,
                        (velocity.clone(), acceleration.clone()),
                    ]
                    transition = operator("kalman_ca_transition", measurement)(
                        measurement, dt
                    )
                else:
                    transition = self.transition
                if len(measurements) == 3:
                    self.state, self.covariance = native_kalman.bootstrap(
                        measurements, variances, densities, intervals, rotation=False
                    )
                self._measurements, self._variances = measurements, variances
                self._intervals, self._densities = intervals, densities
                self.transition = transition
                self._seconds = seconds
                return measured.clone()
            return self._native_propagate(measurement, seconds, noise, process_noise)
        if dt is not None:
            key = dt, self.velocity_noise_density, self.acceleration_noise_density
            if key != self._model_key:
                self.transition, self._velocity_basis, self._acceleration_basis = (
                    _build_constant_acceleration_model(measurement, dt)
                )
                self._process_covariance = _build_process_covariance(
                    measurement.new_tensor(self.velocity_noise_density),
                    measurement.new_tensor(self.acceleration_noise_density),
                    self._velocity_basis,
                    self._acceleration_basis,
                )
                self._model_key = key
            process = self._process_covariance
            if process_noise is not None:
                velocity, acceleration = process_noise
                for value in (velocity, acceleration):
                    if value.ndim != 0 and value.shape != measurement.shape[:1]:
                        raise ValueError(
                            "process_noise must be scalar or have shape (J,)"
                        )
                process = _build_process_covariance(
                    velocity.to(measurement),
                    acceleration.to(measurement),
                    self._velocity_basis,
                    self._acceleration_basis,
                )
        else:
            process = self._process_covariance
        self._seconds = seconds
        if not self.state.numel():
            self._measurements.append(measurement.clone())
            self._variances.append(noise.expand(measurement.shape[0]).clone())
            if dt is not None:
                self._intervals.append(dt)
                self._processes.append(process)
            if len(self._measurements) == 3:
                self.state, self.covariance = _initialize_variable_step(
                    torch.stack(self._measurements, dim=1),
                    self._intervals,
                    torch.stack(self._variances, dim=-1),
                    self._processes,
                )
                self._identity = torch.eye(
                    3, dtype=measurement.dtype, device=measurement.device
                )
            return measurement.clone()
        self.predicted_state, self.predicted_covariance = _predict(
            self.state, self.covariance, self.transition, process
        )
        self.state, self.covariance = _update(
            measurement,
            self.predicted_state,
            self.predicted_covariance,
            noise,
            self._identity,
        )
        return self.state[:, 0].clone()

    def _native_densities(
        self, reference: Tensor, process_noise: tuple[Tensor, Tensor] | None
    ) -> tuple[Tensor, Tensor]:
        velocity, acceleration = process_noise or (None, None)
        return (
            native_kalman.noise_options(
                reference, velocity, self.velocity_noise_density, "process_noise"
            ),
            native_kalman.noise_options(
                reference,
                acceleration,
                self.acceleration_noise_density,
                "process_noise",
            ),
        )

    def _native_propagate(
        self,
        measurement: Tensor | None,
        seconds: float,
        noise: Tensor | None,
        process_noise: tuple[Tensor, Tensor] | None,
    ) -> Tensor:
        dt = self._get_delta_time(seconds - cast(float, self._seconds))
        (
            self.state,
            self.covariance,
            self.predicted_state,
            self.predicted_covariance,
            self.transition,
        ) = operator("kalman_step", self.state)(
            self.state,
            self.covariance,
            measurement,
            noise,
            *self._native_densities(self.state, process_noise),
            dt,
            native_kalman.POSITION,
        )
        self._seconds = seconds
        return self.state[:, 0].clone()

    def predict(
        self, seconds: float, process_noise: tuple[Tensor, Tensor] | None = None
    ) -> Tensor:
        """Advance an initialized state without adding measurement information.

        Parameters
        ----------
        seconds : float
            Finite acquisition time later than the last update or prediction.
            The caller must have supplied three genuine observations first.

        Returns
        -------
        Tensor
            Owned (J,3) predicted position, retaining state dtype/device.

        Side Effects
        ------------
        Advances the state, covariance and clock; records the prediction for RTS.
        """
        if self._backend == "native":
            return self._native_propagate(None, seconds, None, process_noise)
        dt = self._get_delta_time(seconds - cast(float, self._seconds))
        transition, velocity, acceleration = _build_constant_acceleration_model(
            self.state, dt
        )
        qv, qa = (
            (
                self.state.new_tensor(self.velocity_noise_density),
                self.state.new_tensor(self.acceleration_noise_density),
            )
            if process_noise is None
            else tuple(value.to(self.state) for value in process_noise)
        )
        process = qv[..., None, None] * velocity + qa[..., None, None] * acceleration
        self.predicted_state, self.predicted_covariance = _predict(
            self.state, self.covariance, transition, process
        )
        self.state, self.covariance = self.predicted_state, self.predicted_covariance
        self.transition = transition
        self._model_key = None
        self._seconds = seconds
        return self.state[:, 0].clone()

    def initialize(
        self,
        measurement: Tensor,
        seconds: float,
        *,
        measurement_noise: Tensor | None,
        velocity_variance: float,
        acceleration_variance: float,
    ) -> Tensor:
        """Initialize a CA state from one genuine position and derivative priors.

        Parameters
        ----------
        measurement, seconds
            (J,3) floating positions and acquisition seconds in one fixed frame.
        measurement_noise
            Positive scalar or (J,) position variance; None uses the constructor.
        velocity_variance, acceleration_variance
            Positive derivative priors, in position-unit²/s² and /s⁴.

        Returns
        -------
        Tensor
            Owned initial (J,3) positions. The observation is consumed once.
        """
        self._validate_positive_scalar("velocity_variance", velocity_variance)
        self._validate_positive_scalar(
            "acceleration_variance", acceleration_variance
        )
        noise = (
            measurement.new_tensor(self.measurement_noise)
            if measurement_noise is None
            else measurement_noise.to(measurement)
        )
        if self._backend == "native":
            self.state, self.covariance = operator("kalman_initialize", measurement)(
                measurement, noise, velocity_variance, acceleration_variance, False
            )
            self._seconds = self._last_real_seconds = self._last_step_seconds = (
                seconds
            )
            return measurement.clone()
        self.state = torch.stack(
            (
                measurement,
                torch.zeros_like(measurement),
                torch.zeros_like(measurement),
            ),
            dim=1,
        )
        diagonal = torch.stack(
            (
                noise.expand(len(measurement)),
                measurement.new_full((len(measurement),), velocity_variance),
                measurement.new_full((len(measurement),), acceleration_variance),
            ),
            -1,
        )
        self.covariance = torch.diag_embed(diagonal)
        self._identity = torch.eye(3).to(measurement)
        self._seconds = self._last_real_seconds = self._last_step_seconds = seconds
        self._model_key = None
        return measurement.clone()

    def advance(
        self,
        measurement: Tensor | None,
        seconds: float,
        *,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
    ) -> "PositionEstimate | None":
        """Advance one causal time step, publishing bounded missing-frame predictions.

        Parameters
        ----------
        measurement : Tensor or None
            (J,3) real position, or None for no new observation. First-observation
            initialization requires both derivative priors in the constructor.
        seconds : float
            Finite acquisition seconds, increasing even across unavailable rows.
        measurement_noise, process_noise
            Scalar/(J,) observation variance and incoming continuous densities.
            Missing observations do not consume measurement_noise.

        Returns
        -------
        PositionEstimate or None
            Owned current estimate; None before initialization or after expiry.
            Every active missing step advances state, covariance and clock.
        """
        if (
            self.initial_velocity_variance is None
            or self.initial_acceleration_variance is None
        ):
            raise ValueError(
                "advance requires explicit initial derivative variances"
            )
        if not math.isfinite(seconds) or (
            self._last_step_seconds is not None
            and seconds <= self._last_step_seconds
        ):
            raise ValueError("seconds must be finite and strictly increasing")
        if (
            self._last_real_seconds is not None
            and seconds - self._last_real_seconds > self.max_prediction_age_s + 1e-10
        ):
            self.reset()
        self._last_step_seconds = seconds
        if measurement is None:
            if not self.state.numel():
                return None
            position = self.predict(seconds, process_noise)
            noise = position.new_full((len(position),), torch.nan)
            source = 3
        else:
            noise = (
                measurement.new_tensor(self.measurement_noise)
                if measurement_noise is None
                else measurement_noise.to(measurement)
            ).expand(len(measurement))
            if not torch.isfinite(noise).all() or not (noise > 0).all():
                raise ValueError("observation variances must be finite and positive")
            if not self.state.numel():
                position = self.initialize(
                    measurement,
                    seconds,
                    measurement_noise=noise,
                    velocity_variance=self.initial_velocity_variance,
                    acceleration_variance=self.initial_acceleration_variance,
                )
            else:
                position = self.step(measurement, seconds, noise, process_noise)
            self._last_real_seconds = seconds
            source = 1
        return PositionEstimate(
            position,
            self.covariance[:, 0, 0].clone(),
            torch.tensor(True, device=position.device),
            torch.tensor(source, device=position.device),
            noise.clone(),
            torch.full((2,), -1, device=position.device, dtype=torch.long),
            False,
        )


@dataclass(frozen=True)
class PositionEstimate:
    """Positions with uncertainty and observation provenance on a full timeline.

    Attributes
    ----------
    position, variance : Tensor
        (J,3)/(J,) or (T,J,3)/(T,J), input dtype/device; variance is position-unit².
        Gaussian averaging uses NaN variance to indicate unavailable uncertainty.
    valid, source : Tensor
        Scalar or (T,) bool/integer. Sources: 0 absent, 1 real, 2 interpolated,
        3 predicted. Unavailable values are NaN, never usable neutral positions.
    measurement_variance, interpolation_endpoints : Tensor
        Consumed R, NaN for predictions; (...,2) endpoint row indices or -1.
    smoothed : bool
        Whether offline smoothing was applied (RTS or symmetric Gaussian).
    """

    position: Tensor
    variance: Tensor
    valid: Tensor
    source: Tensor
    measurement_variance: Tensor
    interpolation_endpoints: Tensor
    smoothed: bool


def _position_trajectory(
    filt,
    measurements,
    seconds,
    observed,
    *,
    initial_velocity_variance,
    initial_acceleration_variance,
    measurement_noise,
    process_noise,
    max_prediction_age_s,
    max_interpolation_span_s=None,
    interpolation_noise=None,
):
    if filt._backend == "native":
        position, variance, source, noise, endpoints = operator(
            "kalman_trajectory", measurements
        )(
            measurements,
            seconds,
            observed,
            measurement_noise,
            *(process_noise or (None, None)),
            interpolation_noise,
            filt.measurement_noise,
            filt.velocity_noise_density,
            filt.acceleration_noise_density,
            initial_velocity_variance,
            initial_acceleration_variance,
            max_prediction_age_s,
            max_interpolation_span_s,
            False,
        )
        return PositionEstimate(
            position,
            variance,
            source > 0,
            source,
            noise,
            endpoints,
            max_interpolation_span_s is not None,
        )
    observed = observed.to(device=measurements.device)
    seconds = seconds.to(device=measurements.device)
    noise, densities = _trajectory_noise(
        measurements,
        seconds,
        observed,
        measurement_noise,
        process_noise,
        (
            filt.velocity_noise_density,
            filt.acceleration_noise_density,
            filt.measurement_noise,
        ),
    )
    plan = _plan_observation_gaps(
        seconds,
        observed,
        0 if max_interpolation_span_s is None else max_interpolation_span_s,
        max_prediction_age_s,
    )
    smooth = max_interpolation_span_s is not None
    values = measurements.clone()
    if smooth:
        rows = torch.where(plan.source == 2)[0]
        u = plan.fraction[rows].to(measurements)[:, None, None]
        values[rows] = (1 - u) * measurements[plan.left[rows]] + u * measurements[
            plan.right[rows]
        ]
        noise = _interpolation_variance(
            noise,
            seconds,
            plan,
            densities,
            None
            if interpolation_noise is None
            else interpolation_noise.to(measurements),
        )
    stream = PositionKalmanStream(
        filt.velocity_noise_density,
        filt.acceleration_noise_density,
        filt.measurement_noise,
        initial_velocity_variance=initial_velocity_variance,
        initial_acceleration_variance=initial_acceleration_variance,
        max_prediction_age_s=max_prediction_age_s,
        backend="torch",
    )
    position = torch.full_like(measurements, torch.nan)
    variance = torch.full_like(noise, torch.nan)
    used_noise = torch.full_like(noise, torch.nan)
    source = torch.zeros(len(values), dtype=torch.long, device=measurements.device)
    endpoints = (
        torch.stack((plan.left, plan.right), -1)
        if smooth
        else torch.full(
            (len(values), 2), -1, dtype=torch.long, device=measurements.device
        )
    )
    history = []
    predictions = []
    active_run = -1

    def finish_run():
        if not history:
            return
        _, state, covariance = history[-1]
        for k in range(len(history) - 2, -1, -1):
            row, filtered, posterior = history[k]
            predicted, prior, transition = predictions[k]
            state, covariance = _smooth(
                filtered, posterior, predicted, prior, state, covariance, transition
            )
            position[row] = state[:, 0]
            variance[row] = covariance[:, 0, 0]
        history.clear()
        predictions.clear()

    for t, time in enumerate(seconds.tolist()):
        incoming = None if t == 0 else (densities[0][t - 1], densities[1][t - 1])
        if not smooth:
            result = stream.advance(
                values[t] if observed[t] else None,
                time,
                measurement_noise=noise[t] if observed[t] else None,
                process_noise=incoming,
            )
            if result is not None:
                position[t], variance[t], source[t], used_noise[t] = (
                    result.position,
                    result.variance,
                    result.source,
                    result.measurement_variance,
                )
            continue
        run = int(plan.run_ids[t])
        if run != active_run:
            finish_run()
            stream.reset()
            active_run = run
        if run < 0:
            continue
        initialized = bool(stream.state.numel())
        kind = int(plan.source[t])
        if not initialized:
            position[t] = stream.initialize(
                values[t],
                time,
                measurement_noise=noise[t],
                velocity_variance=initial_velocity_variance,
                acceleration_variance=initial_acceleration_variance,
            )
        elif kind == 3:
            position[t] = stream.predict(time, incoming)
        else:
            position[t] = stream.step(values[t], time, noise[t], incoming)
        variance[t] = stream.covariance[:, 0, 0]
        source[t] = kind
        if kind != 3:
            used_noise[t] = noise[t]
        history.append((t, stream.state, stream.covariance))
        if initialized:
            predictions.append(
                (
                    stream.predicted_state,
                    stream.predicted_covariance,
                    stream.transition,
                )
            )
    if smooth:
        finish_run()
    return PositionEstimate(
        position, variance, source > 0, source, used_noise, endpoints, smooth
    )
