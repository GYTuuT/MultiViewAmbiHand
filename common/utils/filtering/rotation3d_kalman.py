"""SO(3) UKF/URTS and legacy error-state EKF/RTS for independent rotation tracks.

Rotations are unit wxyz quaternions. Left errors satisfy
``R_true = Exp(delta_theta) @ R_est``; angular velocity and acceleration are
expressed in the output frame of each rotation. All tangent vectors use full
angles in radians, unlike quaternion logarithms which use half angles.

Inputs keep fixed track identities and coordinate conventions. New trajectory
methods accept observation masks and fill bounded gaps; callers still split
identity or reference changes. Legacy EKF methods require complete segments. For MANO, the root can be in
a fixed reference frame while the remaining joints retain parent-local poses.
The filter does not convert between these representations or enforce joint limits.

The continuous constant-angular-acceleration model uses a fourth-order Magnus
increment and its exact discrete Jacobian. Positive Gauss quadrature integrates
continuous driving noise. Noncommuting motion is accurate to the discretization
order, not exact for arbitrarily long intervals. Relative
rotations use the principal logarithm: increments exceeding pi cannot be
unwrapped from orientation observations alone. EKF/RTS are local Gaussian
approximations, not globally optimal estimators on SO(3).

Example::

    stream = RotationKalmanStream()
    current = stream.step(pose_wxyz, seconds=0.0)  # (J, 4)
    stream.reset()  # before starting another continuous segment
    smooth = RotationKalmanFilterRTS().filter_offline_timestamps(poses, times)

The sequence layout is (T,J,4), timestamps are acquisition seconds, and runtime
tensors retain float32/float64 observation dtype/device. Inputs must be finite,
nonzero normalizable quaternions. Measurement variances are finite and positive;
continuous process noise densities are finite and nonnegative.
Tensor values are caller preconditions; no invalid-to-identity repair is applied.
Legacy EKF online outputs for the first three observations preserve rotations;
legacy RTS preserves the first two. UKF/URTS initialize from the first real
observation with explicit derivative priors. Online gaps propagate inertia;
offline gaps use SLERP pseudo observations followed by UKF and unscented RTS.

For repeated fixed-length sequences, compile a bound ``filter_online`` or
``filter_offline`` method outside the constructor with
``torch.compile(method, fullgraph=True, dynamic=False)`` and reuse the callable.
Warm it up before timing; first-call compilation can outweigh thousands of
short calls. Timestamp-list conversion and streaming time/state management
remain eager. ``tests/common/utils/filtering/benchmark_kalman_compile.py`` measures
first-call cost, warmed speed, and numerical agreement on CPU or CUDA.
"""

import math
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

from ._kalman import _bootstrap_covariance, _solve_spd, _symmetrize
from ._so3 import _normalize, _rotation_difference, _rotation_exp
from ._timeline import (
    _plan_observation_gaps,
    _interpolation_variance,
    _trajectory_noise,
)
from .native import Backend, operator, select_backend
from .native import kalman_ops as native_kalman
from ..geometry.quaternion_ops import QuaternionOperations, quaternion_raw_multiply
from ..geometry.rotation_conversions import quaternion_to_matrix

__all__ = [
    "RotationKalmanFilterBase",
    "RotationKalmanFilterEKF",
    "RotationKalmanFilterRTS",
    "RotationKalmanStream",
    "RotationEstimate",
    "RotationUKFStream",
    "RotationKalmanFilterUKF",
    "RotationKalmanFilterURTS",
]

_OPERATIONS = QuaternionOperations()


def _compose(state: Tensor, error: Tensor) -> Tensor:
    q = quaternion_raw_multiply(_rotation_exp(error[..., :3]), state[..., :4])
    return torch.cat((_normalize(q), state[..., 4:] + error[..., 3:]), dim=-1)


def _difference(target: Tensor, reference: Tensor) -> Tensor:
    return torch.cat(
        (
            _rotation_difference(target[..., :4], reference[..., :4]),
            target[..., 4:] - reference[..., 4:],
        ),
        dim=-1,
    )


def _transport_covariance(
    covariance: Tensor, phi: Tensor, *, inverse: bool = False
) -> Tensor:
    """Map covariance after recentering, or back to a reference Log chart."""
    jacobian = (
        _OPERATIONS.left_jacobian_inverse(phi)
        if inverse
        else _OPERATIONS.left_jacobian(phi)
    )
    # diag(J,I6) changes only the orientation rows and columns, including
    # cross-covariances; the derivative block stays in its original frame.
    rows = torch.cat(
        (jacobian @ covariance[..., :3, :], covariance[..., 3:, :]), dim=-2
    )
    return torch.cat(
        (rows[..., :, :3] @ jacobian.transpose(-2, -1), rows[..., :, 3:]), dim=-1
    )


def _magnus_increment(
    velocity: Tensor, acceleration: Tensor, dt: float | Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Fourth-order continuous CA increment and its exact discrete derivatives."""
    identity = torch.eye(3, dtype=velocity.dtype, device=velocity.device)
    phi = (
        velocity * dt
        + acceleration * (dt**2 / 2)
        - torch.linalg.cross(velocity, acceleration, dim=-1) * (dt**3 / 12)
    )
    # Scalar dt or (...,1); derivative matrices require one extra trailing axis.
    h = dt[..., None] if isinstance(dt, Tensor) else dt
    velocity_jacobian = h * identity + h**3 / 12 * _OPERATIONS._skew_symmetric(
        acceleration
    )
    acceleration_jacobian = (
        h** 2 / 2 * identity - h** 3 / 12 * _OPERATIONS._skew_symmetric(velocity)
    )
    return phi, velocity_jacobian, acceleration_jacobian


def _transition(
    velocity: Tensor, acceleration: Tensor, dt: float | Tensor
) -> tuple[Tensor, Tensor]:
    phi, velocity_jacobian, acceleration_jacobian = _magnus_increment(
        velocity, acceleration, dt
    )
    increment = _rotation_exp(phi)
    jacobian = _OPERATIONS.left_jacobian(phi)
    identity = torch.eye(3, dtype=velocity.dtype, device=velocity.device).expand_as(
        jacobian
    )
    zeros = torch.zeros_like(identity)
    h = dt[..., None] if isinstance(dt, Tensor) else dt
    transition = torch.cat(
        (
            torch.cat(
                (
                    quaternion_to_matrix(increment),
                    jacobian @ velocity_jacobian,
                    jacobian @ acceleration_jacobian,
                ),
                -1,
            ),
            torch.cat((zeros, identity, h * identity), -1),
            torch.cat((zeros, zeros, identity), -1),
        ),
        -2,
    )
    return increment, transition


def _process_covariance(
    velocity: Tensor,
    acceleration: Tensor,
    dt: float,
    velocity_noise: Tensor,
    acceleration_noise: Tensor,
) -> Tensor:
    """Positive three-point Gauss integration of continuous driving noise.

    A disturbance at s propagates over h-s via the same Magnus variational map.
    Positive weights preserve PSD without a covariance floor. In the zero-motion
    limit the quadrature integrates the position CA covariance exactly.
    """
    nodes = velocity.new_tensor(
        [(1 - math.sqrt(3 / 5)) / 2, 0.5, (1 + math.sqrt(3 / 5)) / 2]
    )
    times = (dt * nodes)[..., None]
    weights = velocity.new_tensor([5 / 18, 4 / 9, 5 / 18]) * dt
    _, suffix = _transition(
        velocity[..., None, :] + acceleration[..., None, :] * times,
        acceleration[..., None, :],
        dt - times,
    )
    velocity_map, acceleration_map = suffix[..., :, 3:6], suffix[..., :, 6:]
    covariance = velocity_noise[..., None, None, None] * (
        velocity_map @ velocity_map.transpose(-2, -1)
    ) + acceleration_noise[..., None, None, None] * (
        acceleration_map @ acceleration_map.transpose(-2, -1)
    )
    return (weights[..., None, None] * covariance).sum(dim=-3)


def _initialize(
    measurements: list[Tensor],
    intervals: list[float],
    measurement_variances: list[Tensor],
    process_densities: list[tuple[Tensor, Tensor]],
) -> tuple[Tensor, Tensor]:
    """Fit the two Magnus increments and propagate warmup errors locally.

    Three Newton steps solve for endpoint omega and alpha in the principal-log
    neighborhood. The derivative is obtained by implicit differentiation of the
    fitted increments. The warmup trajectory and both process integrals use the
    same fourth-order motion approximation as subsequent predictions.
    """
    h0, h1 = intervals
    u = _rotation_difference(measurements[1], measurements[0])
    v = _rotation_difference(measurements[2], measurements[1])
    acceleration = 2 * (v / h1 - u / h0) / (h0 + h1)
    velocity = v / h1 + h1 / 2 * acceleration
    identity = torch.eye(3, dtype=u.dtype, device=u.device).expand(
        *u.shape[:-1], 3, 3
    )
    zeros = torch.zeros_like(identity)
    duration = h0 + h1
    scales = u.new_tensor([1, 1, 1, 1 / duration, 1 / duration, 1 / duration])

    def equations(omega: Tensor, alpha: Tensor) -> tuple[Tensor, Tensor]:
        cross = torch.linalg.cross(omega, alpha, dim=-1)
        values = torch.cat(
            (
                omega - (h1 + h0 / 2) * alpha - h0 * h0 / 12 * cross,
                omega - h1 / 2 * alpha - h1 * h1 / 12 * cross,
            ),
            -1,
        )
        skew_alpha = _OPERATIONS._skew_symmetric(alpha)
        skew_omega = _OPERATIONS._skew_symmetric(omega)
        derivative = torch.cat(
            (
                torch.cat(
                    (
                        identity + h0 * h0 / 12 * skew_alpha,
                        -(h1 + h0 / 2) * identity - h0 * h0 / 12 * skew_omega,
                    ),
                    -1,
                ),
                torch.cat(
                    (
                        identity + h1 * h1 / 12 * skew_alpha,
                        -h1 / 2 * identity - h1 * h1 / 12 * skew_omega,
                    ),
                    -1,
                ),
            ),
            -2,
        )
        return values, derivative

    observed = torch.cat((u / h0, v / h1), -1)
    for _ in range(3):
        fitted, derivative = equations(velocity, acceleration)
        correction = scales * torch.linalg.solve(
            derivative * scales, (observed - fitted)[..., None]
        ).squeeze(-1)
        velocity = velocity + correction[..., :3]
        acceleration = acceleration + correction[..., 3:]
    _, derivative = equations(velocity, acceleration)
    ju = _OPERATIONS.left_jacobian_inverse(u) / h0
    jv = _OPERATIONS.left_jacobian_inverse(v) / h1
    observed_jacobian = torch.cat(
        (
            torch.cat((-ju @ quaternion_to_matrix(_rotation_exp(u)), ju, zeros), -1),
            torch.cat((zeros, -jv @ quaternion_to_matrix(_rotation_exp(v)), jv), -1),
        ),
        -2,
    )
    derivative_jacobian = scales[..., :, None] * torch.linalg.solve(
        derivative * scales, observed_jacobian
    )
    jacobian = torch.cat(
        (torch.cat((zeros, zeros, identity), -1), derivative_jacobian), -2
    )
    variances = torch.stack(measurement_variances, -1).repeat_interleave(3, -1)
    _, last_transition = _transition(velocity - h1 * acceleration, acceleration, h1)
    first_process = _process_covariance(
        velocity - duration * acceleration, acceleration, h0, *process_densities[0]
    )
    second_process = _process_covariance(
        velocity - h1 * acceleration, acceleration, h1, *process_densities[1]
    )
    covariance = _bootstrap_covariance(
        jacobian, variances, last_transition, first_process, second_process
    )
    return torch.cat((measurements[2], velocity, acceleration), -1), covariance


def _predict(
    state: Tensor,
    covariance: Tensor,
    dt: float,
    velocity_noise: Tensor,
    acceleration_noise: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    increment, transition = _transition(state[..., 4:7], state[..., 7:], dt)
    predicted = torch.cat(
        (
            _normalize(quaternion_raw_multiply(increment, state[..., :4])),
            state[..., 4:7] + state[..., 7:] * dt,
            state[..., 7:],
        ),
        -1,
    )
    process = _process_covariance(
        state[..., 4:7], state[..., 7:], dt, velocity_noise, acceleration_noise
    )
    return (
        predicted,
        _symmetrize(
            transition @ covariance @ transition.transpose(-2, -1) + process
        ),
        transition,
    )


def _update(
    measurement: Tensor,
    predicted: Tensor,
    covariance: Tensor,
    noise: Tensor,
    identity: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    residual = _rotation_difference(measurement, predicted[..., :4])
    if identity is None:
        identity = torch.eye(9, device=predicted.device, dtype=predicted.dtype)
    measurement_covariance = noise[..., None, None] * identity[:3, :3]
    innovation = covariance[..., :3, :3] + measurement_covariance
    gain = _solve_spd(innovation, covariance[..., :3, :]).transpose(-2, -1)
    correction = (gain @ residual[..., None]).squeeze(-1)
    factor = identity.expand_as(covariance).clone()
    factor[..., :, :3] -= gain
    posterior_covariance = factor @ covariance @ factor.transpose(
        -2, -1
    ) + gain @ measurement_covariance @ gain.transpose(-2, -1)
    return _compose(predicted, correction), _symmetrize(
        _transport_covariance(posterior_covariance, correction[..., :3])
    )


def _smooth(
    filtered: Tensor,
    covariance: Tensor,
    predicted: Tensor,
    predicted_covariance: Tensor,
    transition: Tensor,
    next_state: Tensor,
    next_covariance: Tensor,
) -> tuple[Tensor, Tensor]:
    gain = _solve_spd(predicted_covariance, transition @ covariance).transpose(
        -2, -1
    )
    delta = _difference(next_state, predicted)
    next_in_prediction = _transport_covariance(
        next_covariance, delta[..., :3], inverse=True
    )
    correction = (gain @ delta[..., None]).squeeze(-1)
    smoothed_covariance = covariance + gain @ (
        next_in_prediction - predicted_covariance
    ) @ gain.transpose(-2, -1)
    return _compose(filtered, correction), _symmetrize(
        _transport_covariance(smoothed_covariance, correction[..., :3])
    )


def _positive_time(value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError("time intervals must be finite and positive")
    return value


def _stream_noise(
    reference: Tensor, value: Tensor | None, default: Tensor
) -> Tensor:
    if value is None:
        return default
    if value.ndim != 0 and value.shape != reference.shape[:1]:
        raise ValueError("stream noise must be scalar or have shape (J,)")
    return value.to(reference)


class RotationKalmanFilterBase:
    """Configure independent constant-angular-acceleration rotation tracks.

    Parameters
    ----------
    angular_velocity_noise_density, angular_acceleration_noise_density : float
        Finite nonnegative continuous driving densities, default 1e-3, in
        rad^2/s^3 and rad^2/s^5. These replace the old per-step process variances.
    measurement_noise : float
        Positive finite isotropic full-angle observation variance in rad^2,
        default 1e-3. Quality-to-variance conversion belongs to callers.
    default_delta_time : float
        Positive sampling interval in seconds, default 1.0.
    backend : {"native", "torch"}, default="native"
        Use lazily built C++/CUDA operators or the PyTorch reference.

    Notes
    -----
    Scalar settings are writable attributes. Tensors retain observation device
    and dtype. Defaults are starting values, not calibrated hand-pose noise.
    Initial covariance propagates all warmup observation and process noise;
    initial_covariance and epsilon have been removed. The initializer fits two
    principal-log Magnus increments by three Newton steps, a local solve for
    short angular increments. No global rotation-unwrapping guarantee is made.
    For intervals too long for fourth-order convergence, callers should use a
    finer acquisition/model integration grid; adaptive integration is not used.
    """

    def __init__(
        self,
        angular_velocity_noise_density: float = 1e-3,
        angular_acceleration_noise_density: float = 1e-3,
        measurement_noise: float = 1e-3,
        default_delta_time: float = 1.0,
        *,
        backend: Backend = "native",
    ) -> None:
        self._backend = select_backend(backend)
        for name, value in (
            ("angular_velocity_noise_density", angular_velocity_noise_density),
            (
                "angular_acceleration_noise_density",
                angular_acceleration_noise_density,
            ),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(measurement_noise) or measurement_noise <= 0:
            raise ValueError("measurement_noise must be finite and positive")
        self.angular_velocity_noise_density = float(angular_velocity_noise_density)
        self.angular_acceleration_noise_density = float(
            angular_acceleration_noise_density
        )
        self.measurement_noise = float(measurement_noise)
        self.default_delta_time = _positive_time(float(default_delta_time))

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
            dt = (
                self.default_delta_time
                if delta_time is None
                else _positive_time(float(delta_time))
            )
            return native_kalman.legacy(
                measurements,
                seconds,
                None,
                measurement_noise,
                process_noise,
                self.measurement_noise,
                self.angular_velocity_noise_density,
                self.angular_acceleration_noise_density,
                dt,
                smooth=smooth,
                rotation=True,
            )[0]
        times = (
            self._uniform_times(len(measurements), delta_time)
            if seconds is None
            else self._timestamps(seconds)
        )
        if measurements.ndim != 3 or measurements.shape[-1] != 4:
            raise ValueError("measurements must have shape (T,J,4)")
        if len(times) != len(measurements):
            raise ValueError("timestamps must have one value per observation")
        if measurement_noise is not None:
            if measurement_noise.shape != measurements.shape[:2]:
                raise ValueError("measurement_noise must have shape (T,J)")
            measurement_noise = measurement_noise.to(measurements)
        if process_noise is not None:
            velocity_noise, acceleration_noise = process_noise
            for noise in (velocity_noise, acceleration_noise):
                if noise.shape != (
                    max(len(measurements) - 1, 0),
                    measurements.shape[1],
                ):
                    raise ValueError("process_noise tensors must have shape (T-1,J)")
            process_noise = (
                velocity_noise.to(measurements),
                acceleration_noise.to(measurements),
            )
        stream = RotationKalmanStream(
            self.angular_velocity_noise_density,
            self.angular_acceleration_noise_density,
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
        if smooth and states:
            state, covariance = states[-1], covariances[-1]
            for index in range(len(states) - 2, -1, -1):
                predicted, predicted_covariance, transition = predictions[index]
                state, covariance = _smooth(
                    states[index],
                    covariances[index],
                    predicted,
                    predicted_covariance,
                    transition,
                    state,
                    covariance,
                )
                outputs[index + 2] = state[..., :4].clone()
        return torch.stack(outputs) if outputs else measurements.clone()

    def _uniform_times(self, count: int, delta_time: float | None) -> list[float]:
        dt = (
            self.default_delta_time
            if delta_time is None
            else _positive_time(float(delta_time))
        )
        return [index * dt for index in range(count)]

    @staticmethod
    def _timestamps(seconds: Tensor) -> list[float]:
        if seconds.ndim != 1:
            raise ValueError("seconds must have shape (T,)")
        return seconds.tolist()


class RotationKalmanFilterEKF(RotationKalmanFilterBase):
    """Filter (T,J,4) observations causally with a fresh state on each call."""

    def filter_online(
        self,
        measurements: Tensor,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
        delta_time: float | None = None,
    ) -> Tensor:
        """Return causal unit quaternions using a constant interval in seconds.

        ``measurements`` is float32/float64 (T,J,4) wxyz in fixed per-track
        frames. Optional measurement variances are (T,J); process densities
        are a pair of (T-1,J) tensors in velocity/acceleration order. Their
        units match the constructor. The first three rotations pass through.
        Output retains dtype/device, owns storage and does not mutate inputs.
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
        """Filter with finite increasing (T,) acquisition seconds.

        All other contracts match ``filter_online``. Use float64 timestamps
        when large absolute times would lose interval precision in float32.
        CUDA clocks are transferred as one tensor for timeline planning.
        """
        return self._filter_sequence(
            measurements, seconds, measurement_noise, process_noise, smooth=False
        )


class RotationKalmanFilterRTS(RotationKalmanFilterBase):
    """Smooth (T,J,4) observations using past and future data within one segment."""

    def filter_offline(
        self,
        measurements: Tensor,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
        delta_time: float | None = None,
    ) -> Tensor:
        """Return manifold RTS poses, preserving the first two input rotations.

        Input/noise shapes, units and ownership match
        ``RotationKalmanFilterEKF.filter_online``. Forward states, covariances
        and transitions use O(T*J) storage; the backward pass may revise every
        initialized state except the final state, which equals the EKF result.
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
        """Smooth using finite increasing (T,) acquisition seconds.

        Pose/noise contracts match ``filter_offline``. Timestamp precision and
        host transfer follow ``RotationKalmanFilterEKF.filter_online_timestamps``.
        """
        return self._filter_sequence(
            measurements, seconds, measurement_noise, process_noise, smooth=True
        )


class RotationKalmanStream(RotationKalmanFilterBase):
    """Advance an EKF without revising committed outputs.

    Stored inference state uses O(J) memory. Callers using tensors that require
    gradients should use their own no-grad context for bounded-memory inference;
    this class does not detach inputs or truncate an autograd history.

    Constructor parameters match ``RotationKalmanFilterBase``. ``state`` is
    (J,10) [q,omega,alpha]; ``covariance`` is (J,9,9) in left full-angle error
    coordinates. They become available at observation three. The last
    ``predicted_state``, ``predicted_covariance`` and ``transition`` become
    available at observation four. These tensors are read-only to callers.
    """

    def __init__(
        self,
        angular_velocity_noise_density: float = 1e-3,
        angular_acceleration_noise_density: float = 1e-3,
        measurement_noise: float = 1e-3,
        default_delta_time: float = 1.0,
        *,
        backend: Backend = "native",
    ) -> None:
        super().__init__(
            angular_velocity_noise_density,
            angular_acceleration_noise_density,
            measurement_noise,
            default_delta_time,
            backend=backend,
        )
        self.reset()

    def reset(self) -> None:
        """Discard time, warmup observations and state before another segment."""
        self._measurements: list[Tensor] = []
        self._intervals: list[float] = []
        self._variances: list[Tensor] = []
        self._densities: list[tuple[Tensor, Tensor]] = []
        self._seconds: float | None = None
        self.state = torch.empty(0)
        self.covariance = torch.empty(0)
        self.predicted_state = torch.empty(0)
        self.predicted_covariance = torch.empty(0)
        self.transition = torch.empty(0)
        self._identity = torch.empty(0)
        self._velocity_noise = torch.empty(0)
        self._acceleration_noise = torch.empty(0)
        self._measurement_noise = torch.empty(0)
        self._noise_values: tuple[float, float, float] | None = None

    def step(
        self,
        measurement: Tensor,
        seconds: float,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Consume one (J,4) wxyz observation at its acquisition time.

        The float32/float64 track order, dtype and device stay fixed until
        reset. Seconds must be finite and strictly increase. Optional noise
        tensors are scalar or (J,); process noise is a velocity/acceleration
        pair for the incoming interval. Noise units match the constructor.
        Warmup noise contributes to covariance initialized at observation three.
        Returns an owned unit-quaternion tensor, preserving dtype/device, and
        advances stream state without mutating measurements or prior outputs.
        """
        if measurement.ndim != 2 or measurement.shape[-1] != 4:
            raise ValueError("measurement must have shape (J,4)")
        if self._measurements and measurement.shape != self._measurements[0].shape:
            raise ValueError("track count must remain fixed until reset")
        if not math.isfinite(seconds):
            raise ValueError("seconds must be finite")
        dt = (
            0.0 if self._seconds is None else _positive_time(seconds - self._seconds)
        )
        if self._backend == "native":
            velocity, acceleration = process_noise or (None, None)
            densities = (
                native_kalman.noise_options(
                    measurement,
                    velocity,
                    self.angular_velocity_noise_density,
                    "process_noise",
                ),
                native_kalman.noise_options(
                    measurement,
                    acceleration,
                    self.angular_acceleration_noise_density,
                    "process_noise",
                ),
            )
            noise = native_kalman.noise_options(
                measurement,
                measurement_noise,
                self.measurement_noise,
                "measurement_noise",
            )
            if len(self._measurements) < 3:
                measured = operator("kalman_warm_measurement", measurement)(
                    measurement, True
                )
                measurements = [*self._measurements, measured]
                variances = [*self._variances, noise.expand(len(measured)).clone()]
                intervals = self._intervals
                history = self._densities
                if self._seconds is not None:
                    intervals = [*intervals, dt]
                    history = [
                        *history,
                        (densities[0].clone(), densities[1].clone()),
                    ]
                if len(measurements) == 3:
                    self.state, self.covariance = native_kalman.bootstrap(
                        measurements, variances, history, intervals, rotation=True
                    )
                self._measurements, self._variances = measurements, variances
                self._intervals, self._densities = intervals, history
                self._seconds = seconds
                return measured.clone()
            (
                self.state,
                self.covariance,
                self.predicted_state,
                self.predicted_covariance,
                self.transition,
            ) = operator("kalman_step", measurement)(
                self.state,
                self.covariance,
                measurement,
                noise,
                *densities,
                dt,
                native_kalman.EKF,
            )
            self._seconds = seconds
            return self.state[..., :4].clone()
        measured = _normalize(measurement)
        noise_values = (
            self.angular_velocity_noise_density,
            self.angular_acceleration_noise_density,
            self.measurement_noise,
        )
        if noise_values != self._noise_values:
            self._velocity_noise = measured.new_tensor(noise_values[0])
            self._acceleration_noise = measured.new_tensor(noise_values[1])
            self._measurement_noise = measured.new_tensor(noise_values[2])
            self._noise_values = noise_values
        velocity, acceleration = (
            (None, None) if process_noise is None else process_noise
        )
        velocity_noise = _stream_noise(measured, velocity, self._velocity_noise)
        acceleration_noise = _stream_noise(
            measured, acceleration, self._acceleration_noise
        )
        noise = _stream_noise(measured, measurement_noise, self._measurement_noise)
        if len(self._measurements) < 3:
            self._measurements.append(measured)
            self._variances.append(noise.expand(measured.shape[0]).clone())
            if self._seconds is not None:
                self._intervals.append(dt)
                self._densities.append(
                    (velocity_noise.clone(), acceleration_noise.clone())
                )
            if len(self._measurements) == 3:
                self.state, self.covariance = _initialize(
                    self._measurements,
                    self._intervals,
                    self._variances,
                    self._densities,
                )
                self._identity = torch.eye(
                    9, dtype=measured.dtype, device=measured.device
                )
            self._seconds = seconds
            return measured.clone()
        predicted, predicted_covariance, transition = _predict(
            self.state, self.covariance, dt, velocity_noise, acceleration_noise
        )
        state, covariance = _update(
            measured, predicted, predicted_covariance, noise, self._identity
        )
        self.state, self.covariance = state, covariance
        self.predicted_state, self.predicted_covariance, self.transition = (
            predicted,
            predicted_covariance,
            transition,
        )
        self._seconds = seconds
        return state[..., :4].clone()


@dataclass(frozen=True)
class RotationEstimate:
    """SO(3) estimates and observation provenance, without exposing filter state.

    Attributes
    ----------
    quaternion, covariance : Tensor
        (J,4)/(J,3,3) or (T,J,4)/(T,J,3,3), wxyz and full-angle rad².
        Gaussian averaging reuses this result with covariance NaN (unavailable).
    valid, source : Tensor
        Scalar or (T,). Sources 0 absent, 1 real, 2 interpolated, 3 predicted.
    measurement_variance, interpolation_endpoints : Tensor
        Actual (J,)/(T,J) R, NaN for no measurement; (...,2) input row indices
        or -1. Values preserve input dtype/device and unavailable rows are NaN.
        Gaussian averaging also marks real-row R as NaN (not used).
    smoothed : bool
        Whether offline smoothing was applied (URTS or symmetric Gaussian).
    """

    quaternion: Tensor
    covariance: Tensor
    valid: Tensor
    source: Tensor
    measurement_variance: Tensor
    interpolation_endpoints: Tensor
    smoothed: bool


def _sigma_points(state, covariance):
    # alpha=1, beta=2, kappa=0: all covariance weights are nonnegative.
    offsets = math.sqrt(9) * torch.linalg.cholesky(covariance).transpose(-1, -2)
    errors = torch.cat((torch.zeros_like(offsets[:, :1]), offsets, -offsets), 1)
    weights = state.new_full((19,), 1 / 18)
    weights[0] = 0
    covariance_weights = weights.clone()
    covariance_weights[0] = 2
    return _compose(state[:, None], errors), errors, weights, covariance_weights


def _propagate_state(state, dt):
    phi, _, _ = _magnus_increment(state[..., 4:7], state[..., 7:], dt)
    return torch.cat(
        (
            _normalize(quaternion_raw_multiply(_rotation_exp(phi), state[..., :4])),
            state[..., 4:7] + dt * state[..., 7:],
            state[..., 7:],
        ),
        -1,
    )


def _mean_state(points, weights):
    rotation = points[:, 0, :4]
    tolerance = 1e-10 if points.dtype == torch.float64 else 2e-6
    for _ in range(50):
        residual = _rotation_difference(points[..., :4], rotation[:, None])
        correction = (weights[None, :, None] * residual).sum(1)
        rotation = _normalize(
            quaternion_raw_multiply(_rotation_exp(correction), rotation)
        )
        if bool((torch.linalg.vector_norm(correction, dim=-1) < tolerance).all()):
            break
    else:
        raise ValueError(
            "SO(3) sigma-point mean did not converge in its local chart"
        )
    return torch.cat(
        (rotation, (weights[None, :, None] * points[..., 4:]).sum(1)), -1
    )


def _ukf_predict(state, covariance, dt, velocity_noise, acceleration_noise):
    points, errors, weights, covariance_weights = _sigma_points(state, covariance)
    propagated = _propagate_state(points, dt)
    mean = _mean_state(propagated, weights)
    residual = _difference(propagated, mean[:, None])
    process = _process_covariance(
        state[:, 4:7], state[:, 7:], dt, velocity_noise, acceleration_noise
    )
    prior = (
        torch.einsum("s,jsa,jsb->jab", covariance_weights, residual, residual)
        + process
    )
    cross = torch.einsum("s,jsa,jsb->jab", covariance_weights, errors, residual)
    return mean, _symmetrize(prior), cross


def _ukf_update(measured, predicted, covariance, noise):
    points, errors, weights, covariance_weights = _sigma_points(
        predicted, covariance
    )
    center = _mean_state(points, weights)[:, :4]
    residual = _rotation_difference(points[..., :4], center[:, None])
    measurement_covariance = noise[:, None, None] * torch.eye(3).to(predicted)
    innovation = (
        torch.einsum("s,jsa,jsb->jab", covariance_weights, residual, residual)
        + measurement_covariance
    )
    cross = torch.einsum("s,jsa,jsb->jab", covariance_weights, errors, residual)
    gain = _solve_spd(innovation, cross.transpose(-1, -2)).transpose(-1, -2)
    correction = (gain @ _rotation_difference(measured, center)[..., None]).squeeze(
        -1
    )
    # Residual form avoids cancellation of two nearly equal posterior matrices.
    conditional = errors - (gain[:, None] @ residual[..., None]).squeeze(-1)
    posterior = torch.einsum(
        "s,jsa,jsb->jab", covariance_weights, conditional, conditional
    ) + gain @ measurement_covariance @ gain.transpose(-1, -2)
    return _compose(predicted, correction), _symmetrize(
        _transport_covariance(posterior, correction[:, :3])
    )


def _ukf_smooth(
    filtered, covariance, predicted, prior, cross, next_state, next_covariance
):
    gain = _solve_spd(prior, cross.transpose(-1, -2)).transpose(-1, -2)
    delta = _difference(next_state, predicted)
    next_in_prediction = _transport_covariance(
        next_covariance, delta[:, :3], inverse=True
    )
    correction = (gain @ delta[..., None]).squeeze(-1)
    posterior = covariance + gain @ (next_in_prediction - prior) @ gain.transpose(
        -1, -2
    )
    return _compose(filtered, correction), _symmetrize(
        _transport_covariance(posterior, correction[:, :3])
    )


class RotationUKFStream(RotationKalmanFilterBase):
    """Carry a causal SO(3) UKF through bounded observation gaps.

    Parameters
    ----------
    initial_angular_velocity_variance, initial_angular_acceleration_variance
        Positive first-observation derivative priors in rad²/s² and rad²/s⁴.
    angular_velocity_noise_density, angular_acceleration_noise_density
        Continuous driving densities in rad²/s³ and rad²/s⁵.
    measurement_noise
        Default isotropic full-angle measurement variance in rad².
    max_prediction_age_s
        Maximum age since the last genuine observation for advance().
    backend : {"native", "torch"}, default="native"
        See RotationKalmanFilterBase.

    Notes
    -----
    State (J,10) is [wxyz,omega,alpha]; covariance is (J,9,9) in left-error
    coordinates. Numeric primitives step/predict serve dense offline runs;
    advance owns online expiry. Do not interleave these clock-management APIs.
    """

    def __init__(
        self,
        *,
        initial_angular_velocity_variance: float,
        initial_angular_acceleration_variance: float,
        angular_velocity_noise_density: float = 1e-3,
        angular_acceleration_noise_density: float = 1e-3,
        measurement_noise: float = 1e-3,
        max_prediction_age_s: float = 0.3,
        backend: Backend = "native",
    ) -> None:
        super().__init__(
            angular_velocity_noise_density,
            angular_acceleration_noise_density,
            measurement_noise,
            backend=backend,
        )
        for name, value in (
            ("initial_angular_velocity_variance", initial_angular_velocity_variance),
            (
                "initial_angular_acceleration_variance",
                initial_angular_acceleration_variance,
            ),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.initial_velocity_variance = initial_angular_velocity_variance
        self.initial_acceleration_variance = initial_angular_acceleration_variance
        self.max_prediction_age_s = max_prediction_age_s
        self.reset()

    def reset(self) -> None:
        """Discard state and identity-local clocks before a new physical segment."""
        self.state = torch.empty(0)
        self.covariance = torch.empty(0)
        self.predicted_state = torch.empty(0)
        self.predicted_covariance = torch.empty(0)
        self.cross_covariance = torch.empty(0)
        self._seconds: float | None = None
        self._last_real_seconds: float | None = None
        self._last_step_seconds: float | None = None

    def initialize(
        self,
        measurement: Tensor,
        seconds: float,
        measurement_noise: Tensor | None = None,
    ) -> Tensor:
        """Consume one real quaternion once, with zero derivative means.

        Parameters
        ----------
        measurement, seconds, measurement_noise
            Floating (J,4) nonzero wxyz, acquisition seconds, and scalar/(J,) R.
            Derivative covariance uses the explicit constructor priors.

        Returns
        -------
        Tensor
            Owned normalized (J,4) initial rotation.
        """
        if self._backend == "native":
            noise = native_kalman.noise_options(
                measurement,
                measurement_noise,
                self.measurement_noise,
                "measurement_noise",
            )
            self.state, self.covariance = operator("kalman_initialize", measurement)(
                measurement,
                noise,
                self.initial_velocity_variance,
                self.initial_acceleration_variance,
                True,
            )
            self._seconds = self._last_real_seconds = self._last_step_seconds = (
                seconds
            )
            return self.state[:, :4].clone()
        measured = _normalize(measurement)
        noise = _stream_noise(
            measured, measurement_noise, measured.new_tensor(self.measurement_noise)
        ).expand(len(measured))
        self.state = torch.cat((measured, measured.new_zeros(len(measured), 6)), -1)
        diagonal = torch.cat(
            (
                noise[:, None].expand(-1, 3),
                measured.new_full(
                    (len(measured), 3), self.initial_velocity_variance
                ),
                measured.new_full(
                    (len(measured), 3), self.initial_acceleration_variance
                ),
            ),
            -1,
        )
        self.covariance = torch.diag_embed(diagonal)
        self._seconds = self._last_real_seconds = self._last_step_seconds = seconds
        return measured.clone()

    def predict(
        self, seconds: float, process_noise: tuple[Tensor, Tensor] | None = None
    ) -> Tensor:
        """Propagate the initialized mean, covariance and clock without evidence.

        Parameters
        ----------
        seconds, process_noise
            Later acquisition seconds and optional scalar/(J,) incoming continuous
            angular velocity/acceleration densities; None uses defaults.

        Returns
        -------
        Tensor
            Owned (J,4) predicted wxyz; state and cross-covariance are retained.
        """
        if self._backend == "native":
            return self._native_propagate(None, seconds, None, process_noise)
        dt = _positive_time(seconds - cast(float, self._seconds))
        qv, qa = (
            (
                self.state.new_tensor(self.angular_velocity_noise_density),
                self.state.new_tensor(self.angular_acceleration_noise_density),
            )
            if process_noise is None
            else tuple(value.to(self.state) for value in process_noise)
        )
        self.predicted_state, self.predicted_covariance, self.cross_covariance = (
            _ukf_predict(self.state, self.covariance, dt, qv, qa)
        )
        self.state, self.covariance = self.predicted_state, self.predicted_covariance
        self._seconds = seconds
        return self.state[:, :4].clone()

    def step(
        self,
        measurement: Tensor,
        seconds: float,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Propagate then correct with one real or prepared pseudo observation.

        Parameters
        ----------
        measurement, seconds, measurement_noise, process_noise
            (J,4) wxyz, later seconds, scalar/(J,) positive R and incoming
            continuous densities. Initialization consumes the first value once.

        Returns
        -------
        Tensor
            Owned corrected (J,4) unit quaternions, preserving dtype/device.
        """
        if not self.state.numel():
            return self.initialize(measurement, seconds, measurement_noise)
        if self._backend == "native":
            noise = native_kalman.noise_options(
                measurement,
                measurement_noise,
                self.measurement_noise,
                "measurement_noise",
            )
            return self._native_propagate(measurement, seconds, noise, process_noise)
        self.predict(seconds, process_noise)
        noise = _stream_noise(
            measurement,
            measurement_noise,
            measurement.new_tensor(self.measurement_noise),
        ).expand(len(measurement))
        self.state, self.covariance = _ukf_update(
            _normalize(measurement),
            self.predicted_state,
            self.predicted_covariance,
            noise,
        )
        return self.state[:, :4].clone()

    def _native_propagate(
        self,
        measurement: Tensor | None,
        seconds: float,
        noise: Tensor | None,
        process_noise: tuple[Tensor, Tensor] | None,
    ) -> Tensor:
        dt = _positive_time(seconds - cast(float, self._seconds))
        velocity, acceleration = process_noise or (None, None)
        (
            self.state,
            self.covariance,
            self.predicted_state,
            self.predicted_covariance,
            self.cross_covariance,
        ) = operator("kalman_step", self.state)(
            self.state,
            self.covariance,
            measurement,
            noise,
            native_kalman.noise_options(
                self.state,
                velocity,
                self.angular_velocity_noise_density,
                "process_noise",
            ),
            native_kalman.noise_options(
                self.state,
                acceleration,
                self.angular_acceleration_noise_density,
                "process_noise",
            ),
            dt,
            native_kalman.UKF,
        )
        self._seconds = seconds
        return self.state[:, :4].clone()

    def advance(
        self,
        measurement: Tensor | None,
        seconds: float,
        *,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
    ) -> RotationEstimate | None:
        """Publish one causal estimate or None before startup / after expiry.

        Parameters
        ----------
        measurement, seconds, measurement_noise, process_noise
            As step(), but measurement=None advances inertia without new evidence.
            Seconds increase on every call, including unavailable rows.

        Returns
        -------
        RotationEstimate or None
            Current mean, rad² uncertainty and source. Missing values never reset
            an active state before the configured real-observation age expires.
        """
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
            quaternion = self.predict(seconds, process_noise)
            noise = quaternion.new_full((len(quaternion),), torch.nan)
            source = 3
        else:
            noise = _stream_noise(
                measurement,
                measurement_noise,
                measurement.new_tensor(self.measurement_noise),
            ).expand(len(measurement))
            if not torch.isfinite(noise).all() or not (noise > 0).all():
                raise ValueError("observation variances must be finite and positive")
            quaternion = self.step(measurement, seconds, noise, process_noise)
            self._last_real_seconds = seconds
            source = 1
        return RotationEstimate(
            quaternion,
            self.covariance[:, :3, :3].clone(),
            torch.tensor(True, device=quaternion.device),
            torch.tensor(source, device=quaternion.device),
            noise.clone(),
            torch.full((2,), -1, dtype=torch.long, device=quaternion.device),
            False,
        )


class RotationKalmanFilterUKF(RotationKalmanFilterBase):
    """Causal full-timeline SO(3) UKF replay.

    Constructor parameters and units follow RotationKalmanFilterBase.
    New trajectory methods use explicit first-observation derivative priors.
    """

    def filter_online_trajectory(
        self,
        measurements: Tensor,
        seconds: Tensor,
        observed: Tensor,
        *,
        initial_angular_velocity_variance: float,
        initial_angular_acceleration_variance: float,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
        max_prediction_age_s: float = 0.3,
    ) -> RotationEstimate:
        """Estimate rotations over a full acquisition timeline with dynamic R.

        Parameters
        ----------
        measurements, seconds, observed
            Floating (T,J,4) wxyz, float64 (T,) seconds and bool (T,) real mask.
            Missing payloads are ignored; track order and coordinate frames stay fixed.
        initial_angular_velocity_variance, initial_angular_acceleration_variance
            Positive derivative priors in rad²/s² and rad²/s⁴.
        measurement_noise, process_noise
            (T,J) real variances and two (T-1,J) incoming continuous densities.
            None uses constructor defaults. Values retain observation dtype/device.
        max_prediction_age_s
            Maximum age of the last real observation for terminal extrapolation.

        Returns
        -------
        RotationEstimate
            Full timeline mean, local rotational covariance and provenance.
        """
        return _run_ukf_trajectory(
            self,
            measurements,
            seconds,
            observed,
            initial_angular_velocity_variance=initial_angular_velocity_variance,
            initial_angular_acceleration_variance=initial_angular_acceleration_variance,
            measurement_noise=measurement_noise,
            process_noise=process_noise,
            max_prediction_age_s=max_prediction_age_s,
        )


class RotationKalmanFilterURTS(RotationKalmanFilterBase):
    """Offline SO(3) interpolation, UKF and unscented RTS.

    Constructor parameters and units follow RotationKalmanFilterBase.
    New trajectory methods use explicit first-observation derivative priors.
    """

    def filter_offline_trajectory(
        self,
        measurements: Tensor,
        seconds: Tensor,
        observed: Tensor,
        *,
        initial_angular_velocity_variance: float,
        initial_angular_acceleration_variance: float,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
        max_prediction_age_s: float = 0.3,
        max_interpolation_span_s: float = 0.3,
        interpolation_noise: Tensor | None = None,
    ) -> RotationEstimate:
        """Estimate rotations over a full acquisition timeline with dynamic R.

        Parameters
        ----------
        measurements, seconds, observed
            Floating (T,J,4) wxyz, float64 (T,) seconds and bool (T,) real mask.
            Missing payloads are ignored; track order and coordinate frames stay fixed.
        initial_angular_velocity_variance, initial_angular_acceleration_variance
            Positive derivative priors in rad²/s² and rad²/s⁴.
        measurement_noise, process_noise
            (T,J) real variances and two (T-1,J) incoming continuous densities.
            None uses constructor defaults. Values retain observation dtype/device.
        max_prediction_age_s
            Maximum age of the last real observation for terminal extrapolation.
        max_interpolation_span_s, interpolation_noise
            Maximum real-endpoint span, and optional (T,J) finite pseudo variances.
            Without explicit pseudo R, endpoint variances and gap noise set weights.

        Returns
        -------
        RotationEstimate
            Full timeline mean, local rotational covariance and provenance.
        """
        return _run_ukf_trajectory(
            self,
            measurements,
            seconds,
            observed,
            initial_angular_velocity_variance=initial_angular_velocity_variance,
            initial_angular_acceleration_variance=initial_angular_acceleration_variance,
            measurement_noise=measurement_noise,
            process_noise=process_noise,
            max_prediction_age_s=max_prediction_age_s,
            max_interpolation_span_s=max_interpolation_span_s,
            interpolation_noise=interpolation_noise,
        )


def _run_ukf_trajectory(
    filt,
    measurements,
    seconds,
    observed,
    *,
    initial_angular_velocity_variance,
    initial_angular_acceleration_variance,
    measurement_noise,
    process_noise,
    max_prediction_age_s,
    max_interpolation_span_s=None,
    interpolation_noise=None,
):
    if filt._backend == "native":
        quaternion, covariance, source, noise, endpoints = operator(
            "kalman_trajectory", measurements
        )(
            measurements,
            seconds,
            observed,
            measurement_noise,
            *(process_noise or (None, None)),
            interpolation_noise,
            filt.measurement_noise,
            filt.angular_velocity_noise_density,
            filt.angular_acceleration_noise_density,
            initial_angular_velocity_variance,
            initial_angular_acceleration_variance,
            max_prediction_age_s,
            max_interpolation_span_s,
            True,
        )
        return RotationEstimate(
            quaternion,
            covariance,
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
            filt.angular_velocity_noise_density,
            filt.angular_acceleration_noise_density,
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
        left = _normalize(measurements[plan.left[rows]])
        right = _normalize(measurements[plan.right[rows]])
        values[rows] = _normalize(
            quaternion_raw_multiply(
                _rotation_exp(u * _rotation_difference(right, left)), left
            )
        )
        noise = _interpolation_variance(
            noise,
            seconds,
            plan,
            densities,
            None
            if interpolation_noise is None
            else interpolation_noise.to(measurements),
        )
    stream = RotationUKFStream(
        initial_angular_velocity_variance=initial_angular_velocity_variance,
        initial_angular_acceleration_variance=initial_angular_acceleration_variance,
        angular_velocity_noise_density=filt.angular_velocity_noise_density,
        angular_acceleration_noise_density=filt.angular_acceleration_noise_density,
        measurement_noise=filt.measurement_noise,
        max_prediction_age_s=max_prediction_age_s,
        backend="torch",
    )
    position = torch.full_like(measurements, torch.nan)
    variance = measurements.new_full((*measurements.shape[:2], 3, 3), torch.nan)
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
            state, covariance = _ukf_smooth(
                filtered, posterior, predicted, prior, transition, state, covariance
            )
            position[row] = state[:, :4]
            variance[row] = covariance[:, :3, :3]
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
                    result.quaternion,
                    result.covariance,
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
                values[t], time, measurement_noise=noise[t]
            )
        elif kind == 3:
            position[t] = stream.predict(time, incoming)
        else:
            position[t] = stream.step(values[t], time, noise[t], incoming)
        variance[t] = stream.covariance[:, :3, :3]
        source[t] = kind
        if kind != 3:
            used_noise[t] = noise[t]
        history.append((t, stream.state, stream.covariance))
        if initialized:
            predictions.append(
                (
                    stream.predicted_state,
                    stream.predicted_covariance,
                    stream.cross_covariance,
                )
            )
    if smooth:
        finish_run()
    return RotationEstimate(
        position, variance, source > 0, source, used_noise, endpoints, smooth
    )
