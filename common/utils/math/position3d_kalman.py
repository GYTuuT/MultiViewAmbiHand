"""Constant-acceleration Kalman filtering and RTS smoothing for 3D positions.

Public symbols: ``PositionKalmanFilterBase`` (filter configuration),
``PositionKalmanFilterKF`` (causal online filter), and
``PositionKalmanFilterRTS`` (offline RTS smoother).

The constant-acceleration state tracks position, velocity, and acceleration
per joint. XYZ axes share a single 3x3 covariance per track and remain
independent. Runtime tensors inherit dtype and device from the first
observation; filter objects are device-agnostic. Per-frame process and
measurement noise are supported for time-varying uncertainty.
"""

import math

import torch
from torch import Tensor

__all__ = [
    "PositionKalmanFilterBase",
    "PositionKalmanFilterKF",
    "PositionKalmanFilterRTS",
]


class _PositionKalmanUsageNotes:
    """``torch.compile`` usage guidance for the Kalman filter classes.

    Keep compilation outside the filter constructor because it is a deployment
    choice with a large lazy first-call cost. Compile each bound method once,
    retain the returned callable, and warm it up before latency-sensitive work.

    This class exists only to host usage notes; it is never instantiated.

    Notes
    -----
    **Online filtering (causal KF)**::

        online_filter = PositionKalmanFilterKF(default_delta_time=1.0 / 30.0)
        compiled_online = torch.compile(
            online_filter.filter_online,
            mode="reduce-overhead",
            fullgraph=True,
            dynamic=False,
        )
        compiled_online(example_measurements)

    **Offline smoothing (RTS)**::

        rts_filter = PositionKalmanFilterRTS(default_delta_time=1.0 / 30.0)
        compiled_offline = torch.compile(
            rts_filter.filter_offline,
            mode="reduce-overhead",
            fullgraph=True,
            dynamic=False,
        )
        compiled_offline(example_measurements)

    - Reuse each compiled callable and keep ``T``, ``J``, ``dtype``,
      ``device``, ``delta_time``, and optional-noise argument forms stable.
    - Shape changes can trigger recompilation; bucket or pad variable-length
      sequences to a small set of fixed lengths.
    - Do not call ``torch.compile`` inside the filtering loop or once per
      sequence.
    - A growing-history online workload should use a future stateful step API
      rather than recompiling sequence filters for each new length.
    """


def _regularize_covariance(covariance: Tensor, epsilon: float) -> Tensor:
    """Symmetrize covariance matrices and add scale-aware diagonal jitter."""
    covariance = 0.5 * (covariance + covariance.transpose(-2, -1))
    max_diagonal = torch.diagonal(covariance, dim1=-2, dim2=-1).abs().amax(dim=-1)
    jitter = (max_diagonal * 1e-6).clamp_min(epsilon)
    covariance.diagonal(dim1=-2, dim2=-1).add_(jitter[..., None])
    return covariance


def _build_constant_acceleration_model(
    reference: Tensor, delta_time: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Build the shared transition matrix and process-noise bases."""
    half_delta_time_squared = 0.5 * delta_time * delta_time
    transition = reference.new_tensor(
        [
            [1.0, delta_time, half_delta_time_squared],
            [0.0, 1.0, delta_time],
            [0.0, 0.0, 1.0],
        ]
    )
    velocity_direction = reference.new_tensor([delta_time, 1.0, 0.0])
    acceleration_direction = reference.new_tensor(
        [half_delta_time_squared, delta_time, 1.0]
    )
    velocity_covariance_basis = (
        velocity_direction[:, None] @ velocity_direction[None, :]
    )
    acceleration_covariance_basis = (
        acceleration_direction[:, None] @ acceleration_direction[None, :]
    )
    return (transition, velocity_covariance_basis, acceleration_covariance_basis)


def _build_process_covariance(
    velocity_noise: Tensor,
    acceleration_noise: Tensor,
    velocity_covariance_basis: Tensor,
    acceleration_covariance_basis: Tensor,
    epsilon: float,
) -> Tensor:
    """Build position/velocity/acceleration process covariances."""
    covariance = (
        velocity_noise[..., None, None] * velocity_covariance_basis
        + acceleration_noise[..., None, None] * acceleration_covariance_basis
    )
    return _regularize_covariance(covariance, epsilon)


def _initialize_filter(
    measurements: Tensor,
    delta_time: float,
    initial_covariance: float,
    epsilon: float,
) -> tuple[Tensor, Tensor]:
    """Initialize state from three frames using backward finite differences."""
    position_t2 = measurements[..., 0, :]
    position_t1 = measurements[..., 1, :]
    position_t = measurements[..., 2, :]
    velocity_t = (position_t - position_t1) / delta_time
    velocity_t1 = (position_t1 - position_t2) / delta_time
    acceleration_t = (velocity_t - velocity_t1) / delta_time

    # State layout: (..., component=[position, velocity, acceleration], xyz).
    state = torch.stack((position_t, velocity_t, acceleration_t), dim=-2)
    covariance = torch.eye(
        3, device=measurements.device, dtype=measurements.dtype
    ).expand(measurements.size(0), -1, -1)
    covariance = covariance * initial_covariance
    return state, _regularize_covariance(covariance, epsilon)


def _predict(
    state: Tensor,
    covariance: Tensor,
    transition: Tensor,
    process_covariance: Tensor,
    epsilon: float,
) -> tuple[Tensor, Tensor]:
    """Apply one constant-acceleration Kalman prediction step."""
    predicted_state = transition @ state
    predicted_covariance = (
        transition @ covariance @ transition.transpose(-2, -1) + process_covariance
    )
    return predicted_state, _regularize_covariance(predicted_covariance, epsilon)


def _update(
    measurement: Tensor,
    predicted_state: Tensor,
    predicted_covariance: Tensor,
    measurement_noise: Tensor,
    identity: Tensor,
    epsilon: float,
) -> tuple[Tensor, Tensor]:
    """Apply one isotropic position-measurement update."""
    residual = measurement - predicted_state[..., 0, :]
    position_variance = predicted_covariance[..., 0, 0]
    innovation_variance = position_variance + measurement_noise
    innovation_jitter = torch.maximum(
        innovation_variance.abs() * 1e-6, measurement_noise
    )
    # Kalman gain with measurement matrix H = [1, 0, 0] (position only).
    # K = P * H^T / (H * P * H^T + R) = P_col0 / (P_00 + R).
    kalman_gain = (
        predicted_covariance[..., :, 0]
        / (innovation_variance + innovation_jitter)[..., None]
    )
    updated_state = (
        predicted_state + kalman_gain[..., :, None] * residual[..., None, :]
    )

    # Joseph-form covariance: P' = (I - KH) P (I - KH)^T + K R K^T.
    # update_factor = I - K * H with H = [1, 0, 0].
    update_factor = identity.expand_as(predicted_covariance).clone()
    update_factor[..., :, 0] -= kalman_gain
    # Outer product K @ K^T: (..., 3) -> (..., 3, 3).
    gain_outer_product = kalman_gain[..., :, None] @ kalman_gain[..., None, :]
    updated_covariance = (
        update_factor @ predicted_covariance @ update_factor.transpose(-2, -1)
        + measurement_noise[..., None, None] * gain_outer_product
    )
    return updated_state, _regularize_covariance(updated_covariance, epsilon)


def _smooth(
    filtered_state: Tensor,
    filtered_covariance: Tensor,
    predicted_state: Tensor,
    predicted_covariance: Tensor,
    next_smoothed_state: Tensor,
    next_smoothed_covariance: Tensor,
    transition: Tensor,
    epsilon: float,
) -> tuple[Tensor, Tensor]:
    """Apply one Rauch-Tung-Striebel backward smoothing step."""
    filtered_covariance = _regularize_covariance(filtered_covariance, epsilon)
    predicted_covariance = _regularize_covariance(predicted_covariance, epsilon)

    right_hand_side = transition @ filtered_covariance.transpose(-2, -1)
    # check_errors=False avoids a device-to-host synchronization on CUDA.
    cholesky, _ = torch.linalg.cholesky_ex(predicted_covariance, check_errors=False)
    smoother_gain = torch.cholesky_solve(right_hand_side, cholesky).transpose(-2, -1)

    state_delta = next_smoothed_state - predicted_state
    smoothed_state = filtered_state + smoother_gain @ state_delta

    next_smoothed_covariance = _regularize_covariance(
        next_smoothed_covariance, epsilon
    )
    covariance_delta = next_smoothed_covariance - predicted_covariance
    smoothed_covariance = (
        filtered_covariance
        + smoother_gain @ covariance_delta @ smoother_gain.transpose(-2, -1)
    )
    return smoothed_state, _regularize_covariance(smoothed_covariance, epsilon)


def _select_measurement_noise(values: Tensor, frame_index: int) -> Tensor:
    """Select per-frame measurement noise while preserving scalar defaults."""
    return values if values.ndim == 0 else values[:, frame_index]


def _select_process_covariance(covariances: Tensor, frame_index: int) -> Tensor:
    """Select per-frame process covariance while preserving fixed defaults."""
    return covariances if covariances.ndim == 2 else covariances[:, frame_index]


class PositionKalmanFilterBase:
    """Store constant-acceleration Kalman filter configuration.

    Parameters
    ----------
    process_noise_velocity : float, default=1e-3
        Velocity process-noise variance. Must be finite and non-negative.
    process_noise_acceleration : float, default=1e-3
        Acceleration process-noise variance. Must be finite and non-negative.
    measurement_noise : float, default=1e-3
        Isotropic XYZ measurement-noise variance. Must be finite and
        non-negative.
    initial_covariance : float, default=1.0
        Initial state covariance scale applied to the identity matrix. Must be
        finite and non-negative.
    default_delta_time : float, default=1.0
        Default interval between frames in seconds. Must be finite and
        positive.
    epsilon : float, default=1e-5
        Covariance regularization floor added to the diagonal. Must be finite
        and positive.

    Attributes
    ----------
    process_noise_velocity : float
        Stored velocity process-noise variance.
    process_noise_acceleration : float
        Stored acceleration process-noise variance.
    measurement_noise : float
        Stored measurement-noise variance.
    initial_covariance : float
        Stored initial covariance scale.
    default_delta_time : float
        Stored default frame interval in seconds.
    epsilon : float
        Stored covariance regularization floor.

    Raises
    ------
    ValueError
        If any constructor parameter fails its finite and sign validation.

    Notes
    -----
    Configuration is stored as Python scalars. Runtime tensors are created from
    the first observation, so callers do not need to move the filter object to
    the observation device or dtype.
    """

    def __init__(
        self,
        process_noise_velocity: float = 1e-3,
        process_noise_acceleration: float = 1e-3,
        measurement_noise: float = 1e-3,
        initial_covariance: float = 1.0,
        default_delta_time: float = 1.0,
        epsilon: float = 1e-5,
    ) -> None:
        self._validate_non_negative_scalar(
            "process_noise_velocity", process_noise_velocity
        )
        self._validate_non_negative_scalar(
            "process_noise_acceleration", process_noise_acceleration
        )
        self._validate_non_negative_scalar("measurement_noise", measurement_noise)
        self._validate_non_negative_scalar("initial_covariance", initial_covariance)
        self._validate_positive_scalar("default_delta_time", default_delta_time)
        self._validate_positive_scalar("epsilon", epsilon)

        self.process_noise_velocity = float(process_noise_velocity)
        self.process_noise_acceleration = float(process_noise_acceleration)
        self.measurement_noise = float(measurement_noise)
        self.initial_covariance = float(initial_covariance)
        self.default_delta_time = float(default_delta_time)
        self.epsilon = float(epsilon)

    @staticmethod
    def _validate_non_negative_scalar(name: str, value: float) -> None:
        numeric_value = float(value)
        if not math.isfinite(numeric_value) or numeric_value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative.")

    @staticmethod
    def _validate_positive_scalar(name: str, value: float) -> None:
        numeric_value = float(value)
        if not math.isfinite(numeric_value) or numeric_value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")

    def _get_delta_time(self, delta_time: float | None) -> float:
        resolved_delta_time = (
            self.default_delta_time if delta_time is None else delta_time
        )
        self._validate_positive_scalar("delta_time", resolved_delta_time)
        return float(resolved_delta_time)

    @staticmethod
    def _prepare_measurements(measurements: Tensor) -> Tensor:
        if measurements.ndim != 3 or measurements.size(-1) != 3:
            raise ValueError(
                "measurements must have shape (T, J, 3), got "
                f"{tuple(measurements.shape)}"
            )
        if measurements.size(0) < 3:
            raise ValueError("measurements must contain at least three frames.")

        # Linear algebra kernels require a floating dtype; common float32 and
        # float64 observations remain unchanged.
        if measurements.dtype not in (torch.float32, torch.float64):
            return measurements.to(dtype=torch.get_default_dtype())
        return measurements

    def _resolve_measurement_noise(
        self, measurements: Tensor, measurement_noise: Tensor | None
    ) -> Tensor:
        reference = measurements[0]
        if measurement_noise is None:
            return reference.new_tensor(self.measurement_noise)

        noise = torch.as_tensor(
            measurement_noise, device=reference.device, dtype=reference.dtype
        )
        if noise.shape != measurements.shape[:2]:
            raise ValueError(
                "measurement_noise must have shape "
                f"{tuple(measurements.shape[:2])}, got {tuple(noise.shape)}"
            )
        return noise

    def _resolve_process_noise(
        self, measurements: Tensor, process_noise: tuple[Tensor, Tensor] | None
    ) -> tuple[Tensor, Tensor]:
        reference = measurements[0]
        if process_noise is None:
            return (
                reference.new_tensor(self.process_noise_velocity),
                reference.new_tensor(self.process_noise_acceleration),
            )

        if not isinstance(process_noise, (tuple, list)):
            raise TypeError(
                "process_noise must be a two-item "
                "(velocity_noise, acceleration_noise) sequence."
            )
        if len(process_noise) != 2:
            raise ValueError(
                "process_noise must contain velocity and acceleration noise tensors."
            )

        target_shape = (measurements.size(0) - 1, measurements.size(1))
        velocity_noise = torch.as_tensor(
            process_noise[0], device=reference.device, dtype=reference.dtype
        )
        acceleration_noise = torch.as_tensor(
            process_noise[1], device=reference.device, dtype=reference.dtype
        )
        for name, noise in (
            ("velocity process_noise", velocity_noise),
            ("acceleration process_noise", acceleration_noise),
        ):
            if noise.shape != target_shape:
                raise ValueError(
                    f"{name} must have shape {target_shape}, got "
                    f"{tuple(noise.shape)}"
                )
        return velocity_noise, acceleration_noise

    def _prepare_filter_inputs(
        self,
        measurements: Tensor,
        measurement_noise: Tensor | None,
        process_noise: tuple[Tensor, Tensor] | None,
        delta_time: float | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, float]:
        measurements = self._prepare_measurements(measurements)
        resolved_delta_time = self._get_delta_time(delta_time)
        resolved_measurement_noise = self._resolve_measurement_noise(
            measurements, measurement_noise
        )
        velocity_noise, acceleration_noise = self._resolve_process_noise(
            measurements, process_noise
        )

        # Filtering kernels use track-major layout: (T, J, ...) -> (J, T, ...).
        return (
            measurements.transpose(0, 1),
            resolved_measurement_noise.transpose(0, 1)
            if resolved_measurement_noise.ndim > 0
            else resolved_measurement_noise,
            velocity_noise.transpose(0, 1)
            if velocity_noise.ndim > 0
            else velocity_noise,
            acceleration_noise.transpose(0, 1)
            if acceleration_noise.ndim > 0
            else acceleration_noise,
            resolved_delta_time,
        )


class PositionKalmanFilterKF(PositionKalmanFilterBase):
    """Apply causal constant-acceleration Kalman filtering to 3D positions.

    See Also
    --------
    PositionKalmanFilterBase : Filter configuration and parameters.
    filter_online : Apply online filtering to a measurement sequence.
    """

    def filter_online(
        self,
        measurements: Tensor,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
        delta_time: float | None = None,
    ) -> Tensor:
        """Filter a sequence using only current and preceding measurements.

        Parameters
        ----------
        measurements : Tensor
            Positions with shape (T, J, 3) and at least three frames.
            Floating float32/float64 inputs retain their dtype and device;
            other dtypes are promoted to the active default floating dtype.
        measurement_noise : Tensor | None, default=None
            Optional finite, non-negative isotropic XYZ variance with shape
            (T, J). Values are transferred to the observation dtype/device.
        process_noise : tuple[Tensor, Tensor] | None, default=None
            Optional finite, non-negative velocity and acceleration variances.
            Each tensor has shape (T-1, J) and is transferred to the
            observation dtype/device.
        delta_time : float | None, default=None
            Positive frame interval in seconds. Uses ``default_delta_time``
            when omitted.

        Returns
        -------
        Tensor
            Causal position estimates with shape (T, J, 3). The first three
            frames equal the prepared input measurements.

        Raises
        ------
        TypeError
            If process noise is not a two-item sequence.
        ValueError
            If shapes or ``delta_time`` violate the documented contract.

        Notes
        -----
        Tensor value ranges are caller preconditions and are not scanned at
        runtime because such checks synchronize CUDA execution.
        """
        (
            measurements_track_major,
            measurement_noise_track_major,
            velocity_noise_track_major,
            acceleration_noise_track_major,
            resolved_delta_time,
        ) = self._prepare_filter_inputs(
            measurements, measurement_noise, process_noise, delta_time
        )
        reference = measurements_track_major[:, 0]
        (transition, velocity_covariance_basis, acceleration_covariance_basis) = (
            _build_constant_acceleration_model(reference, resolved_delta_time)
        )
        process_covariances = _build_process_covariance(
            velocity_noise_track_major,
            acceleration_noise_track_major,
            velocity_covariance_basis,
            acceleration_covariance_basis,
            self.epsilon,
        )
        identity = torch.eye(3, device=reference.device, dtype=reference.dtype)
        state, covariance = _initialize_filter(
            measurements_track_major,
            resolved_delta_time,
            self.initial_covariance,
            self.epsilon,
        )

        output = torch.empty_like(measurements_track_major)
        output[:, :3] = measurements_track_major[:, :3]
        for frame_index in range(3, measurements_track_major.size(1)):
            state, covariance = _predict(
                state,
                covariance,
                transition,
                _select_process_covariance(process_covariances, frame_index - 1),
                self.epsilon,
            )
            state, covariance = _update(
                measurements_track_major[:, frame_index],
                state,
                covariance,
                _select_measurement_noise(
                    measurement_noise_track_major, frame_index
                ),
                identity,
                self.epsilon,
            )
            output[:, frame_index] = state[:, 0]

        return output.transpose(0, 1)


class PositionKalmanFilterRTS(PositionKalmanFilterBase):
    """Apply offline constant-acceleration RTS smoothing to 3D positions.

    See Also
    --------
    PositionKalmanFilterBase : Filter configuration and parameters.
    filter_offline : Apply offline smoothing to a measurement sequence.
    """

    def filter_offline(
        self,
        measurements: Tensor,
        measurement_noise: Tensor | None = None,
        process_noise: tuple[Tensor, Tensor] | None = None,
        delta_time: float | None = None,
    ) -> Tensor:
        """Smooth a complete sequence using past and future measurements.

        Parameters
        ----------
        measurements : Tensor
            Positions with shape (T, J, 3) and at least three frames.
            Floating float32/float64 inputs retain their dtype and device;
            other dtypes are promoted to the active default floating dtype.
        measurement_noise : Tensor | None, default=None
            Optional finite, non-negative isotropic XYZ variance with shape
            (T, J). Values are transferred to the observation dtype/device.
        process_noise : tuple[Tensor, Tensor] | None, default=None
            Optional finite, non-negative velocity and acceleration variances.
            Each tensor has shape (T-1, J) and is transferred to the
            observation dtype/device.
        delta_time : float | None, default=None
            Positive frame interval in seconds. Uses ``default_delta_time``
            when omitted.

        Returns
        -------
        Tensor
            Smoothed position estimates with shape (T, J, 3). The first two
            frames equal the prepared input measurements.

        Raises
        ------
        TypeError
            If process noise is not a two-item sequence.
        ValueError
            If shapes or ``delta_time`` violate the documented contract.

        Notes
        -----
        Tensor value ranges are caller preconditions and are not scanned at
        runtime because such checks synchronize CUDA execution.
        """
        (
            measurements_track_major,
            measurement_noise_track_major,
            velocity_noise_track_major,
            acceleration_noise_track_major,
            resolved_delta_time,
        ) = self._prepare_filter_inputs(
            measurements, measurement_noise, process_noise, delta_time
        )
        reference = measurements_track_major[:, 0]
        (transition, velocity_covariance_basis, acceleration_covariance_basis) = (
            _build_constant_acceleration_model(reference, resolved_delta_time)
        )
        process_covariances = _build_process_covariance(
            velocity_noise_track_major,
            acceleration_noise_track_major,
            velocity_covariance_basis,
            acceleration_covariance_basis,
            self.epsilon,
        )
        identity = torch.eye(3, device=reference.device, dtype=reference.dtype)
        state, covariance = _initialize_filter(
            measurements_track_major,
            resolved_delta_time,
            self.initial_covariance,
            self.epsilon,
        )

        num_filtered_frames = measurements_track_major.size(1) - 2
        state_shape = (measurements_track_major.size(0), num_filtered_frames, 3, 3)
        filtered_states = measurements_track_major.new_empty(state_shape)
        filtered_covariances = measurements_track_major.new_empty(state_shape)
        predicted_states = measurements_track_major.new_empty(
            (measurements_track_major.size(0), num_filtered_frames - 1, 3, 3)
        )
        predicted_covariances = torch.empty_like(predicted_states)

        filtered_states[:, 0] = state
        filtered_covariances[:, 0] = covariance
        for frame_index in range(3, measurements_track_major.size(1)):
            storage_index = frame_index - 3
            predicted_state, predicted_covariance = _predict(
                state,
                covariance,
                transition,
                _select_process_covariance(process_covariances, frame_index - 1),
                self.epsilon,
            )
            predicted_states[:, storage_index] = predicted_state
            predicted_covariances[:, storage_index] = predicted_covariance
            state, covariance = _update(
                measurements_track_major[:, frame_index],
                predicted_state,
                predicted_covariance,
                _select_measurement_noise(
                    measurement_noise_track_major, frame_index
                ),
                identity,
                self.epsilon,
            )
            filtered_states[:, storage_index + 1] = state
            filtered_covariances[:, storage_index + 1] = covariance

        # Reuse forward buffers because each backward step only needs index i+1.
        for storage_index in range(num_filtered_frames - 2, -1, -1):
            state, covariance = _smooth(
                filtered_states[:, storage_index],
                filtered_covariances[:, storage_index],
                predicted_states[:, storage_index],
                predicted_covariances[:, storage_index],
                filtered_states[:, storage_index + 1],
                filtered_covariances[:, storage_index + 1],
                transition,
                self.epsilon,
            )
            filtered_states[:, storage_index] = state
            filtered_covariances[:, storage_index] = covariance

        output = torch.empty_like(measurements_track_major)
        output[:, :2] = measurements_track_major[:, :2]
        output[:, 2:] = filtered_states[:, :, 0]
        return output.transpose(0, 1)
