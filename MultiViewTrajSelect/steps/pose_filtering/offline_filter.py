"""Offline pose and finger filtering across complete physical segments."""

from typing import Literal

import torch
from torch import Tensor

from common.utils.filtering.rotation3d_gaussian import RotationGaussianFilter
from common.utils.filtering.rotation3d_kalman import (
    RotationEstimate,
    RotationKalmanFilterURTS,
)
from common.utils.geometry.rotation_conversions_native import (
    matrix_to_quaternion,
    quaternion_to_matrix,
)

from ...ops.geometry import mano_factors_to_local, mano_motion_factors

__all__ = ["filter_selected_poses", "estimate_finger_segments"]


def filter_selected_poses(
    pose_reference: Tensor,
    seconds: Tensor,
    segment_ids: Tensor,
    observed: Tensor,
    *,
    enabled: bool = True,
    method: Literal["ukf_rts", "gaussian"] = "ukf_rts",
    sigma_s: float = 1 / 30,
    angular_velocity_noise_density: float = 10.0,
    angular_acceleration_noise_density: float = 10.0,
    measurement_noise: float = 1e-3,
    measurement_variance: Tensor | None = None,
    max_gap_s: float = 0.3,
) -> tuple[Tensor, RotationEstimate]:
    """Interpolate physical-track gaps, then run UKF/RTS or Gaussian averaging.

    Parameters
    ----------
    pose_reference, seconds, segment_ids, observed
        (T,16,4) wxyz, (T,) acquisition seconds, physical identity/reference IDs
        (-1 excluded), and real selected-node mask. Input fingers are parent-local; returned estimates use cumulative root-relative
        rotations. Missing payloads are never normalized.
    enabled
        False returns real root/cumulative-relative factors without interpolation
        or smoothing. Output local poses remain exact copies of the input.
    method, sigma_s
        Default ukf_rts retains the established UKF/URTS path. Gaussian uses a
        symmetric three-sigma Markley window, in seconds, after bounded SLERP.
        It has no tail prediction or posterior covariance; Q/R settings below
        apply only to ukf_rts and are not Gaussian weights.
    angular_velocity_noise_density, angular_acceleration_noise_density
        Continuous angular driving densities in rad²/s³ and rad²/s⁵.
    measurement_noise, measurement_variance
        Default scalar rad² or explicit per-time/per-factor (T,16) real variances
        in the root/cumulative-relative space.
    max_gap_s
        Maximum interpolation endpoint span and terminal prediction age.

    Returns
    -------
    tuple[Tensor, RotationEstimate]
        Output local poses and full CPU timeline root/cumulative-relative geometry, uncertainty and provenance,
        independently of candidate-path segmentation. UKF/URTS recurrence uses
        the pose input dtype, including geometry and uncertainty outputs.
    """
    values = pose_reference.clone()
    real = observed & (segment_ids >= 0)
    values[real] = matrix_to_quaternion(mano_motion_factors(values[real]))
    filtered_rotation = _estimate_rotation_segments(
        values,
        seconds,
        segment_ids,
        observed,
        enabled=enabled,
        method=method,
        sigma_s=sigma_s,
        angular_velocity_noise_density=angular_velocity_noise_density,
        angular_acceleration_noise_density=angular_acceleration_noise_density,
        measurement_noise=measurement_noise,
        measurement_variance=measurement_variance,
        max_gap_s=max_gap_s,
    )
    output_pose_reference = pose_reference.clone()
    if enabled:
        valid = filtered_rotation.valid
        output_pose_reference[valid] = mano_factors_to_local(
            quaternion_to_matrix(filtered_rotation.quaternion[valid])
        )
    return output_pose_reference, filtered_rotation


def estimate_finger_segments(
    pose_reference: Tensor,
    seconds: Tensor,
    segment_ids: Tensor,
    observed: Tensor,
    *,
    angular_velocity_noise_density: float = 10.0,
    angular_acceleration_noise_density: float = 10.0,
    measurement_noise: float = 1e-3,
    max_gap_s: float = 0.3,
) -> RotationEstimate:
    """Estimate fifteen cumulative root-relative rotations with offline URTS.

    Parameters
    ----------
    pose_reference, seconds, segment_ids, observed
        (T,16,4) local wxyz poses, float64 (T,) native seconds, physical hand
        identity segments and real selected-node mask. Root rotation is excluded.
    angular_velocity_noise_density, angular_acceleration_noise_density
        Continuous angular driving densities in rad²/s³ and rad²/s⁵.
    measurement_noise, max_gap_s
        Observation variance in rad² and maximum short-gap span in seconds.

    Returns
    -------
    RotationEstimate
        (T,15,4) cumulative finger quaternions and uncertainty/provenance.
        Estimated gaps do not grant output-row validity to the caller.
    """
    values = torch.full_like(pose_reference[:, 1:], torch.nan)
    real = observed & (segment_ids >= 0)
    values[real] = matrix_to_quaternion(
        mano_motion_factors(pose_reference[real])[:, 1:]
    )
    return _estimate_rotation_segments(
        values,
        seconds,
        segment_ids,
        observed,
        enabled=True,
        angular_velocity_noise_density=angular_velocity_noise_density,
        angular_acceleration_noise_density=angular_acceleration_noise_density,
        measurement_noise=measurement_noise,
        measurement_variance=None,
        max_gap_s=max_gap_s,
    )


def _estimate_rotation_segments(
    values: Tensor,
    seconds: Tensor,
    segment_ids: Tensor,
    observed: Tensor,
    *,
    enabled: bool,
    angular_velocity_noise_density: float,
    angular_acceleration_noise_density: float,
    measurement_noise: float,
    measurement_variance: Tensor | None,
    max_gap_s: float,
    method: Literal["ukf_rts", "gaussian"] = "ukf_rts",
    sigma_s: float = 1 / 30,
) -> RotationEstimate:
    noise = (
        torch.full_like(values[..., 0], measurement_noise)
        if measurement_variance is None
        else measurement_variance.to(values)
    )
    valid = observed & (segment_ids >= 0)
    quaternion = values.masked_fill(~valid[:, None, None], torch.nan)
    covariance = noise[..., None, None] * torch.eye(3).to(values)
    covariance[~valid] = torch.nan
    source = valid.long()
    used_noise = noise.masked_fill(~valid[:, None], torch.nan)
    endpoints = torch.full(
        (len(values), 2), -1, dtype=torch.long, device=values.device
    )
    if enabled:
        if method == "gaussian":
            smoother = RotationGaussianFilter(sigma_s)
        elif method == "ukf_rts":
            smoother = RotationKalmanFilterURTS(
                angular_velocity_noise_density,
                angular_acceleration_noise_density,
                measurement_noise,
            )
        else:
            raise ValueError(f"Unknown pose filter method: {method}")
        for segment in torch.unique_consecutive(segment_ids).tolist():
            if segment < 0:
                continue
            rows = torch.where(segment_ids == segment)[0]
            if isinstance(smoother, RotationGaussianFilter):
                result = smoother.filter_offline_trajectory(
                    values[rows],
                    seconds[rows],
                    observed[rows],
                    max_interpolation_span_s=max_gap_s,
                )
            else:
                result = smoother.filter_offline_trajectory(
                    values[rows],
                    seconds[rows],
                    observed[rows],
                    initial_angular_velocity_variance=1.0,
                    initial_angular_acceleration_variance=9.0,
                    measurement_noise=noise[rows],
                    max_interpolation_span_s=max_gap_s,
                    max_prediction_age_s=max_gap_s,
                )
            (
                quaternion[rows],
                covariance[rows],
                valid[rows],
                source[rows],
                used_noise[rows],
            ) = (
                result.quaternion.to(quaternion),
                result.covariance.to(covariance),
                result.valid,
                result.source,
                result.measurement_variance.to(used_noise),
            )
            interpolated = result.source == 2
            endpoints[rows[interpolated]] = rows[
                result.interpolation_endpoints[interpolated]
            ]
    return RotationEstimate(
        quaternion.to(values),
        covariance,
        valid,
        source,
        used_noise,
        endpoints,
        enabled,
    )
