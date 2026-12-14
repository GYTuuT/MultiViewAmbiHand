"""Causal pose filtering for committed online rows."""

from typing import Literal

import torch
from torch import Tensor

from common.utils.filtering.rotation3d_gaussian import RotationGaussianStream
from common.utils.filtering.rotation3d_kalman import (
    RotationEstimate,
    RotationUKFStream,
)
from common.utils.geometry.rotation_conversions_native import matrix_to_quaternion

from ...ops.geometry import mano_motion_factors

__all__ = ["CausalPoseFilter"]


class CausalPoseFilter:
    """Filter committed poses independently of candidate/Motion path breaks.

    Parameters
    ----------
    enabled
        False bypasses real observations and never predicts missing poses.
    method, sigma_s
        Default ukf_rts uses causal UKF. Gaussian uses the past half-kernel,
        width in seconds; missing outputs are unavailable. Once a right endpoint
        arrives, short historical gaps can contribute SLERP samples. Earlier
        outputs are never revised. Q/R settings apply only to UKF.
    angular_velocity_noise_density, angular_acceleration_noise_density
        Continuous densities in rad²/s³ and rad²/s⁵.
    measurement_noise
        Default full-angle observation variance, rad²; advance accepts (16,) R.
    max_gap_s
        Maximum age since a genuine selected pose. Identity changes reset state.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        method: Literal["ukf_rts", "gaussian"] = "ukf_rts",
        sigma_s: float = 1 / 30,
        angular_velocity_noise_density: float = 10.0,
        angular_acceleration_noise_density: float = 10.0,
        measurement_noise: float = 1e-3,
        max_gap_s: float = 0.3,
    ) -> None:
        self.enabled = enabled
        self.measurement_noise = measurement_noise
        if method == "gaussian":
            self._stream = RotationGaussianStream(
                sigma_s, max_interpolation_span_s=max_gap_s
            )
        elif method == "ukf_rts":
            self._stream = RotationUKFStream(
                initial_angular_velocity_variance=1.0,
                initial_angular_acceleration_variance=9.0,
                angular_velocity_noise_density=angular_velocity_noise_density,
                angular_acceleration_noise_density=angular_acceleration_noise_density,
                measurement_noise=measurement_noise,
                max_prediction_age_s=max_gap_s,
            )
        else:
            raise ValueError(f"Unknown pose filter method: {method}")
        self.reset()

    def reset(self) -> None:
        """Clear rotation state before a different physical hand/reference track."""
        self._stream.reset()
        self._segment = -1

    def advance(
        self,
        pose_reference: Tensor | None,
        seconds: float,
        segment_id: int,
        measurement_variance: Tensor | None = None,
    ) -> RotationEstimate | None:
        """Advance a committed time step, including missing candidate nodes.

        Parameters
        ----------
        pose_reference, seconds, segment_id
            Real (16,4) wxyz or None, actual seconds, physical continuity ID.
        measurement_variance
            Optional scalar/(16,) full-angle rad²; absent uses default R.

        Returns
        -------
        RotationEstimate or None
            Root/cumulative-relative geometry and left-error covariance, or no
            estimate before startup/after expiry. Input poses remain parent-local.
            UKF state and floating estimates retain the real pose input dtype.
            Gaussian covariance/R are NaN; missing Gaussian steps return None.
        """
        if segment_id != self._segment:
            self.reset()
            self._segment = segment_id
        if pose_reference is not None:
            pose_reference = matrix_to_quaternion(
                mano_motion_factors(pose_reference)
            )
        if not self.enabled:
            if pose_reference is None:
                return None
            noise = (
                pose_reference.new_full(
                    (len(pose_reference),), self.measurement_noise
                )
                if measurement_variance is None
                else measurement_variance.to(pose_reference).expand(
                    len(pose_reference)
                )
            )
            return RotationEstimate(
                pose_reference.clone(),
                noise[:, None, None] * torch.eye(3).to(pose_reference),
                torch.tensor(True),
                torch.tensor(1),
                noise.clone(),
                torch.full((2,), -1, dtype=torch.long),
                False,
            )
        if isinstance(self._stream, RotationGaussianStream):
            quaternion = self._stream.advance(pose_reference, seconds)
            if quaternion is None:
                return None
            return RotationEstimate(
                quaternion,
                quaternion.new_full((len(quaternion), 3, 3), torch.nan),
                torch.tensor(True),
                torch.tensor(1),
                quaternion.new_full((len(quaternion),), torch.nan),
                torch.full((2,), -1, dtype=torch.long),
                False,
            )
        return self._stream.advance(
            pose_reference, seconds, measurement_noise=measurement_variance
        )
