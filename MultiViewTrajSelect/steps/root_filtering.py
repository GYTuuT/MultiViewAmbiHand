"""Filter physical-hand root translations in a stationary reference frame."""

from dataclasses import dataclass

import torch
from torch import Tensor

from common.utils.filtering.position3d_kalman import (
    PositionKalmanFilterRTS,
    PositionKalmanStream,
)

from ..ops.geometry import transform_roots_to_reference

__all__ = [
    "root_measurement_noise",
    "RootEstimate",
    "unfiltered_root_estimate",
    "filter_root_segments",
    "RootFilterStream",
    "filter_root_sequence",
]


def root_measurement_noise(confidence: Tensor) -> Tensor:
    """Convert positive root quality into isotropic measurement variance.

    Parameters
    ----------
    confidence : Tensor
        Observation quality in (0,1], any shape. Zero-quality rows must skip
        updates; they are not finite-variance measurements.

    Returns
    -------
    Tensor
        Metre-squared variances R=2.5e-5/confidence, same dtype/device and shape.
    """
    return 2.5e-5 / confidence


@dataclass
class RootEstimate:
    """Root estimates and provenance, independently of pose-node availability.

    Attributes
    ----------
    position : Tensor
        (...,3) fixed-reference metres; unavailable positions are NaN.
    valid, source, variance, segment_ids : Tensor
        Matching leading axes: Boolean usability, integer source, isotropic
        position variance in m², and filter segment (-1 when unavailable).
        Sources: 0 unavailable, 1 initialized/bypass observation, 2 filtered observation,
        3 forward prediction, 4 interpolated observation with RTS.
    """

    position: Tensor
    valid: Tensor
    source: Tensor
    variance: Tensor
    segment_ids: Tensor
    measurement_variance: Tensor
    interpolation_endpoints: Tensor


def unfiltered_root_estimate(roots: Tensor, confidence: Tensor) -> RootEstimate:
    """Represent raw observations without temporal filling.

    Parameters
    ----------
    roots : Tensor
        Floating (...,3) fixed-reference positions in metres.
    confidence : Tensor
        Matching leading axes, observation quality in [0,1].

    Returns
    -------
    RootEstimate
        Owned payload with zero-quality positions/variance marked unavailable;
        no temporal segment has been assigned (segment_ids=-1).
    """
    confidence = confidence.to(roots)
    valid = confidence > 0
    return RootEstimate(
        roots.masked_fill(~valid[..., None], torch.nan),
        valid,
        valid.to(torch.long),
        torch.where(valid, root_measurement_noise(confidence), torch.nan),
        torch.full_like(valid, -1, dtype=torch.long),
        torch.where(valid, root_measurement_noise(confidence), torch.nan),
        torch.full((*valid.shape, 2), -1, dtype=torch.long, device=roots.device),
    )


def filter_root_sequence(
    roots_camera: Tensor,
    camera_to_reference: Tensor,
    seconds: Tensor,
    observation_quality: Tensor,
    segment_ids: Tensor,
    *,
    enabled: bool,
    velocity_noise_density: float,
    acceleration_noise_density: float,
) -> RootEstimate:
    """Use the first camera expression of the shared measured root for each row."""
    quality = observation_quality.to(dtype=camera_to_reference.dtype)
    observed_root_reference = transform_roots_to_reference(
        roots_camera.to(dtype=camera_to_reference.dtype), camera_to_reference
    )[:, 0].masked_fill(~(quality > 0)[:, None], 0)
    if not enabled:
        return unfiltered_root_estimate(observed_root_reference, quality)
    return filter_root_segments(
        observed_root_reference,
        seconds,
        quality,
        segment_ids,
        velocity_noise_density=velocity_noise_density,
        acceleration_noise_density=acceleration_noise_density,
    )


def filter_root_segments(
    roots_reference: Tensor,
    seconds: Tensor,
    confidence: Tensor,
    segment_ids: Tensor,
    *,
    max_gap_s: float = 0.3,
    velocity_noise_density: float = 900.0,
    acceleration_noise_density: float = 3000.0,
) -> RootEstimate:
    """Smooth complete identity segments, filling short initialized root gaps.

    Parameters
    ----------
    roots_reference : Tensor
        Floating (T,3) observed roots in a fixed reference frame, in metres.
        Values at zero-confidence rows are ignored.
    seconds : Tensor
        (T,) native acquisition seconds, increasing within each identity segment.
    confidence : Tensor
        (T,) observation quality in [0,1]. Zero means no measurement update.
    segment_ids : Tensor
        (T,) contiguous identity/reference segments; negative rows are excluded.
        Motion and pose-node availability must not define these segments.
    max_gap_s : float
        Maximum internal observation span and terminal prediction age, seconds.
        Internal longer gaps remain unavailable and split the filter state.
    velocity_noise_density, acceleration_noise_density : float
        Continuous CA densities in m²/s³ and m²/s⁵.

    Returns
    -------
    RootEstimate
        Full timeline estimates. Leading gaps before the first observation remain unavailable; internal
        gaps use interpolated measurements and terminal gaps use prediction.
        Recurrence uses the root input dtype; floating outputs retain roots_reference dtype.
    """
    result = unfiltered_root_estimate(roots_reference, confidence)
    result.valid &= segment_ids >= 0
    result.source[~result.valid] = 0
    result.position[~result.valid] = torch.nan
    result.variance[~result.valid] = torch.nan
    result.measurement_variance[~result.valid] = torch.nan
    smoother = PositionKalmanFilterRTS(
        velocity_noise_density, acceleration_noise_density, 2.5e-5
    )
    filter_segment = 0
    for segment in torch.unique_consecutive(segment_ids).tolist():
        if segment < 0:
            continue
        rows = torch.where(segment_ids == segment)[0]
        filtered = smoother.filter_offline_trajectory(
            roots_reference[rows, None],
            seconds[rows],
            confidence[rows] > 0,
            initial_velocity_variance=0.25,
            initial_acceleration_variance=4.0,
            measurement_noise=root_measurement_noise(confidence[rows, None]),
            max_interpolation_span_s=max_gap_s,
            max_prediction_age_s=max_gap_s,
        )
        result.position[rows] = filtered.position[:, 0].to(result.position)
        result.variance[rows] = filtered.variance[:, 0].to(result.variance)
        result.valid[rows] = filtered.valid
        result.measurement_variance[rows] = filtered.measurement_variance[:, 0].to(
            result.measurement_variance
        )
        interpolated = filtered.source == 2
        result.interpolation_endpoints[rows[interpolated]] = rows[
            filtered.interpolation_endpoints[interpolated]
        ]
        mapping = torch.tensor([0, 2, 4, 3], device=rows.device)
        result.source[rows] = mapping[filtered.source]
        # Physical identity and long gaps both delimit independent estimates.
        local = (~filtered.valid).long().cumsum(0) + filter_segment
        result.segment_ids[rows[filtered.valid]] = local[filtered.valid]
        filter_segment = int(local[-1]) + 1
    return result


class RootFilterStream:
    """Causal root state with explicit identity resets and bounded extrapolation.

    Parameters
    ----------
    max_gap_s : float
        Maximum age since the last genuine observation.
    velocity_noise_density, acceleration_noise_density : float
        Continuous CA densities in m²/s³ and m²/s⁵. Defaults retain current tuning.
    """

    def __init__(
        self,
        max_gap_s: float = 0.3,
        velocity_noise_density: float = 900.0,
        acceleration_noise_density: float = 3000.0,
    ) -> None:
        self.max_gap_s = max_gap_s
        self._filter = PositionKalmanStream(
            velocity_noise_density,
            acceleration_noise_density,
            2.5e-5,
            initial_velocity_variance=0.25,
            initial_acceleration_variance=4.0,
            max_prediction_age_s=max_gap_s,
        )
        self._segment = -1
        self._last_observed: float | None = None

    def reset(self) -> None:
        """End the current identity or reference-frame segment."""
        self._filter.reset()
        self._last_observed = None

    def step(
        self, root: Tensor, seconds: float, confidence: Tensor, *, continuous: bool
    ) -> RootEstimate:
        """Update or predict one root without consuming zero-quality payloads.

        Parameters
        ----------
        root : Tensor
            Floating (3,) fixed-reference metres; ignored when confidence is zero.
        seconds : float
            Actual acquisition seconds, increasing within a continuous track.
        confidence : Tensor
            Scalar observation quality in [0,1], on the root dtype/device.
        continuous : bool
            Whether the current row continues the preceding physical target.

        Returns
        -------
        RootEstimate
            Scalar metadata and (3,) position. Initialization starts with the first real observation;
            later missing rows advance a bounded prediction. Recurrence uses the root input dtype;
            returned floating fields retain the root input dtype.
        """
        if not continuous or (
            self._last_observed is not None
            and seconds - self._last_observed > self.max_gap_s + 1e-10
        ):
            self.reset()
        result = unfiltered_root_estimate(root, confidence)
        initialized = bool(self._filter.state.numel())
        current = self._filter.advance(
            root[None] if bool(confidence > 0) else None,
            seconds,
            measurement_noise=root_measurement_noise(confidence)
            if bool(confidence > 0)
            else None,
        )
        if bool(confidence > 0):
            if self._last_observed is None:
                self._segment += 1
            self._last_observed = seconds
        if current is not None:
            result.position = current.position[0].to(root)
            result.valid.fill_(True)
            result.source.fill_(
                (2 if initialized else 1) if bool(confidence > 0) else 3
            )
            result.variance = current.variance[0].to(root)
            result.measurement_variance = current.measurement_variance[0].to(root)
            result.segment_ids.fill_(self._segment)
        return result
