"""CPU observations and timeline inputs for temporal MANO selection."""

from collections.abc import Callable
from dataclasses import dataclass, fields

import torch
from torch import Tensor

__all__ = [
    "ProjectionViews",
    "SpatialObservations",
    "MotionDeltaSamples",
    "MultiviewTrackInputs",
    "OnlineRowInputs",
    "SingleViewTrackInputs",
    "cast_spatial",
    "take_spatial",
    "projection_views",
]


@dataclass(frozen=True, eq=False, kw_only=True)
class ProjectionViews:
    """Camera and heatmap evidence in matching physical view order.

    Leading dimensions may include time or a batch before the view axis.
    Intrinsics are (...,V,3,3) for pinhole or (...,V,6) for Double Sphere.
    Camera transforms (...,V,4,4) map camera metres to the row reference.
    The affine maps native image pixels to the scorer's [0,W] × [0,H] grid.
    Heatmaps (...,V,21,H,W) are uint8 in MANO natural joint order.
    Confidence (...,V,21) supplies nonnegative projection weights.
    """

    camera_parameters: Tensor
    image_to_heatmap: Tensor
    joint_heatmaps_u8: Tensor
    joint_heatmap_confidence: Tensor
    camera_to_reference: Tensor
    is_right: Tensor


@dataclass(frozen=True, eq=False, kw_only=True)
class SpatialObservations(ProjectionViews):
    """Raw per-view MANO hypotheses, shape measurements and authorization.

    Poses (...,V,S,16,4) use wxyz, with camera-global root followed by
    parent-local finger slots in MANO parameter order. Betas (...,V,10) and
    the Boolean spatial mask (...,V) share the same physical view order.
    The Motion edge mask is supplied independently by the caller.
    """

    mano_pose_samples: Tensor
    mano_betas: Tensor
    observation_valid: Tensor


@dataclass(frozen=True, eq=False, kw_only=True)
class MotionDeltaSamples:
    """Source-camera root increments and cumulative root-relative increments.

    The default axes are (E,1,4) for root and (E,1,15,4) for fingers, in
    wxyz and MANO parameter order. Sparse E follows the true physical-view
    entries of the caller's edge mask in ascending order. Block readers use
    (B,V,1,4) and (B,V,1,15,4) in request and physical-view order.
    """

    root_delta: Tensor
    root_relative_delta: Tensor


@dataclass(frozen=True, eq=False, kw_only=True)
class MultiviewTrackInputs(SpatialObservations):
    """CPU multiview observations for one production offline track.

    All spatial tensors lead with (T,V). Camera roots (T,V,3) are metre
    expressions of the same per-row measurement. Quality (T,) is zero at
    missing measurements. Root segment IDs (T,) are adapter-owned, with
    one contiguous run per ID. Seconds (T,) use the native float64 clock.
    The Motion reader returns the authorized sparse row for pair_valid[T,V].
    Variance, if provided, is (T,16) in full-angle rad².
    """

    root_translation_camera: Tensor
    root_observation_quality: Tensor
    root_segment_ids: Tensor
    seconds: Tensor
    pair_valid: Tensor
    read_motion_deltas: Callable[[int], MotionDeltaSamples]
    pose_measurement_variance: Tensor | None = None


@dataclass(frozen=True, eq=False, kw_only=True)
class OnlineRowInputs(SpatialObservations):
    """One online row ordered by the track's fixed physical camera axis.

    Root is (3,) reference metres. Its quality is a scalar tensor in [0,1].
    Segment ID gates filtering and path continuity. Pair validity (V,)
    addresses both endpoint camera arrays independently of the spatial
    mask. The first row has no incoming Motion. Optional rotation variance
    is (16,) in full-angle rad².
    """

    root_reference: Tensor
    root_observation_quality: Tensor
    root_segment_id: int
    seconds: float
    pair_valid: Tensor
    motion_deltas: MotionDeltaSamples | None
    pose_measurement_variance: Tensor | None = None


@dataclass(frozen=True, eq=False, kw_only=True)
class SingleViewTrackInputs(SpatialObservations):
    """CPU single-view observations, in the source camera reference.

    The view dimension has size one and the camera transforms are identity.
    Root predictions (T,1,3) are in metres, with a separate (T,) availability
    mask. Identity segments drive shape and finger filtering. The Motion
    reader accepts CPU row indices and returns matching blocks in source order.
    """

    root_translation_camera: Tensor
    root_available: Tensor
    identity_segment_ids: Tensor
    seconds: Tensor
    pair_valid: Tensor
    read_motion_deltas: Callable[[Tensor], MotionDeltaSamples]


def cast_spatial(
    observations: SpatialObservations, dtype: torch.dtype
) -> SpatialObservations:
    """Cast only floating spatial observations to the selector dtype."""
    values = {}
    for field in fields(SpatialObservations):
        value = getattr(observations, field.name)
        values[field.name] = (
            value.to(dtype=dtype) if value.is_floating_point() else value
        )
    return SpatialObservations(**values)


def take_spatial(
    observations: SpatialObservations, index: Tensor | tuple[Tensor, Tensor]
) -> SpatialObservations:
    """Gather every spatial field with the same row/view indices."""
    return SpatialObservations(
        **{
            field.name: getattr(observations, field.name)[index]
            for field in fields(SpatialObservations)
        }
    )


def projection_views(
    observations: SpatialObservations,
    *,
    snapshot: bool,
    index: tuple[int, Tensor] | None = None,
) -> ProjectionViews:
    """Extract projection evidence, owning its CPU buffers for online rows."""
    values = {
        field.name: getattr(observations, field.name)
        for field in fields(ProjectionViews)
    }
    if index is not None:
        values = {name: value[index] for name, value in values.items()}
    if snapshot:
        values = {name: value.cpu().clone() for name, value in values.items()}
    return ProjectionViews(**values)
