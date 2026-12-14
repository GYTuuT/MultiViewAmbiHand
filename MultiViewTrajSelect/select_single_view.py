"""Single-view paths with identity-scoped shape and finger filtering."""

from dataclasses import replace

import torch
from torch import Tensor

from common.utils.geometry.rotation_conversions_native import quaternion_to_matrix

from .inputs import SingleViewTrackInputs, SpatialObservations, cast_spatial
from .ops.geometry import mano_factors_to_local
from .ops.mano import HandModel
from .ops.numeric_policy import without_autocast
from .results import TrackResult, assemble_sequence_result
from .steps.candidate_pool import build_sequence_candidates
from .steps.hand_paths import select_hand_paths
from .steps.motion_edges import build_single_view_motion_evidence
from .steps.pose_filtering.offline_filter import estimate_finger_segments
from .steps.shape_calibration import ShapeEstimate, aggregate_offline_shape

__all__ = ["select_single_view_track"]


@torch.no_grad()
@without_autocast
def select_single_view_track(
    inputs: SingleViewTrackInputs,
    hand: HandModel,
    *,
    motion_weight: float = 0.1,
    bandwidth_rad: float = 0.13,
    candidate_pair_block_size: int = 4096,
    candidate_row_batch_size: int = 16,
    motion_edge_batch_size: int = 16,
    resample_copy_count: int = 100,
    resample_interpolation_count: int = 100,
    resampling_seed: int = 43,
) -> TrackResult:
    """Select one source-camera track and smooth its five finger branches.

    Parameters
    ----------
    inputs, hand
        CPU observations and the reusable bilateral decoder. Shape and
        finger filter segments follow physical identity continuity.
    motion_weight, bandwidth_rad, candidate_pair_block_size
        Additive kernel weight, angular bandwidth and candidate-pair bound.
    candidate_row_batch_size, motion_edge_batch_size
        Bounds for candidate construction rows and Motion read/score blocks.
    resample_copy_count, resample_interpolation_count, resampling_seed
        Per-row output budgets and CPU seed.

    Returns
    -------
    TrackResult
        All input rows. The anchor retains the predicted camera root and
        its orientation. Finger gap estimates are available as diagnostics.
    """
    spatial = cast_spatial(inputs, hand.dtype)
    identity = inputs.identity_segment_ids
    betas, shapes = _estimate_identity_shapes(spatial, identity, hand)
    candidate_frames = build_sequence_candidates(
        hand,
        spatial,
        inputs.root_translation_camera.to(dtype=hand.dtype),
        inputs.root_available,
        betas,
        roots_in_reference=False,
        single_view=True,
        resample_copy_count=resample_copy_count,
        resample_interpolation_count=resample_interpolation_count,
        resampling_seed=resampling_seed,
        candidate_row_batch_size=candidate_row_batch_size,
    )
    observed = torch.tensor(
        [row is not None for row in candidate_frames], dtype=torch.bool
    )
    incoming_motion = build_single_view_motion_evidence(
        inputs.read_motion_deltas,
        inputs.pair_valid,
        identity,
        observed,
        motion_edge_batch_size=motion_edge_batch_size,
        device=hand.device,
    )
    hand_paths = select_hand_paths(
        hand,
        candidate_frames,
        incoming_motion,
        motion_weight=motion_weight,
        bandwidth_rad=bandwidth_rad,
        candidate_pair_block_size=candidate_pair_block_size,
        motion_edge_batch_size=motion_edge_batch_size,
        keep_source_scores=True,
    )
    fingers = estimate_finger_segments(
        hand_paths.raw_pose_reference, inputs.seconds.double(), identity, observed
    )
    final_pose = hand_paths.raw_pose_reference.clone()
    identity_root = final_pose.new_zeros((int(observed.sum()), 1, 4))
    identity_root[..., 0] = 1
    factors = torch.cat((identity_root, fingers.quaternion[observed]), dim=1)
    final_pose[observed, 1:] = mano_factors_to_local(quaternion_to_matrix(factors))[
        :, 1:
    ]
    return assemble_sequence_result(
        candidate_frames,
        hand_paths,
        final_pose,
        observed,
        shape_estimates=shapes,
        finger_estimate=fingers,
    )


def _estimate_identity_shapes(
    spatial: SpatialObservations, identity: Tensor, hand: HandModel
) -> tuple[Tensor, list[ShapeEstimate]]:
    betas = spatial.mano_betas.new_full((len(identity), 10), torch.nan)
    estimates = [ShapeEstimate(None, "unavailable", {})] * len(identity)
    for segment in torch.unique_consecutive(identity).tolist():
        rows = torch.where(identity == segment)[0]
        valid = spatial.observation_valid[rows]
        shape = aggregate_offline_shape(
            spatial.mano_betas[rows], valid, spatial.is_right[rows], hand
        )
        if shape.beta is None:
            continue
        betas[rows] = shape.beta
        diagnostics = dict(shape.diagnostics)
        for name in ("observed_indices", "support_indices"):
            addresses = diagnostics[name].copy()
            addresses[:, 0] = rows.numpy()[addresses[:, 0]]
            diagnostics[name] = addresses
        shape = replace(shape, diagnostics=diagnostics)
        for row in rows.tolist():
            estimates[row] = shape
    return betas, estimates
