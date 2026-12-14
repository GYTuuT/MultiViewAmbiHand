"""Build projection-guided candidate pools for a frame or a sequence."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..inputs import (
    ProjectionViews,
    SpatialObservations,
    projection_views,
    take_spatial,
)
from ..ops.geometry import (
    mano_motion_factors,
    transform_points_to_cameras,
    transform_pose_hypotheses_to_reference,
    transform_roots_to_reference,
)
from ..ops.mano import HandModel
from ..ops.projection_score import score_projection
from ..ops.sampling import build_mano_pose_candidates, resample_mano_pose_candidates

__all__ = [
    "ScoredPosePool",
    "FrameCandidates",
    "build_sequence_candidates",
    "build_scored_pose_pool",
]


@dataclass(frozen=True, eq=False)
class ScoredPosePool:
    """CPU poses, geometry context and scores for the temporal path graph.

    Poses (...,C,16,4) and roots (...,C,3) are in reference coordinates.
    ``shape_beta`` (...,10) is the shared MANO shape, distinct from the
    per-view input ``mano_betas``. Root/root-relative factors (...,C,16,3,3)
    feed Motion scoring; projection scores (...,C) supply the graph's unary
    support.
    """

    mano_pose_reference: Tensor
    root_translation_reference: Tensor
    shape_beta: Tensor
    motion_factors: Tensor
    projection_score: Tensor

    def frame(self, index: int) -> "ScoredPosePool":
        """Extract one frame without copying storage."""
        return ScoredPosePool(
            self.mano_pose_reference[index],
            self.root_translation_reference[index],
            self.shape_beta[index],
            self.motion_factors[index],
            self.projection_score[index],
        )


@dataclass(frozen=True, eq=False)
class FrameCandidates:
    """Numeric candidates and aligned view evidence for conditional finger scoring."""

    pool: ScoredPosePool
    projection_views: ProjectionViews


def build_scored_pose_pool(
    hand: HandModel,
    observations: SpatialObservations,
    roots_camera: Tensor,
    shared_betas: Tensor | None,
    *,
    resample_copy_count: int,
    resample_interpolation_count: int,
    resampling_seed: int,
    single_view: bool = False,
) -> ScoredPosePool:
    """Construct scored and resampled candidates for one row or a uniform batch.

    Spatial evidence is already sliced to the authorized view order. The
    first-stage budgets and random order follow the selected view regime.
    Output poses, roots, projection scores and Motion factors reside on CPU.
    """
    device = hand.device
    mano = hand.layer(bool(observations.is_right.reshape(-1)[0]))
    camera_to_reference = observations.camera_to_reference.to(device)
    camera_parameters = observations.camera_parameters.to(device)
    image_to_heatmap = observations.image_to_heatmap.to(device)
    heatmaps = observations.joint_heatmaps_u8.to(device)
    heatmaps = heatmaps.to(dtype=hand.dtype).div_(255)
    joint_confidence = observations.joint_heatmap_confidence.to(device)
    shape = (
        observations.mano_betas.to(device).mean(dim=-2)
        if shared_betas is None
        else shared_betas.to(device)
    )
    poses_reference = transform_pose_hypotheses_to_reference(
        observations.mano_pose_samples.to(device), camera_to_reference
    )
    roots_reference = transform_roots_to_reference(
        roots_camera.to(device), camera_to_reference
    )

    initial = build_mano_pose_candidates(
        poses_reference,
        roots_reference,
        mano=mano,
        mano_shape=shape,
        num_candidates_from_origin=None if single_view else 500,
        num_candidates_from_interpolation=0 if single_view else 500,
        seed=42,
    )
    initial_scores = score_projection(
        initial.joints_reference,
        camera_to_reference,
        camera_parameters,
        image_to_heatmap,
        heatmaps,
        joint_confidence,
        projection_model=hand.projection_model,
    )
    resampled = resample_mano_pose_candidates(
        initial,
        initial_scores,
        mano=mano,
        mano_shape=shape,
        num_candidates_from_origin=resample_copy_count,
        num_candidates_from_interpolation=resample_interpolation_count,
        seed=resampling_seed,
    )
    pool = resampled.candidates
    copied_scores = initial_scores.gather(-1, resampled.copied_indices)
    interpolation_scores = initial_scores[..., :0]
    if resample_interpolation_count:
        interpolation_scores = score_projection(
            pool.joints_reference[..., resample_copy_count:, :, :],
            camera_to_reference,
            camera_parameters,
            image_to_heatmap,
            heatmaps,
            joint_confidence,
            projection_model=hand.projection_model,
        )
    return ScoredPosePool(
        pool.pose_reference.cpu(),
        pool.translation_reference.cpu(),
        shape.cpu(),
        mano_motion_factors(pool.pose_reference).cpu(),
        torch.cat((copied_scores, interpolation_scores), dim=-1).cpu(),
    )


def build_sequence_candidates(
    hand: HandModel,
    observations: SpatialObservations,
    root_translation: Tensor,
    root_available: Tensor,
    shared_betas: Tensor | None,
    *,
    roots_in_reference: bool,
    single_view: bool,
    resample_copy_count: int,
    resample_interpolation_count: int,
    resampling_seed: int,
    candidate_row_batch_size: int,
) -> list[FrameCandidates | None]:
    """Group rows by hand side and authorized physical views before decoding.

    Roots are (T,3) reference metres or (T,V,3) camera metres as specified
    by roots_in_reference. Shared betas (T,10) may be absent for view means.
    The full timeline retains missing rows, which have no candidate pool.
    """
    rows: list[FrameCandidates | None] = [None] * len(root_available)
    groups: dict[tuple[bool, tuple[int, ...]], list[int]] = {}
    min_views = 1 if single_view else 2
    for row in torch.where(root_available)[0].tolist():
        views = torch.where(observations.observation_valid[row])[0]
        if len(views) < min_views:
            continue
        key = bool(observations.is_right[row, views[0]]), tuple(views.tolist())
        groups.setdefault(key, []).append(row)

    for (_, view_order), indices in groups.items():
        views = torch.tensor(view_order)
        for start in range(0, len(indices), candidate_row_batch_size):
            batch_rows = indices[start : start + candidate_row_batch_size]
            times = torch.tensor(batch_rows)
            index = times[:, None], views
            spatial = take_spatial(observations, index)
            cameras = spatial.camera_to_reference.to(hand.device)
            roots_camera = (
                transform_points_to_cameras(
                    root_translation[times].to(cameras), cameras
                )
                if roots_in_reference
                else root_translation[index]
            )
            candidates = build_scored_pose_pool(
                hand,
                spatial,
                roots_camera,
                None if shared_betas is None else shared_betas[times],
                resample_copy_count=resample_copy_count,
                resample_interpolation_count=resample_interpolation_count,
                resampling_seed=resampling_seed,
                single_view=single_view,
            )
            for offset, row in enumerate(batch_rows):
                rows[row] = FrameCandidates(
                    candidates.frame(offset),
                    projection_views(
                        observations, snapshot=False, index=(row, views)
                    ),
                )
    return rows
