"""Select the whole-hand anchor, rescore each finger and assemble the selected pose."""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from functools import partial

import torch
from torch import Tensor

from ..inputs import ProjectionViews
from ..ops.mano import HandModel, decode_mano_joints
from ..ops.path_solvers.paths import PathResult
from ..ops.path_solvers.viterbi import plan_component_paths, plan_path
from ..ops.projection_score import score_projection
from .candidate_pool import FrameCandidates, ScoredPosePool
from .motion_edges import iter_motion_transitions, prepare_motion_endpoints

__all__ = [
    "select_hand_paths",
    "score_fingers_given_anchor",
    "assemble_selected_pose",
    "HandPathResult",
]


@dataclass(frozen=True, eq=False)
class HandPathResult:
    """Conditional hand paths and their assembled, unfiltered geometry.

    Attributes
    ----------
    anchor_path, finger_paths
        Whole-hand anchor and five paths in index/middle/pinky/ring/thumb order.
        Each path retains its own objective and physical-source diagnostics.
    raw_pose_reference, translation_reference : Tensor
        CPU (T,16,4) local wxyz and (T,3) metres. Failed nodes are NaN.
        Root rotation and translation always come from the anchor candidate.
    """

    anchor_path: PathResult
    finger_paths: tuple[PathResult, ...]
    raw_pose_reference: Tensor
    translation_reference: Tensor


def select_hand_paths(
    hand: HandModel,
    candidate_frames: Sequence[FrameCandidates | None],
    motion_evidence: Sequence[Tensor | None],
    *,
    motion_weight: float,
    bandwidth_rad: float,
    candidate_pair_block_size: int,
    motion_edge_batch_size: int = 16,
    keep_source_scores: bool = False,
    batch_finger_projection: bool = False,
    cache_motion_endpoints: bool = False,
) -> HandPathResult:
    """Select the whole-hand anchor, then five conditional finger paths.

    One compact CPU Motion value or missing-edge marker per incoming row
    is reused by both scoring passes. Rows carry their authorized camera
    evidence until the conditional projection scores have been computed.
    """
    pools = [None if frame is None else frame.pool for frame in candidate_frames]
    incoming_motion = [
        None if edge is None else edge.to(device="cpu", dtype=hand.dtype)
        for edge in motion_evidence
    ]
    transitions_for = partial(
        iter_motion_transitions,
        pools,
        incoming_motion,
        device=hand.device,
        motion_weight=motion_weight,
        bandwidth_rad=bandwidth_rad,
        edge_block_size=candidate_pair_block_size,
        frame_batch_size=motion_edge_batch_size,
        keep_source_scores=keep_source_scores,
        endpoints=(
            prepare_motion_endpoints(
                pools, incoming_motion, hand.device, motion_edge_batch_size
            )
            if cache_motion_endpoints and motion_weight != 0
            else None
        ),
    )

    anchor_projection = [
        None if pool is None else pool.projection_score for pool in pools
    ]
    anchor_path = plan_path(
        anchor_projection,
        transitions_for(component="anchor"),
        motion_weight=motion_weight,
        dtype=hand.dtype,
    )
    finger_projection: list[Tensor | None]
    if batch_finger_projection:
        finger_projection = _score_fingers_by_frame_batch(
            candidate_frames, anchor_path.indices, hand
        )
    else:
        finger_projection = [None] * len(candidate_frames)
        for t, frame in enumerate(candidate_frames):
            if frame is None:
                continue
            pool = frame.pool
            anchor = int(anchor_path.indices[t])
            finger_projection[t] = score_fingers_given_anchor(
                pool.mano_pose_reference,
                pool.mano_pose_reference[anchor],
                pool.root_translation_reference[anchor],
                pool.shape_beta,
                frame.projection_views,
                hand,
            )
    finger_paths = plan_component_paths(
        finger_projection,
        transitions_for(component="fingers"),
        motion_weight=motion_weight,
        components=5,
        dtype=hand.dtype,
    )

    selected_pose_reference = torch.full(
        (len(pools), 16, 4), torch.nan, dtype=hand.dtype
    )
    anchor_root_reference = torch.full((len(pools), 3), torch.nan, dtype=hand.dtype)
    for t, pool in enumerate(pools):
        if pool is None:
            continue
        anchor_index = int(anchor_path.indices[t])
        finger_indices = [int(path.indices[t]) for path in finger_paths]
        selected_pose_reference[t] = assemble_selected_pose(
            pool, anchor_index, finger_indices
        )
        anchor_root_reference[t] = pool.root_translation_reference[anchor_index]
    return HandPathResult(
        anchor_path, finger_paths, selected_pose_reference, anchor_root_reference
    )


# Rotation chains are index/middle/pinky/ring/thumb; geometry is thumb first.
_FINGER_GEOMETRY_STARTS = (5, 9, 17, 13, 1)
_FINGER_PROJECTION_BATCH_SIZE = 8


def _finger_masks(device: torch.device) -> tuple[Tensor, Tensor]:
    slots = torch.arange(16, device=device)
    first_slot = 1 + 3 * torch.arange(5, device=device)[:, None]
    branch = (slots >= first_slot) & (slots < first_slot + 3)
    joints = torch.arange(21, device=device)
    first_joint = torch.tensor(_FINGER_GEOMETRY_STARTS, device=device)[:, None]
    mask = (joints >= first_joint) & (joints < first_joint + 4)
    return branch[:, None, :, None], mask[:, None, :, None, None]


def score_fingers_given_anchor(
    poses: Tensor,
    anchor_pose: Tensor,
    anchor_root: Tensor,
    shape: Tensor,
    views: ProjectionViews,
    hand: HandModel,
    *,
    finger_masks: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """Score one substituted finger at a time using full-hand confidence weights.

    Parameters
    ----------
    poses, anchor_pose : Tensor
        Candidate (...,M,16,4) and selected (...,16,4) MANO wxyz poses.
        The root rotation is in the row's reference frame.
    anchor_root, shape : Tensor
        Reference-frame root translation (...,3) in metres and MANO betas
        (...,10), shared by every trial within a frame.
    views, hand
        Each frame's authorized camera and heatmap observations, and the
        scoring resource. Batched frames share a hand side and view count.
    finger_masks
        Optional pose-slot and heatmap-joint masks reusable on the scoring device.

    Returns
    -------
    Tensor
        CPU (...,5,M) projection supports in index/middle/pinky/ring/thumb order.
    """
    branch, mask = (
        _finger_masks(hand.device) if finger_masks is None else finger_masks
    )
    poses = poses.to(hand.device)
    batch = poses.shape[:-3]
    trials = torch.where(
        branch, poses.unsqueeze(-4), anchor_pose.to(poses)[..., None, None, :, :]
    )
    roots = anchor_root.to(poses)[..., None, None, :].expand(*trials.shape[:-2], 3)
    betas = shape.to(poses).unsqueeze(-2).expand(*batch, 5, -1)
    mano = hand.layer(bool(views.is_right.reshape(-1)[0]))
    joints = decode_mano_joints(mano, trials, roots, betas)

    def per_finger(value: Tensor) -> Tensor:
        return (
            value.to(poses)
            .unsqueeze(len(batch))
            .expand(*batch, 5, *value.shape[len(batch) :])
        )

    heatmaps = views.joint_heatmaps_u8.to(poses).div_(255)
    return score_projection(
        joints,
        per_finger(views.camera_to_reference),
        per_finger(views.camera_parameters),
        per_finger(views.image_to_heatmap),
        heatmaps.unsqueeze(len(batch)) * mask,
        per_finger(views.joint_heatmap_confidence),
        projection_model=hand.projection_model,
    ).cpu()


def _score_fingers_by_frame_batch(
    frames: Sequence[FrameCandidates | None], anchor_indices: Tensor, hand: HandModel
) -> list[Tensor | None]:
    scores: list[Tensor | None] = [None] * len(frames)
    groups: dict[
        tuple[bool, int, torch.Size], list[tuple[int, FrameCandidates]]
    ] = {}
    for t, frame in enumerate(frames):
        if frame is not None:
            views = frame.projection_views
            key = (
                bool(views.is_right[0]),
                len(frame.pool.projection_score),
                views.joint_heatmaps_u8.shape,
            )
            groups.setdefault(key, []).append((t, frame))

    masks = _finger_masks(hand.device)
    for group in groups.values():
        for start in range(0, len(group), _FINGER_PROJECTION_BATCH_SIZE):
            rows = group[start : start + _FINGER_PROJECTION_BATCH_SIZE]
            anchors = [(frame.pool, int(anchor_indices[t])) for t, frame in rows]
            views = ProjectionViews(
                **{
                    field.name: torch.stack(
                        [
                            getattr(frame.projection_views, field.name)
                            for _, frame in rows
                        ]
                    )
                    for field in fields(ProjectionViews)
                }
            )
            batch_scores = score_fingers_given_anchor(
                torch.stack([pool.mano_pose_reference for pool, _ in anchors]),
                torch.stack([pool.mano_pose_reference[i] for pool, i in anchors]),
                torch.stack(
                    [pool.root_translation_reference[i] for pool, i in anchors]
                ),
                torch.stack([pool.shape_beta for pool, _ in anchors]),
                views,
                hand,
                finger_masks=masks,
            )
            for (t, _), value in zip(rows, batch_scores, strict=True):
                scores[t] = value
    return scores


def assemble_selected_pose(
    pool: ScoredPosePool, anchor_index: int, finger_indices: Sequence[int]
) -> Tensor:
    """Return an owned CPU local pose using one source candidate per finger."""
    pose = pool.mano_pose_reference[anchor_index].clone()
    for finger, index in enumerate(finger_indices):
        slots = slice(1 + 3 * finger, 4 + 3 * finger)
        pose[slots] = pool.mano_pose_reference[index, slots]
    return pose
