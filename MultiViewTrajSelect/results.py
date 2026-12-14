"""Final row values and shared result assembly."""

from collections.abc import Sequence
from dataclasses import dataclass

from torch import Tensor

from common.utils.filtering.rotation3d_kalman import RotationEstimate

from .ops.path_solvers.paths import PathCommit, PathResult
from .steps.candidate_pool import FrameCandidates, ScoredPosePool
from .steps.hand_paths import HandPathResult
from .steps.root_filtering import RootEstimate
from .steps.shape_calibration import ShapeEstimate

__all__ = ["RowSelection", "TrackResult", "assemble_sequence_result"]


@dataclass(frozen=True, eq=False)
class RowSelection:
    """Final row geometry and independent candidate/filter availability.

    Local wxyz poses use the reference for the root rotation and parent
    axes for fingers. The anchor translation is in reference metres.
    Whole-pose and finger filters have separate diagnostics. Offline rows
    release at the final input row, and online rows at the latest seen row.
    """

    anchor_choice: PathCommit
    finger_choices: tuple[PathCommit, ...]
    release_row_index: int
    candidates: ScoredPosePool | None
    raw_mano_pose_reference: Tensor
    mano_pose_reference: Tensor
    anchor_root_translation_reference: Tensor
    pose_valid: bool
    root_estimate: RootEstimate | None
    pose_estimate: RotationEstimate | None
    finger_estimate: RotationEstimate | None
    shape_estimate: ShapeEstimate | None

    @property
    def row_index(self) -> int:
        """Position in the input track."""
        return self.anchor_choice.row_index

    @property
    def candidate_available(self) -> bool:
        """Whether this input row supported a candidate pool."""
        return self.candidates is not None


@dataclass(frozen=True, eq=False)
class TrackResult:
    """Rows, compact path diagnostics and CPU estimates.

    Pose arrays are (T,16,4) in wxyz. Betas (T,10) mark unavailable
    shapes with NaN. Optional estimates retain their whole-track axes.
    """

    rows: list[RowSelection]
    path: HandPathResult
    mano_pose_reference: Tensor
    mano_betas: Tensor
    root_estimate: RootEstimate | None
    pose_estimate: RotationEstimate | None
    finger_estimate: RotationEstimate | None


def _choice(path: PathResult, row: int) -> PathCommit:
    return PathCommit(
        row,
        int(path.indices[row]),
        int(path.segment_ids[row]),
        float(path.motion_scores[row]),
        path.motion_per_view[row],
    )


def _rotation_at(
    estimate: RotationEstimate | None, row: int
) -> RotationEstimate | None:
    if estimate is None:
        return None
    return RotationEstimate(
        estimate.quaternion[row],
        estimate.covariance[row],
        estimate.valid[row],
        estimate.source[row],
        estimate.measurement_variance[row],
        estimate.interpolation_endpoints[row],
        estimate.smoothed,
    )


def _root_at(estimate: RootEstimate | None, row: int) -> RootEstimate | None:
    if estimate is None:
        return None
    return RootEstimate(
        estimate.position[row],
        estimate.valid[row],
        estimate.source[row],
        estimate.variance[row],
        estimate.segment_ids[row],
        estimate.measurement_variance[row],
        estimate.interpolation_endpoints[row],
    )


def assemble_sequence_result(
    candidate_frames: Sequence[FrameCandidates | None],
    path: HandPathResult,
    poses_reference: Tensor,
    pose_valid: Tensor,
    *,
    shape_estimates: Sequence[ShapeEstimate] | None = None,
    root_estimate: RootEstimate | None = None,
    pose_estimate: RotationEstimate | None = None,
    finger_estimate: RotationEstimate | None = None,
) -> TrackResult:
    """Retain every timeline row and expose path and filter diagnostics."""
    rows = []
    mano_betas = poses_reference.new_full((len(candidate_frames), 10), float("nan"))
    for t, frame in enumerate(candidate_frames):
        pool = None if frame is None else frame.pool
        shape = None if shape_estimates is None else shape_estimates[t]
        if shape is not None and shape.beta is not None:
            mano_betas[t] = shape.beta
        elif pool is not None:
            mano_betas[t] = pool.shape_beta
        rows.append(
            RowSelection(
                anchor_choice=_choice(path.anchor_path, t),
                finger_choices=tuple(
                    _choice(finger, t) for finger in path.finger_paths
                ),
                release_row_index=len(candidate_frames) - 1,
                candidates=pool,
                raw_mano_pose_reference=path.raw_pose_reference[t],
                mano_pose_reference=poses_reference[t],
                anchor_root_translation_reference=path.translation_reference[t],
                pose_valid=bool(pose_valid[t]),
                root_estimate=_root_at(root_estimate, t),
                pose_estimate=_rotation_at(pose_estimate, t),
                finger_estimate=_rotation_at(finger_estimate, t),
                shape_estimate=shape,
            )
        )
    return TrackResult(
        rows,
        path,
        poses_reference,
        mano_betas,
        root_estimate,
        pose_estimate,
        finger_estimate,
    )
