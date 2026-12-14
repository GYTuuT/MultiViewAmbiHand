"""Causal roots, two fixed-lag selection passes and committed-pose filtering."""

from collections import deque
from dataclasses import dataclass
from typing import Literal, cast

import torch
from torch import Tensor

from common.utils.geometry.camera_models import PinholeCamera, ProjectionModel
from common.utils.geometry.rotation_conversions_native import quaternion_to_matrix

from .inputs import (
    OnlineRowInputs,
    ProjectionViews,
    cast_spatial,
    projection_views,
    take_spatial,
)
from .ops.geometry import mano_factors_to_local, transform_points_to_cameras
from .ops.mano import HandModel
from .ops.numeric_policy import without_autocast
from .ops.path_solvers.fixed_lag import FixedLagFingerPaths, FixedLagViterbi
from .ops.path_solvers.paths import PathCommit
from .results import RowSelection
from .steps.candidate_pool import ScoredPosePool, build_scored_pose_pool
from .steps.hand_paths import assemble_selected_pose, score_fingers_given_anchor
from .steps.motion_edges import (
    build_incoming_motion_evidence,
    score_incoming_hand_motion,
)
from .steps.pose_filtering.online_filter import CausalPoseFilter
from .steps.root_filtering import (
    RootEstimate,
    RootFilterStream,
    unfiltered_root_estimate,
)
from .steps.shape_calibration import AdaptiveShapeStream, ShapeEstimate

__all__ = ["OnlineTrackSelector"]


@dataclass(eq=False)
class _PendingFrame:
    """One buffered input row awaiting anchor and finger commitment."""

    frame_index: int
    seconds: float
    root_segment_id: int
    root_estimate: RootEstimate
    pose_measurement_variance: Tensor | None
    shape: ShapeEstimate
    pool: ScoredPosePool | None
    projection_views: ProjectionViews | None
    incoming_finger_scores: Tensor | None
    anchor: PathCommit | None = None


class OnlineTrackSelector:
    """Select one physical hand stream with two stages of fixed-lag commitment.

    Parameters
    ----------
    mano_model_path : str
        Directory containing the left and right MANO assets.
    device, dtype, projection_model
        Candidate compute device, float32/float64 and the camera model.
    mano_backend : {"torch", "native"}
        MANO backend for candidate and conditional finger joint decoding.
    lag_frames
        Lookahead of each DP pass. A continuous row normally releases at 2L.
    motion_weight, outlier_fraction, bandwidth_rad, candidate_pair_block_size
        Motion objective weight, trim fraction, angular kernel width, and
        bound on candidate pairs scored together.
    resample_copy_count, resample_interpolation_count, resampling_seed
        Output candidate budgets and local CPU RNG seed.
    root_filter_enabled, pose_filter_enabled
        Enable causal filtering. Filtered segments use a stationary reference.
    pose_filter_method, pose_filter_sigma_s
        Causal UKF or trailing Gaussian filter with width in seconds.
    pose_angular_velocity_noise_density, pose_angular_acceleration_noise_density
        Continuous driving densities in rad²/s³ and rad²/s⁵.
    pose_measurement_noise
        Default full-angle rotation variance in rad².

    Notes
    -----
    View buffers are released at anchor commitment. Candidate rows remain
    until finger commitment. The previous input camera rotations have their
    own one-row lifetime for Motion alignment, including at zero lag.
    """

    def __init__(
        self,
        mano_model_path: str,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        projection_model: ProjectionModel = PinholeCamera,
        mano_backend: Literal["torch", "native"] = "native",
        lag_frames: int = 3,
        motion_weight: float = 0.1,
        outlier_fraction: float = 0.25,
        bandwidth_rad: float = 0.13,
        candidate_pair_block_size: int = 4096,
        resample_copy_count: int = 100,
        resample_interpolation_count: int = 100,
        resampling_seed: int = 43,
        root_filter_enabled: bool = True,
        pose_filter_enabled: bool = True,
        pose_filter_method: Literal["ukf_rts", "gaussian"] = "ukf_rts",
        pose_filter_sigma_s: float = 1 / 30,
        pose_angular_velocity_noise_density: float = 10.0,
        pose_angular_acceleration_noise_density: float = 10.0,
        pose_measurement_noise: float = 1e-3,
    ) -> None:
        self._hand = HandModel(
            mano_model_path,
            device=device,
            dtype=dtype,
            projection_model=projection_model,
            mano_backend=mano_backend,
        )
        self._lag_frames = lag_frames
        self._motion_weight = motion_weight
        self._outlier_fraction = outlier_fraction
        self._bandwidth_rad = bandwidth_rad
        self._candidate_pair_block_size = candidate_pair_block_size
        self._resample_copy_count = resample_copy_count
        self._resample_interpolation_count = resample_interpolation_count
        self._resampling_seed = resampling_seed
        self._root_filter_enabled = root_filter_enabled
        self._root = RootFilterStream()
        self._pose = CausalPoseFilter(
            enabled=pose_filter_enabled,
            method=pose_filter_method,
            sigma_s=pose_filter_sigma_s,
            angular_velocity_noise_density=pose_angular_velocity_noise_density,
            angular_acceleration_noise_density=pose_angular_acceleration_noise_density,
            measurement_noise=pose_measurement_noise,
        )
        self._pending: deque[_PendingFrame] = deque()
        self.reset()

    @property
    def dtype(self) -> torch.dtype:
        """Floating computation and result precision."""
        return self._hand.dtype

    @property
    def device(self) -> torch.device:
        """Candidate decoding and Motion scoring device."""
        return self._hand.device

    def reset(self) -> None:
        """Start a physical track, discarding pending rows and calibration."""
        self._anchor_path = FixedLagViterbi(
            lag_frames=self._lag_frames,
            k=1,
            motion_weight=self._motion_weight,
            dtype=self.dtype,
        )

        self._finger_paths = FixedLagFingerPaths(
            lag_frames=self._lag_frames,
            motion_weight=self._motion_weight,
            dtype=self.dtype,
        )
        self._root.reset()
        self._pose.reset()
        self._pending.clear()
        self._previous_candidates: ScoredPosePool | None = None
        self._previous_motion_endpoint: Tensor | None = None
        self._previous_camera_rotations: Tensor | None = None
        self._previous_segment_id: int | None = None
        self._shape_stream: AdaptiveShapeStream | None = None
        self._next_frame_index = 0

    @torch.no_grad()
    @without_autocast
    def push(self, inputs: OnlineRowInputs) -> list[RowSelection]:
        """Consume a row and return its newly committed, ordered results.

        Parameters
        ----------
        inputs : OnlineRowInputs
            CPU measurements in fixed track camera order. Tensors needed
            after this call are owned by the selector.

        Returns
        -------
        list[RowSelection]
            Irreversible releases. A boundary may release several rows.
        """
        observations = cast_spatial(inputs, self.dtype)
        views = torch.where(observations.observation_valid)[0]
        spatial = take_spatial(observations, views)
        shape = self._update_shape(
            spatial.mano_betas, spatial.is_right, inputs.seconds
        )

        continuous = inputs.root_segment_id == self._previous_segment_id
        observed_root_reference = inputs.root_reference.to(
            device="cpu", dtype=self.dtype
        ).clone()
        quality = inputs.root_observation_quality.to(observed_root_reference)
        root = (
            self._root.step(
                observed_root_reference,
                inputs.seconds,
                quality,
                continuous=continuous,
            )
            if self._root_filter_enabled
            else unfiltered_root_estimate(observed_root_reference, quality)
        )

        candidates = None
        projection = None
        if bool(root.valid) and len(views) >= 2:
            roots_camera = transform_points_to_cameras(
                root.position.to(spatial.mano_pose_samples),
                spatial.camera_to_reference.to(spatial.mano_pose_samples),
            )
            candidates = build_scored_pose_pool(
                self._hand,
                spatial,
                roots_camera,
                shape.beta,
                resample_copy_count=self._resample_copy_count,
                resample_interpolation_count=self._resample_interpolation_count,
                resampling_seed=self._resampling_seed,
            )
            projection = projection_views(spatial, snapshot=True)

        camera_rotations = observations.camera_to_reference[:, :3, :3]
        consensus = build_incoming_motion_evidence(
            inputs.motion_deltas,
            inputs.pair_valid,
            self._previous_camera_rotations,
            camera_rotations,
            outlier_fraction=self._outlier_fraction,
        )
        previous = self._previous_candidates if continuous else None
        anchor_edge, finger_scores, current_endpoint = score_incoming_hand_motion(
            previous,
            candidates,
            consensus,
            self._previous_motion_endpoint,
            motion_weight=self._motion_weight,
            device=self.device,
            bandwidth_rad=self._bandwidth_rad,
            candidate_pair_block_size=self._candidate_pair_block_size,
        )

        variance = inputs.pose_measurement_variance
        self._pending.append(
            _PendingFrame(
                frame_index=self._next_frame_index,
                seconds=inputs.seconds,
                root_segment_id=inputs.root_segment_id,
                root_estimate=root,
                pose_measurement_variance=None
                if variance is None
                else variance.to(dtype=self.dtype).clone(),
                shape=shape,
                pool=candidates,
                projection_views=projection,
                incoming_finger_scores=finger_scores,
            )
        )
        self._next_frame_index += 1
        self._previous_candidates = candidates
        self._previous_motion_endpoint = current_endpoint
        self._previous_segment_id = inputs.root_segment_id
        self._previous_camera_rotations = camera_rotations.clone()
        anchors = self._anchor_path.push(
            None if candidates is None else candidates.projection_score, anchor_edge
        )
        return self._advance_fingers(anchors)

    def _advance_fingers(self, anchors: list[PathCommit]) -> list[RowSelection]:
        """Rescore five fingers at each committed anchor and release completed rows."""
        rows = []
        for anchor in anchors:
            row = self._pending[anchor.row_index - self._pending[0].frame_index]
            row.anchor = anchor
            finger_projection_scores = None
            if row.pool is not None and row.projection_views is not None:
                pool = row.pool
                finger_projection_scores = score_fingers_given_anchor(
                    pool.mano_pose_reference,
                    pool.mano_pose_reference[anchor.candidate_index],
                    pool.root_translation_reference[anchor.candidate_index],
                    pool.shape_beta,
                    row.projection_views,
                    self._hand,
                )
            row.projection_views = None
            scores = row.incoming_finger_scores
            row.incoming_finger_scores = None
            fingers = self._finger_paths.push(finger_projection_scores, scores)
            rows.extend(self._emit_frames(fingers))
        return rows

    def _emit_frames(
        self, commits: list[tuple[PathCommit, ...]]
    ) -> list[RowSelection]:
        """Assemble, filter and emit one result per fully committed pending row."""
        release_frame_index = self._next_frame_index - 1
        rows = []
        for fingers in commits:
            row = self._pending.popleft()
            # The finger streams only receive rows after their anchor commits.
            anchor = cast(PathCommit, row.anchor)
            selected_pose_reference = None
            anchor_root_reference = torch.full((3,), torch.nan, dtype=self.dtype)
            if row.pool is not None:
                selected_pose_reference = assemble_selected_pose(
                    row.pool,
                    anchor.candidate_index,
                    [finger.candidate_index for finger in fingers],
                )
                anchor_root_reference = row.pool.root_translation_reference[
                    anchor.candidate_index
                ]
            filtered_rotation = self._pose.advance(
                selected_pose_reference,
                row.seconds,
                row.root_segment_id,
                row.pose_measurement_variance,
            )
            output_pose_reference = torch.empty(0, dtype=self.dtype)
            if filtered_rotation is not None:
                output_pose_reference = (
                    selected_pose_reference.clone()
                    if not self._pose.enabled and selected_pose_reference is not None
                    else mano_factors_to_local(
                        quaternion_to_matrix(filtered_rotation.quaternion)
                    )
                )
            rows.append(
                RowSelection(
                    anchor_choice=anchor,
                    finger_choices=fingers,
                    release_row_index=release_frame_index,
                    candidates=row.pool,
                    raw_mano_pose_reference=(
                        torch.full((16, 4), torch.nan, dtype=self.dtype)
                        if selected_pose_reference is None
                        else selected_pose_reference
                    ),
                    mano_pose_reference=output_pose_reference,
                    anchor_root_translation_reference=anchor_root_reference,
                    pose_valid=filtered_rotation is not None
                    and bool(filtered_rotation.valid),
                    root_estimate=row.root_estimate,
                    pose_estimate=filtered_rotation,
                    finger_estimate=None,
                    shape_estimate=row.shape,
                )
            )
        return rows

    def _update_shape(
        self, betas: Tensor, sides: Tensor, seconds: float
    ) -> ShapeEstimate:
        if self._shape_stream is None and len(sides):
            self._shape_stream = AdaptiveShapeStream(
                self._hand.shape_metric(bool(sides[0]))
            )
        if self._shape_stream is None:
            return ShapeEstimate(None, "unavailable", {})
        return self._shape_stream.step(betas, seconds, self._next_frame_index)

    @torch.no_grad()
    @without_autocast
    def flush(self) -> list[RowSelection]:
        """Release the suffix and reset temporal state while retaining shape."""
        rows = self._advance_fingers(self._anchor_path.flush())
        rows.extend(self._emit_frames(self._finger_paths.flush()))
        self._previous_candidates = None
        self._previous_motion_endpoint = None
        self._previous_camera_rotations = None
        self._previous_segment_id = None
        self._root.reset()
        self._pose.reset()
        return rows
