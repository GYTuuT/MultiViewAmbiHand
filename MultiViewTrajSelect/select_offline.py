"""Complete-track multiview selection with root and pose smoothing."""

from typing import Literal

import torch

from .inputs import MultiviewTrackInputs, cast_spatial
from .ops.mano import HandModel
from .ops.numeric_policy import without_autocast
from .results import TrackResult, assemble_sequence_result
from .steps.candidate_pool import build_sequence_candidates
from .steps.hand_paths import select_hand_paths
from .steps.motion_edges import build_sequence_motion_evidence
from .steps.pose_filtering.offline_filter import filter_selected_poses
from .steps.root_filtering import filter_root_sequence
from .steps.shape_calibration import aggregate_offline_shape

__all__ = ["select_offline_track"]


@torch.no_grad()
@without_autocast
def select_offline_track(
    inputs: MultiviewTrackInputs,
    hand: HandModel,
    *,
    motion_weight: float = 0.1,
    outlier_fraction: float = 0.25,
    bandwidth_rad: float = 0.13,
    candidate_pair_block_size: int = 4096,
    candidate_row_batch_size: int = 16,
    motion_edge_batch_size: int = 16,
    resample_copy_count: int = 100,
    resample_interpolation_count: int = 100,
    resampling_seed: int = 43,
    root_filter_enabled: bool = True,
    root_velocity_noise_density: float = 900.0,
    root_acceleration_noise_density: float = 3000.0,
    pose_filter_enabled: bool = True,
    pose_filter_method: Literal["ukf_rts", "gaussian"] = "ukf_rts",
    pose_filter_sigma_s: float = 1 / 30,
    pose_angular_velocity_noise_density: float = 10.0,
    pose_angular_acceleration_noise_density: float = 10.0,
    pose_measurement_noise: float = 1e-3,
) -> TrackResult:
    """Select and filter one multiview hand track using full-segment evidence.

    Parameters
    ----------
    inputs, hand
        CPU measurements and a reusable bilateral decoder. Root and pose
        filters use a stationary reference per segment when enabled.
    motion_weight, outlier_fraction, bandwidth_rad
        Additive edge weight, trimmed view fraction, and kernel width in rad.
    candidate_pair_block_size, candidate_row_batch_size, motion_edge_batch_size
        Bounds for candidate pairs, candidate construction rows and scored edges.
    resample_copy_count, resample_interpolation_count, resampling_seed
        Per-row output budgets and independent CPU resampling seed.
    root_filter_enabled, root_velocity_noise_density, root_acceleration_noise_density
        Enable root KF/RTS, with continuous driving densities in m²/s³ and m²/s⁵.
    pose_filter_enabled, pose_filter_method, pose_filter_sigma_s
        Enable final pose filtering by URTS or symmetric Gaussian in seconds.
    pose_angular_velocity_noise_density, pose_angular_acceleration_noise_density
        Continuous driving densities in rad²/s³ and rad²/s⁵.
    pose_measurement_noise
        Default full-angle variance in rad², overridden by input row variances.

    Returns
    -------
    TrackResult
        CPU rows and paths, including failed rows and filter-recovered poses.
    """
    spatial = cast_spatial(inputs, hand.dtype)
    seconds = inputs.seconds.double()
    hand_shape = aggregate_offline_shape(
        spatial.mano_betas, spatial.observation_valid, spatial.is_right, hand
    )
    root_trajectory = filter_root_sequence(
        inputs.root_translation_camera,
        spatial.camera_to_reference,
        seconds,
        inputs.root_observation_quality,
        inputs.root_segment_ids,
        enabled=root_filter_enabled,
        velocity_noise_density=root_velocity_noise_density,
        acceleration_noise_density=root_acceleration_noise_density,
    )

    count = len(inputs.seconds)
    candidate_frames = build_sequence_candidates(
        hand,
        spatial,
        root_trajectory.position,
        root_trajectory.valid,
        None if hand_shape.beta is None else hand_shape.beta.expand(count, -1),
        roots_in_reference=True,
        single_view=False,
        resample_copy_count=resample_copy_count,
        resample_interpolation_count=resample_interpolation_count,
        resampling_seed=resampling_seed,
        candidate_row_batch_size=candidate_row_batch_size,
    )
    incoming_motion = build_sequence_motion_evidence(
        inputs.read_motion_deltas,
        inputs.pair_valid,
        spatial.camera_to_reference,
        inputs.root_segment_ids,
        outlier_fraction=outlier_fraction,
    )
    cuda_fp32 = hand.device.type == "cuda" and hand.dtype == torch.float32
    hand_paths = select_hand_paths(
        hand,
        candidate_frames,
        incoming_motion,
        motion_weight=motion_weight,
        bandwidth_rad=bandwidth_rad,
        candidate_pair_block_size=candidate_pair_block_size,
        motion_edge_batch_size=motion_edge_batch_size,
        keep_source_scores=False,
        batch_finger_projection=cuda_fp32,
        cache_motion_endpoints=cuda_fp32,
    )

    output_pose_reference, pose_estimate = filter_selected_poses(
        hand_paths.raw_pose_reference,
        seconds,
        inputs.root_segment_ids,
        hand_paths.anchor_path.indices >= 0,
        enabled=pose_filter_enabled,
        method=pose_filter_method,
        sigma_s=pose_filter_sigma_s,
        angular_velocity_noise_density=pose_angular_velocity_noise_density,
        angular_acceleration_noise_density=pose_angular_acceleration_noise_density,
        measurement_noise=pose_measurement_noise,
        measurement_variance=inputs.pose_measurement_variance,
    )
    return assemble_sequence_result(
        candidate_frames,
        hand_paths,
        output_pose_reference,
        pose_estimate.valid,
        shape_estimates=[hand_shape] * count,
        root_estimate=root_trajectory,
        pose_estimate=pose_estimate,
    )
