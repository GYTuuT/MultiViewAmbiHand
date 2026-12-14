"""Assemble measured roots and run offline multiview selection for each hand."""

from collections.abc import Callable
from contextlib import ExitStack
from fractions import Fraction
from functools import partial
from pathlib import Path

import numpy as np
import torch

from common.utils.geometry.camera_models import PinholeCamera
from common.utils.io.h5_store import H5ReadOnlyStore, open_h5_readonly, save_h5_tree
from MultiViewTrajSelect import (
    HandModel,
    MotionDeltaSamples,
    MultiviewTrackInputs,
    TrackResult,
    select_offline_track,
)
from MultiViewTrajSelect.ops.mano import decode_mano_joints
from MultiViewTrajSelect.root_triangulation.root_observations import (
    project_root_observations,
    triangulate_root_observations,
)
from ProjectPathManager import PROJECT_PATH_MANAGER

from ..run import Capture
from .crop import scorer_affine

__all__ = ["select"]


def _motion_at(
    mask: torch.Tensor, root: torch.Tensor, fingers: torch.Tensor, row: int
) -> MotionDeltaSamples:
    views = mask[row]
    return MotionDeltaSamples(
        root_delta=root[row, views].unsqueeze(1),
        root_relative_delta=fingers[row, views].unsqueeze(1),
    )


def _hand_inputs(
    pose_store: H5ReadOnlyStore,
    heatmap_store: H5ReadOnlyStore,
    side: int,
    camera_parameters: torch.Tensor,
    camera_to_reference: torch.Tensor,
    seconds: torch.Tensor,
    segment_ids: torch.Tensor,
) -> tuple[MultiviewTrackInputs, torch.Tensor, torch.Tensor]:
    def read(field: str, *, pose: bool = False) -> torch.Tensor:
        source = pose_store if pose else heatmap_store
        return torch.from_numpy(source.read(field, np.s_[:, :, side]))

    crop_valid = read("valid")
    confidence = read("confidence")
    spatial_valid = crop_valid & (confidence.sum(dim=-1) > 0)
    heatmap = read("heatmap_u8")
    height, width = heatmap.shape[-2:]
    image_to_crop = torch.where(
        crop_valid[..., None, None], read("image_to_crop"), torch.eye(3)
    )
    image_to_heatmap = scorer_affine(image_to_crop, height, width)
    pixel_to_heatmap = scorer_affine(torch.eye(3), height, width)[:, :2].diagonal()
    joint2d = read("joint_crop_px") * pixel_to_heatmap
    root_view_valid = crop_valid & (confidence[..., 0] > 0)
    roots_reference, root_observed, root_quality = triangulate_root_observations(
        joint2d=joint2d,
        confidence=confidence,
        image_to_heatmap=image_to_heatmap,
        camera_parameters=camera_parameters,
        camera_to_reference=camera_to_reference,
        input_valid=root_view_valid,
    )
    pair_valid = read("pair_valid", pose=True)
    pair_valid[1:] &= segment_ids[1:, None] == segment_ids[:-1, None]
    root_delta, finger_delta = (
        read("root_delta_camera", pose=True),
        read("finger_root_delta", pose=True),
    )

    inputs = MultiviewTrackInputs(
        camera_parameters=camera_parameters,
        camera_to_reference=camera_to_reference,
        image_to_heatmap=image_to_heatmap,
        joint_heatmaps_u8=heatmap,
        joint_heatmap_confidence=confidence,
        is_right=torch.full_like(spatial_valid, bool(side)),
        mano_pose_samples=read("pose_samples_camera", pose=True),
        mano_betas=read("mano_betas", pose=True),
        observation_valid=spatial_valid,
        pair_valid=pair_valid,
        seconds=seconds,
        root_segment_ids=segment_ids,
        root_observation_quality=root_quality,
        root_translation_camera=project_root_observations(
            roots_reference, camera_to_reference, dtype=confidence.dtype
        ),
        read_motion_deltas=partial(_motion_at, pair_valid, root_delta, finger_delta),
    )
    return inputs, roots_reference, root_observed


def _hand_result(
    track: TrackResult,
    hand: HandModel,
    side: int,
    reference_to_camera: torch.Tensor,
    inputs: MultiviewTrackInputs,
    roots_reference: torch.Tensor,
    root_observed: torch.Tensor,
) -> dict[str, np.ndarray]:
    root = track.root_estimate
    assert (
        root is not None
    )  # Offline selection always returns its root filter estimate.
    pose_valid = torch.tensor([row.pose_valid for row in track.rows])
    valid = pose_valid & root.valid & track.mano_betas.isfinite().all(dim=-1)
    joints_reference = torch.full((len(track.rows), 21, 3), torch.nan)
    if valid.any():
        joints_reference[valid] = decode_mano_joints(
            hand.layer(bool(side)),
            track.mano_pose_reference[valid, None].to(hand.device),
            root.position[valid, None].to(hand.device),
            track.mano_betas[valid].to(hand.device),
        )[:, 0].cpu()
    joints_camera = (
        torch.einsum(
            "vij,tkj->tvki", reference_to_camera[:, :3, :3], joints_reference
        )
        + reference_to_camera[None, :, None, :3, 3]
    )
    projected, in_front = PinholeCamera.project(
        joints_camera, inputs.camera_parameters
    )
    return {
        "valid": valid.numpy(),
        "pose_valid": pose_valid.numpy(),
        "root_valid": root.valid.numpy(),
        "root_source": root.source.numpy(),
        "root_reference_m": root.position.numpy(),
        "root_observed": root_observed.numpy(),
        "root_observation_reference_m": roots_reference.masked_fill(
            ~root_observed[:, None], torch.nan
        ).numpy(),
        "root_observation_quality": inputs.root_observation_quality.numpy(),
        "mano_pose_reference": track.mano_pose_reference.numpy(),
        "raw_mano_pose_reference": track.path.raw_pose_reference.numpy(),
        "mano_betas": track.mano_betas.numpy(),
        "joints_reference_m": joints_reference.numpy(),
        "projected_joints_px": projected.masked_fill(
            ~in_front[..., None], torch.nan
        ).numpy(),
        "observation_valid": inputs.observation_valid.numpy(),
        "pair_valid": inputs.pair_valid.numpy(),
        "candidate_available": np.array(
            [row.candidate_available for row in track.rows]
        ),
        "anchor_index": track.path.anchor_path.indices.numpy(),
        "anchor_segment_id": track.path.anchor_path.segment_ids.numpy(),
        "anchor_motion_score": track.path.anchor_path.motion_scores.numpy(),
        "finger_index": torch.stack(
            [path.indices for path in track.path.finger_paths], dim=-1
        ).numpy(),
    }


@torch.inference_mode()
def select(
    capture: Capture,
    prediction_path: Path,
    destination: Path,
    device: str,
    progress: Callable[[str], None],
    *,
    heatmap_path: Path | None = None,
    progress_fraction: Callable[[float], None] | None = None,
) -> None:
    """Publish one best track per hand on the original (T,V) capture grid.

    The HDF5 result uses reference metres, local MANO wxyz quaternions
    with a reference-space root rotation, and natural-order joints.
    """
    k, extrinsics = capture.matrices
    seconds = torch.from_numpy(capture.seconds)
    num_times = len(seconds)
    camera_parameters = torch.from_numpy(k).float().expand(num_times, -1, -1, -1)
    camera_to_reference = (
        torch.from_numpy(extrinsics).float().expand(num_times, -1, -1, -1)
    )
    # A real clock discontinuity ends the fixed-reference temporal segment.
    gap_s = max(0.3, 2.5 / float(capture.rate))
    segment_ids = torch.cat(
        (torch.zeros(1, dtype=torch.long), (seconds.diff() > gap_s).long())
    ).cumsum(0)
    hand = HandModel(str(PROJECT_PATH_MANAGER.mano_model_dir), device=device)
    result = {
        "camera_names": capture.names,
        "K": k,
        "camera_to_reference": extrinsics,
        "reference_frame": capture.manifest["reference_frame"],
        "seconds": capture.seconds,
        "camera_seconds": capture.camera_seconds,
        "sample_seconds": [
            float(Fraction(row["time_s"])) for row in capture.samples
        ],
        "source_video_frames": np.array(
            [row["source_frames"] for row in capture.samples]
        ),
        "source_video_pts_s": np.array(
            [
                [float(Fraction(p)) for p in row["source_times_s"]]
                for row in capture.samples
            ]
        ),
        "seconds_segment_id": segment_ids.numpy(),
    }
    reference_to_camera = torch.linalg.inv(torch.from_numpy(extrinsics)).float()
    with ExitStack() as files:
        pose_store = files.enter_context(open_h5_readonly(prediction_path))
        heatmap_store = (
            files.enter_context(open_h5_readonly(heatmap_path))
            if heatmap_path is not None
            else pose_store
        )
        for side, name in enumerate(("left", "right")):
            inputs, roots_reference, root_observed = _hand_inputs(
                pose_store,
                heatmap_store,
                side,
                camera_parameters,
                camera_to_reference,
                seconds,
                segment_ids,
            )
            progress(f"多视角筛选 · {'右手' if side else '左手'}")
            track = select_offline_track(inputs, hand)
            result[name] = _hand_result(
                track,
                hand,
                side,
                reference_to_camera,
                inputs,
                roots_reference,
                root_observed,
            )
            del track, inputs
            if progress_fraction is not None:
                progress_fraction((side + 1) / 2)
    save_h5_tree(destination, result)
