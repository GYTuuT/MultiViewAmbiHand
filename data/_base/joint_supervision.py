"""Image support and final supervision validity for model samples."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

__all__ = [
    "complete_hand_annotation_valid",
    "in_image_joint_2d_targets",
    "joint_image_support",
    "joints_inside_image",
    "joints_outside_image",
]


def _outside_rectangle(joint_uv_px, image_hw):
    height, width = image_hw
    return ((joint_uv_px < 0) | (joint_uv_px >= (width, height))).any(axis=-1)


def joints_outside_image(
    joint_uv_px: NDArray[np.floating], image_hw: tuple[int, int]
) -> NDArray[np.bool_]:
    """Mark finite joint pixels outside the half-open image rectangle."""
    return np.isfinite(joint_uv_px).all(axis=-1) & _outside_rectangle(
        joint_uv_px, image_hw
    )


def joints_inside_image(
    joint_uv_px: NDArray[np.floating], image_hw: tuple[int, int]
) -> NDArray[np.bool_]:
    """Select finite (x, y) pixels inside a half-open (height, width) canvas."""
    return np.isfinite(joint_uv_px).all(axis=-1) & ~_outside_rectangle(
        joint_uv_px, image_hw
    )


def joint_image_support(
    joints_camera: NDArray[np.floating],
    joint_uv_px: NDArray[np.floating],
    image_hw: tuple[int, int],
) -> NDArray[np.bool_]:
    """Select finite, positive-depth camera points projected inside an image."""
    return (
        joints_inside_image(joint_uv_px, image_hw)
        & np.isfinite(joints_camera).all(axis=-1)
        & (joints_camera[..., 2] > 0)
    )


def uncropped_joint_image_support(
    frame: Mapping[str, Any], image_hw: tuple[int, int]
) -> NDArray[np.bool_]:
    """Combine the warp input canvas with any earlier image-domain support."""
    support = joints_inside_image(frame["joint2d"], image_hw)
    if "source_image_joint_support" in frame:
        support &= frame["source_image_joint_support"]
    return support


def _source_hand_usable(frame: Mapping[str, Any]) -> bool:
    return bool(
        frame.get("source_hand_annotation_valid", True)
        and frame.get("dataset_hand_usable", True)
    )


def complete_hand_annotation_valid(
    joint_annotation_valid: NDArray[np.bool_],
    pose_annotation_valid: NDArray[np.bool_],
) -> bool:
    """Require all source labels when a dataset supervises only complete poses."""
    return bool(joint_annotation_valid.all() and pose_annotation_valid.all())


def build_hand_and_joint_masks(
    sample: Mapping[str, Tensor],
    frame: Mapping[str, Any],
    proj_K: Tensor,
    joint_image_supported: NDArray[np.bool_],
) -> dict[str, Tensor]:
    """Build the final hand and joint masks for one transformed model sample.

    The frame supplies optional native annotation masks and source eligibility.
    The sample supplies the actual targets before numerical placeholder handling.
    ``joint_image_supported`` combines membership of all applicable canvases.
    """
    hand_valid = torch.isfinite(proj_K).all() & _source_hand_usable(frame)
    for key in (
        "root_rmt",
        "hand_rmt",
        "hand_shape",
        "hand_trans",
        "root_depth",
        "multi_rmt",
        "multi_depth",
        "vert3d",
    ):
        if key in sample:
            hand_valid = hand_valid & torch.isfinite(sample[key]).all()
    hand_valid = hand_valid & (sample["root_depth"] > 0).all()
    if "multi_depth" in sample:
        hand_valid = hand_valid & (sample["multi_depth"] > 0).all()

    joints_camera = sample["joint3d"]
    heatmap_valid = (
        hand_valid
        & torch.isfinite(sample["joint2d"]).all(dim=-1)
        & torch.isfinite(joints_camera).all(dim=-1)
        & (joints_camera[..., 2] > 0)
    )
    if "source_joint_annotation_valid" in frame:
        heatmap_valid &= torch.as_tensor(
            frame["source_joint_annotation_valid"], dtype=torch.bool
        )
    return {
        "hand_supervision_valid": hand_valid,
        "joint_heatmap_valid": heatmap_valid,
        "joint_supervision_valid": heatmap_valid
        & torch.from_numpy(joint_image_supported),
    }


def history_pose_supervision_valid(
    frame: Mapping[str, Any], root_rmt: Tensor, hand_rmt: Tensor
) -> Tensor:
    """Select historical pose targets using source qualification and finiteness."""
    return (
        torch.isfinite(root_rmt).all()
        & torch.isfinite(hand_rmt).all()
        & _source_hand_usable(frame)
    )


def _nan_to_zero(values: Tensor) -> Tensor:
    return torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _replace_nonfinite_matrix(values: Tensor, fallback: Tensor) -> Tensor:
    finite = torch.isfinite(values).all(dim=(-2, -1))
    return torch.where(finite[..., None, None], values, fallback)


def sanitize_supervision_targets(sample: dict[str, Tensor]) -> None:
    """Replace invalid hand targets at the mixture boundary before loss arithmetic.

    Current hand and joint masks were decided before this step. Nonfinite
    historical rotations also invalidate history slots and their observations.
    The source pose-supervision flag retains its separate meaning.
    """
    if "history_root_rmt" in sample:
        history_valid = sample["history_valid"].bool()
        for key in ("history_root_rmt", "history_hand_rmt"):
            history_valid = history_valid & torch.isfinite(sample[key]).flatten(
                1
            ).all(-1)
        sample["history_valid"] = history_valid
        sample["history_observation_valid"] = (
            sample["history_observation_valid"].bool() & history_valid
        )
        history_eye = torch.eye(
            3, dtype=torch.float32, device=sample["history_root_rmt"].device
        )
        for key in ("history_root_rmt", "history_hand_rmt"):
            sample[key] = _replace_nonfinite_matrix(sample[key], history_eye)

    sample["root_depth"] = _nan_to_zero(sample["root_depth"]).clamp_min(1e-3)
    if "multi_depth" in sample:
        sample["multi_depth"] = _nan_to_zero(sample["multi_depth"]).clamp_min(1e-3)
    sample["hand_shape"] = _nan_to_zero(sample["hand_shape"])
    sample["hand_trans"] = _nan_to_zero(sample["hand_trans"])

    eye = torch.eye(3, dtype=torch.float32, device=sample["root_rmt"].device)
    for key in ("root_rmt", "hand_rmt", "proj_K"):
        sample[key] = _replace_nonfinite_matrix(sample[key], eye)
    gt_pose = torch.cat((sample["root_rmt"], sample["hand_rmt"]), dim=-3)
    finite_hypothesis = torch.isfinite(sample["multi_rmt"]).all(dim=(-3, -2, -1))
    sample["multi_rmt"] = torch.where(
        finite_hypothesis[..., None, None, None],
        sample["multi_rmt"],
        gt_pose.unsqueeze(-4),
    )


def in_image_joint_2d_targets(batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Return finite crop-pixel targets and their Boolean supervision mask.

    Masked coordinates use zero placeholders so elementwise loss operations
    remain safe to differentiate before masked reduction.
    """
    valid = batch["joint_supervision_valid"]
    return torch.where(valid.unsqueeze(-1), batch["joint2d"], 0.0), valid
