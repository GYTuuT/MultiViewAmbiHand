"""Shared reductions, MANO targets, geometry errors and heatmap supervision."""

from typing import cast

import torch
from torch import Tensor

from common.kinematics import (
    BilateralManoJointDecoder,
    mano_local_to_global_rotations,
)
from common.training.ddp_runner import MetricContribution
from common.utils.geometry import RotationCvt

from ...HeatmapTrans.joint_heatmaps import gaussian_sigma_cells


def masked_mean_metric(values: Tensor, valid: Tensor) -> MetricContribution:
    """Accumulate valid scalar errors over leading axes, including empty masks."""
    total, count = masked_sum_and_count(values, valid)
    return MetricContribution(total.detach(), count)


def masked_mean_loss(
    values: Tensor, valid: Tensor
) -> tuple[Tensor, MetricContribution]:
    """Average valid scalar losses and keep a gradient edge for empty masks."""
    total, count = masked_sum_and_count(values, valid)
    return total / count.clamp_min(1), MetricContribution(total.detach(), count)


def masked_sum_and_count(values: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Return the masked sum of scalar values and the expanded element count."""
    mask = valid.reshape(*valid.shape, *((1,) * (values.ndim - valid.ndim)))
    return torch.where(mask, values, 0.0).sum(), mask.expand_as(values).sum()


def gt_mano_local_pose(batch: dict[str, Tensor]) -> Tensor:
    """Pack GT camera-frame root rotation and parent-relative fingers in MANO order."""
    return torch.cat((batch["root_rmt"], batch["hand_rmt"]), dim=-3).float()


def accumulate_fingers_relative_to_root(finger_local_rotation: Tensor) -> Tensor:
    """Accumulate each three-joint finger chain in a root-relative frame.

    The root rotation is identity because the returned factors are expressed
    relative to the root frame. The fifteen finger slots keep MANO order.
    """
    identity = torch.eye(3, device=finger_local_rotation.device, dtype=torch.float32)
    root = identity.expand(*finger_local_rotation.shape[:-3], 1, 3, 3)
    local_pose = torch.cat((root, finger_local_rotation.float()), dim=-3)
    return mano_local_to_global_rotations(local_pose)[..., 1:, :, :]


def rotation_geodesic_error_rad(predicted: Tensor, target: Tensor) -> Tensor:
    """Return SO(3) geodesic angles in radians over leading rotation axes."""
    with torch.autocast(device_type=predicted.device.type, enabled=False):
        relative = predicted.float() @ target.float().transpose(-1, -2)
        return cast(Tensor, RotationCvt.rmt_2_rvc(relative)).norm(dim=-1)


@torch.no_grad()
def decode_gt_mano_joints_m(
    mano: BilateralManoJointDecoder, batch: dict[str, Tensor], betas: Tensor
) -> Tensor:
    """Decode GT pose in canonical camera axes with the supplied shape basis."""
    return mano(gt_mano_local_pose(batch), betas, batch["is_right"])


def decode_identity_root_finger_joints_m(
    mano: BilateralManoJointDecoder,
    finger_local_rotation: Tensor,
    betas: Tensor,
    is_right: Tensor,
) -> Tensor:
    """Decode finger joints with an identity root and the supplied shape.

    ``finger_local_rotation`` holds parent-relative finger rotations with
    shape (N, 15, 3, 3); ``betas`` and ``is_right`` follow the leading axis.
    An identity root removes root orientation so only articulation is scored.
    """
    identity_root = torch.eye(
        3, device=finger_local_rotation.device, dtype=torch.float32
    ).expand(finger_local_rotation.shape[0], 1, 3, 3)
    pose = torch.cat((identity_root, finger_local_rotation.float()), dim=-3)
    return mano(pose, betas, is_right)


def root_aligned_joint_error_m(predicted: Tensor, target: Tensor) -> Tensor:
    """Return per-joint distances after root-aligned translation.

    Both sides translate their natural-order root joint to the origin before
    differencing, so the result is invariant to root translation.
    """
    predicted = predicted.float()
    target = target.float()
    difference = (predicted - predicted[..., :1, :]) - (target - target[..., :1, :])
    return difference.norm(dim=-1)


def gaussian_heatmap_loss(
    predicted_heatmaps: Tensor, batch: dict[str, Tensor]
) -> tuple[Tensor, MetricContribution]:
    """Supervise raw heatmaps with the visible part of each target Gaussian.

    Map finite annotated crop-pixel joints to continuous bin indices even
    when their centers lie outside the crop. Evaluate on the existing grid
    without clipping centers or renormalizing the visible Gaussian mass.
    """
    heatmap_height, heatmap_width = predicted_heatmaps.shape[-2:]
    crop_height, crop_width = batch["image"].shape[-2:]
    joint_uv_px = batch["joint2d"].float()
    joint_valid = batch["joint_heatmap_valid"]
    joint_uv_px = torch.where(joint_valid.unsqueeze(-1), joint_uv_px, 0.0)
    joint_uv_cells = joint_uv_px * joint_uv_px.new_tensor(
        (heatmap_width / crop_width, heatmap_height / crop_height)
    )
    x = torch.arange(
        heatmap_width, device=predicted_heatmaps.device, dtype=torch.float32
    )
    y = torch.arange(
        heatmap_height, device=predicted_heatmaps.device, dtype=torch.float32
    )
    dx2 = (x - joint_uv_cells[..., 0, None]).square()
    dy2 = (y - joint_uv_cells[..., 1, None]).square()
    sigma_cells = gaussian_sigma_cells(heatmap_height, heatmap_width)
    gaussian_target = (
        -(dx2.unsqueeze(-2) + dy2.unsqueeze(-1)) / (2 * sigma_cells**2)
    ).exp()
    squared_error = (
        (predicted_heatmaps.float() - gaussian_target).square().sum(dim=(-2, -1))
    )
    return masked_mean_loss(squared_error, joint_valid)


__all__ = [
    "accumulate_fingers_relative_to_root",
    "decode_gt_mano_joints_m",
    "decode_identity_root_finger_joints_m",
    "gaussian_heatmap_loss",
    "gt_mano_local_pose",
    "masked_mean_loss",
    "masked_mean_metric",
    "masked_sum_and_count",
    "root_aligned_joint_error_m",
    "rotation_geodesic_error_rad",
]
