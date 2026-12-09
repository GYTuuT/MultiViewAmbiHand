"""Stage 1 training loss and evaluation metrics for frame pose."""

import torch
from torch import Tensor

from common.kinematics import (
    BilateralManoJointDecoder,
    mano_global_to_local_rotations,
)
from common.training.ddp_runner import MetricContribution
from common.utils.geometry import apply_procrustes_alignment
from data._base.joint_supervision import in_image_joint_2d_targets

from ...PoseDynamics.frame_pose import project_weak_perspective
from .support import (
    accumulate_fingers_relative_to_root,
    decode_gt_mano_joints_m,
    decode_identity_root_finger_joints_m,
    gaussian_heatmap_loss,
    masked_mean_loss,
    masked_mean_metric,
    root_aligned_joint_error_m,
    rotation_geodesic_error_rad,
)

__all__ = ["compute_pose_stage1_loss", "evaluate_pose_stage1"]


def _global_pose_joints_m(
    predictions: dict[str, Tensor], mano: BilateralManoJointDecoder, is_right: Tensor
) -> Tensor:
    mano_pose = mano_global_to_local_rotations(predictions["global_pose"].float())
    return mano(mano_pose, predictions["mano_betas"], is_right)


def compute_pose_stage1_loss(
    predictions: dict[str, Tensor],
    batch: dict[str, Tensor],
    mano: BilateralManoJointDecoder,
    *,
    weight_pose: float = 1.0,
    weight_shape: float = 0.5,
    weight_root_aligned_joints: float = 0.1,
    weight_local_finger_joints: float = 0.1,
    weight_weak_projection: float = 0.01,
    weight_heatmap: float = 0.01,
) -> tuple[Tensor, dict[str, MetricContribution]]:
    """Combine rotation, shape, MANO geometry, weak projection and heatmaps.

    Rotations use radians in the camera frame for the root joint and in the
    parent or root frame for fingers. The root-aligned joint term averages
    the local and global pose branches' errors in mm. The local finger joint
    term uses an identity root rotation, shared GT shape and the same asset
    side to isolate articulation. It averages 21 joint distances in mm per
    hand. Reprojection distances are in crop px. Each term supplies its
    unweighted error sum and valid element count.
    """
    # ---------------------------------------------------------------------------
    # Shared GT targets and rotation weight split
    # ---------------------------------------------------------------------------
    hand_valid = batch["hand_supervision_valid"].bool()

    gt_root_rotation = batch["root_rmt"][:, 0]
    gt_finger_local_rotation = batch["hand_rmt"]
    gt_finger_root_relative_rotation = accumulate_fingers_relative_to_root(
        gt_finger_local_rotation
    )
    gt_betas = batch["hand_shape"]
    is_right = batch["is_right"]
    gt_mano_joints_m = decode_gt_mano_joints_m(mano, batch, gt_betas)

    # One root rotation slot and fifteen finger slots. The finger budget is
    # split evenly between the local and root-relative representations.
    root_rotation_weight = weight_pose / 16
    finger_rotation_weight = weight_pose * 15 / 32

    # ---------------------------------------------------------------------------
    # Heatmap
    # ---------------------------------------------------------------------------
    heatmap_loss, heatmap_metric = gaussian_heatmap_loss(
        predictions["joint_heatmaps"], batch
    )
    total = weight_heatmap * heatmap_loss

    # ---------------------------------------------------------------------------
    # Root rotation
    # ---------------------------------------------------------------------------
    root_rotation_error = rotation_geodesic_error_rad(
        predictions["root_rotation"], gt_root_rotation
    )
    root_rotation_loss, root_rotation_metric = masked_mean_loss(
        root_rotation_error, hand_valid
    )
    total = total + root_rotation_weight * root_rotation_loss

    # ---------------------------------------------------------------------------
    # Finger local rotation
    # ---------------------------------------------------------------------------
    pred_finger_local_rotation = predictions["finger_local_rotation"]
    finger_local_rotation_error = rotation_geodesic_error_rad(
        pred_finger_local_rotation, gt_finger_local_rotation
    )
    finger_local_rotation_loss, finger_local_rotation_metric = masked_mean_loss(
        finger_local_rotation_error, hand_valid
    )
    total = total + finger_rotation_weight * finger_local_rotation_loss

    # ---------------------------------------------------------------------------
    # Finger root-relative rotation
    # ---------------------------------------------------------------------------
    finger_root_relative_rotation_error = rotation_geodesic_error_rad(
        predictions["finger_root_relative_rotation"],
        gt_finger_root_relative_rotation,
    )
    finger_root_relative_loss, finger_root_relative_metric = masked_mean_loss(
        finger_root_relative_rotation_error, hand_valid
    )
    total = total + finger_rotation_weight * finger_root_relative_loss

    # ---------------------------------------------------------------------------
    # MANO shape
    # ---------------------------------------------------------------------------
    shape_error = (predictions["mano_betas"].float() - gt_betas).abs()
    shape_loss, shape_metric = masked_mean_loss(shape_error, hand_valid)
    total = total + weight_shape * shape_loss

    # ---------------------------------------------------------------------------
    # Root-aligned MANO joints from both branches
    # ---------------------------------------------------------------------------
    local_joint_error_m = root_aligned_joint_error_m(
        predictions["mano_joints_m"], gt_mano_joints_m
    )
    global_joints_m = _global_pose_joints_m(predictions, mano, is_right)
    global_joint_error_m = root_aligned_joint_error_m(
        global_joints_m, gt_mano_joints_m
    )
    joint_error_mm = 1000 * (local_joint_error_m + global_joint_error_m) / 2
    joint_loss, joint_metric = masked_mean_loss(joint_error_mm, hand_valid)
    total = total + weight_root_aligned_joints * joint_loss

    # ---------------------------------------------------------------------------
    # Local finger joints with an identity root
    # ---------------------------------------------------------------------------
    pred_joints_root_m = decode_identity_root_finger_joints_m(
        mano, pred_finger_local_rotation, gt_betas, is_right
    )
    with torch.no_grad():
        gt_joints_root_m = decode_identity_root_finger_joints_m(
            mano, gt_finger_local_rotation, gt_betas, is_right
        )
    local_finger_joint_error_mm = 1000 * (
        pred_joints_root_m - gt_joints_root_m
    ).norm(dim=-1).mean(dim=-1)
    local_finger_joint_loss, local_finger_joint_metric = masked_mean_loss(
        local_finger_joint_error_mm, hand_valid
    )
    total = total + weight_local_finger_joints * local_finger_joint_loss

    # ---------------------------------------------------------------------------
    # Weak-perspective projection
    # ---------------------------------------------------------------------------
    target_uv_px, joint_valid = in_image_joint_2d_targets(batch)
    projected_uv_px = project_weak_perspective(
        predictions["mano_joints_m"].detach(), predictions["weak_camera"]
    )
    projection_error_px = (projected_uv_px - target_uv_px).norm(dim=-1)
    projection_loss, projection_metric = masked_mean_loss(
        projection_error_px, joint_valid
    )
    total = total + weight_weak_projection * projection_loss

    return total, {
        "heatmap": heatmap_metric,
        "root_rotation_rad": root_rotation_metric,
        "finger_local_rotation_rad": finger_local_rotation_metric,
        "finger_root_relative_rotation_rad": finger_root_relative_metric,
        "shape_l1": shape_metric,
        "mano_root_aligned_joints_mm": joint_metric,
        "local_finger_joints_mm": local_finger_joint_metric,
        "weak_projection_epe_px": projection_metric,
    }


@torch.no_grad()
def evaluate_pose_stage1(
    predictions: dict[str, Tensor],
    batch: dict[str, Tensor],
    mano: BilateralManoJointDecoder,
) -> dict[str, MetricContribution]:
    """Report root-aligned and similarity-aligned MPJPE plus crop reprojection.

    The 3D reference is decoded from GT MANO pose and betas. The local and
    global branches each report per-hand means over 21 joints in mm.
    The global branch's metric names use the global_ prefix. Reprojection uses the
    dataset's valid crop-space joints and reports EPE in px.
    """
    # ---------------------------------------------------------------------------
    # GT reference joints
    # ---------------------------------------------------------------------------
    hand_valid = batch["hand_supervision_valid"].bool()
    gt_joints_m = decode_gt_mano_joints_m(mano, batch, batch["hand_shape"])[
        hand_valid
    ]
    global_joints_m = _global_pose_joints_m(predictions, mano, batch["is_right"])

    # ---------------------------------------------------------------------------
    # Root-aligned and similarity-aligned MPJPE (local and global branches)
    # ---------------------------------------------------------------------------
    metrics = {}
    for prefix, joints_m in (
        ("", predictions["mano_joints_m"]),
        ("global_", global_joints_m),
    ):
        valid_joints_m = joints_m[hand_valid].float()
        aligned_joints_m, _ = apply_procrustes_alignment(valid_joints_m, gt_joints_m)
        pa_mpjpe_mm = 1000 * (aligned_joints_m - gt_joints_m).norm(dim=-1).mean(
            dim=-1
        )
        ra_mpjpe_mm = 1000 * root_aligned_joint_error_m(
            valid_joints_m, gt_joints_m
        ).mean(dim=-1)
        metrics[f"{prefix}ra_mpjpe_mm"] = MetricContribution(
            ra_mpjpe_mm.sum(), ra_mpjpe_mm.numel()
        )
        metrics[f"{prefix}pa_mpjpe_mm"] = MetricContribution(
            pa_mpjpe_mm.sum(), pa_mpjpe_mm.numel()
        )

    # ---------------------------------------------------------------------------
    # Crop reprojection
    # ---------------------------------------------------------------------------
    target_uv_px, joint_valid = in_image_joint_2d_targets(batch)
    joint_epe_px = (predictions["mano_uv_px"].float() - target_uv_px).norm(dim=-1)
    metrics["reprojection_epe_px"] = masked_mean_metric(joint_epe_px, joint_valid)
    return metrics
