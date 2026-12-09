"""Pose sampler training loss and evaluation metrics."""

import torch
from torch import Tensor

from common.kinematics import BilateralManoJointDecoder
from common.training.ddp_runner import MetricContribution

from .support import (
    decode_gt_mano_joints_m,
    decode_identity_root_finger_joints_m,
    gt_mano_local_pose,
    masked_mean_loss,
    masked_mean_metric,
    root_aligned_joint_error_m,
    rotation_geodesic_error_rad,
)

__all__ = ["compute_pose_sampler_loss", "evaluate_pose_sampler"]


def compute_pose_sampler_loss(
    predictions: dict[str, Tensor],
    batch: dict[str, Tensor],
    mano: BilateralManoJointDecoder,
    *,
    weight_root_flow: float = 0.5,
    weight_finger_flow: float = 0.5,
    weight_sample0_rotation: float = 1.0,
    weight_sample0_joints: float = 0.1,
    weight_sample0_local_finger_joints: float = 0.1,
    weight_best_sample_joints: float = 0.1,
    weight_best_sample_local_finger_joints: float = 0.1,
) -> tuple[Tensor, dict[str, MetricContribution]]:
    """Combine Flow matching, prior-mean refinement and best-hand coverage.

    Rotation errors are in radians after left composition with Stage 1.
    Joint errors are in mm after root alignment, with frozen Stage 1 betas
    on both sides. Best-of-S reduces whole-hand errors over S before
    averaging valid hands. The sample-0 and best-of-S finger terms decode
    unit-root local finger rotations to isolate articulation. Metrics carry
    unweighted numerators and counts.
    """
    # ---------------------------------------------------------------------------
    # Shared GT reference and sample errors
    # ---------------------------------------------------------------------------
    hand_valid = batch["hand_supervision_valid"].bool()
    # Training compares same-shape geometry: the frozen Stage 1 betas decode
    # both the GT reference and the sampled joints.
    stage1_shape_betas = predictions["mano_betas"]
    gt_mano_joints_m = decode_gt_mano_joints_m(mano, batch, stage1_shape_betas)
    sample_joint_error_mm = 1000 * root_aligned_joint_error_m(
        predictions["joint_samples_m"], gt_mano_joints_m.unsqueeze(1)
    ).mean(dim=-1)

    # The identity root exposes finger articulation without root orientation.
    is_right = batch["is_right"]
    num_samples = predictions["pose_samples"].shape[1]
    with torch.no_grad():
        gt_finger_joints_m = decode_identity_root_finger_joints_m(
            mano, batch["hand_rmt"], stage1_shape_betas, is_right
        )
    sample_finger_joints_m = decode_identity_root_finger_joints_m(
        mano,
        predictions["pose_samples"][..., 1:, :, :].flatten(0, 1),
        stage1_shape_betas.repeat_interleave(num_samples, dim=0),
        is_right.repeat_interleave(num_samples),
    ).unflatten(0, predictions["pose_samples"].shape[:2])
    sample_finger_joint_error_mm = 1000 * (
        sample_finger_joints_m - gt_finger_joints_m[:, None]
    ).norm(dim=-1).mean(dim=-1)

    # ---------------------------------------------------------------------------
    # Root flow matching
    # ---------------------------------------------------------------------------
    root_flow_loss, root_flow_metric = masked_mean_loss(
        predictions["root_flow_loss"], hand_valid
    )

    # ---------------------------------------------------------------------------
    # Finger flow matching
    # ---------------------------------------------------------------------------
    finger_flow_loss, finger_flow_metric = masked_mean_loss(
        predictions["finger_flow_loss"], hand_valid
    )

    # ---------------------------------------------------------------------------
    # Sample-0 rotation
    # ---------------------------------------------------------------------------
    sample0_rotation_error = rotation_geodesic_error_rad(
        predictions["pose_samples"][:, 0], gt_mano_local_pose(batch)
    )
    sample0_rotation_loss, sample0_rotation_metric = masked_mean_loss(
        sample0_rotation_error, hand_valid
    )

    # ---------------------------------------------------------------------------
    # Sample-0 joints
    # ---------------------------------------------------------------------------
    sample0_joint_loss, sample0_joint_metric = masked_mean_loss(
        sample_joint_error_mm[:, 0], hand_valid
    )

    # ---------------------------------------------------------------------------
    # Sample-0 local finger joints with an identity root
    # ---------------------------------------------------------------------------
    sample0_local_finger_joint_loss, sample0_local_finger_joint_metric = (
        masked_mean_loss(sample_finger_joint_error_mm[:, 0], hand_valid)
    )

    # ---------------------------------------------------------------------------
    # Best-of-S joints
    # ---------------------------------------------------------------------------
    best_sample_joint_loss, best_sample_joint_metric = masked_mean_loss(
        sample_joint_error_mm.min(dim=1).values, hand_valid
    )

    # ---------------------------------------------------------------------------
    # Best-of-S local finger joints with an identity root
    # ---------------------------------------------------------------------------
    best_sample_local_finger_joint_loss, best_sample_local_finger_joint_metric = (
        masked_mean_loss(sample_finger_joint_error_mm.min(dim=1).values, hand_valid)
    )

    total = predictions["root_flow_loss"].new_zeros(())
    total = total + weight_root_flow * root_flow_loss
    total = total + weight_finger_flow * finger_flow_loss
    total = total + weight_sample0_rotation * sample0_rotation_loss
    total = total + weight_sample0_joints * sample0_joint_loss
    total = total + weight_sample0_local_finger_joints * (
        sample0_local_finger_joint_loss
    )
    total = total + weight_best_sample_joints * best_sample_joint_loss
    total = total + weight_best_sample_local_finger_joints * (
        best_sample_local_finger_joint_loss
    )
    return total, {
        "root_flow": root_flow_metric,
        "finger_flow": finger_flow_metric,
        "sample0_rotation_rad": sample0_rotation_metric,
        "sample0_ra_mpjpe_mm": sample0_joint_metric,
        "sample0_local_finger_joints_mm": sample0_local_finger_joint_metric,
        "best_sample_ra_mpjpe_mm": best_sample_joint_metric,
        "best_sample_local_finger_joints_mm": best_sample_local_finger_joint_metric,
    }


@torch.no_grad()
def evaluate_pose_sampler(
    predictions: dict[str, Tensor],
    batch: dict[str, Tensor],
    mano: BilateralManoJointDecoder,
) -> dict[str, MetricContribution]:
    """Return three whole-hand root-aligned MPJPE statistics in mm against GT MANO.

    Sample 0 is the prior-mean refinement. Oracle@S uses one complete hand
    per item from the S hypotheses, selected by its mean joint error.
    """
    # ---------------------------------------------------------------------------
    # GT reference and Stage 1 error
    # ---------------------------------------------------------------------------
    hand_valid = batch["hand_supervision_valid"].bool()
    gt_mano_joints_m = decode_gt_mano_joints_m(mano, batch, batch["hand_shape"])
    stage1_error_mm = 1000 * root_aligned_joint_error_m(
        predictions["mano_joints_m"], gt_mano_joints_m
    ).mean(dim=-1)

    # ---------------------------------------------------------------------------
    # Sample 0 and oracle@S errors
    # ---------------------------------------------------------------------------
    sample_error_mm = 1000 * root_aligned_joint_error_m(
        predictions["joint_samples_m"], gt_mano_joints_m.unsqueeze(1)
    ).mean(dim=-1)
    return {
        "stage1_ra_mpjpe_mm": masked_mean_metric(stage1_error_mm, hand_valid),
        "sample0_ra_mpjpe_mm": masked_mean_metric(sample_error_mm[:, 0], hand_valid),
        f"oracle_at_{sample_error_mm.shape[1]}_ra_mpjpe_mm": masked_mean_metric(
            sample_error_mm.min(dim=1).values, hand_valid
        ),
    }
