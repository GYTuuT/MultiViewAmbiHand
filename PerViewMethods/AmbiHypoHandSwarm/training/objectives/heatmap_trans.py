"""HeatmapTrans training loss and evaluation metrics."""

import torch
import torch.nn.functional as F
from torch import Tensor

from common.training.ddp_runner import MetricContribution
from data._base.joint_supervision import in_image_joint_2d_targets

from ...HeatmapTrans.depth import depth_to_coefficient, focal_lengths_px
from .support import gaussian_heatmap_loss, masked_mean_loss, masked_mean_metric

__all__ = ["compute_heatmap_trans_loss", "evaluate_heatmap_trans"]


def compute_heatmap_trans_loss(
    predictions: dict[str, Tensor],
    batch: dict[str, Tensor],
    *,
    reference_area_m2: float,
    log_scale: float,
    weight_heatmap: float = 0.01,
    weight_depth_coefficient: float = 1.0,
) -> tuple[Tensor, dict[str, MetricContribution]]:
    """Combine dense heatmap error and Smooth L1 on the root depth coefficient.

    The frame mixture supplies positive root depth (B, 1) in metres and
    matching crop intrinsics (B, 3, 3). Weights apply to means over valid
    joints or hands. Returned metrics contain each unweighted sum and count.
    """
    # ---------------------------------------------------------------------------
    # Heatmap
    # ---------------------------------------------------------------------------
    heatmap_loss, heatmap_metric = gaussian_heatmap_loss(
        predictions["pred_hm"], batch
    )

    # ---------------------------------------------------------------------------
    # Root depth coefficient
    # ---------------------------------------------------------------------------
    hand_valid = batch["hand_supervision_valid"].bool()
    crop_height, crop_width = batch["image"].shape[-2:]
    target_depth_coefficient = depth_to_coefficient(
        batch["root_depth"],
        focal_lengths_px(batch["proj_K"]),
        (crop_height, crop_width),
        reference_area_m2,
        log_scale,
    )
    coefficient_error = F.smooth_l1_loss(
        predictions["pred_depth_coeff"].float(),
        target_depth_coefficient,
        reduction="none",
    )
    depth_loss, depth_metric = masked_mean_loss(coefficient_error, hand_valid)

    total = weight_heatmap * heatmap_loss + weight_depth_coefficient * depth_loss
    return total, {"heatmap": heatmap_metric, "depth_coefficient": depth_metric}


@torch.no_grad()
def evaluate_heatmap_trans(
    predictions: dict[str, Tensor], batch: dict[str, Tensor]
) -> dict[str, MetricContribution]:
    """Report crop joint EPE and root depth and position errors in millimetres.

    Position uses the first root hypothesis, back-projected at the heatmap
    mean. Contributions count supervised joints for EPE and hands otherwise.
    """
    # ---------------------------------------------------------------------------
    # Crop joint EPE
    # ---------------------------------------------------------------------------
    target_uv_px, joint_valid = in_image_joint_2d_targets(batch)
    joint_epe_px = (predictions["pred_hm_j2d"].float() - target_uv_px).norm(dim=-1)

    # ---------------------------------------------------------------------------
    # Root depth and position errors
    # ---------------------------------------------------------------------------
    hand_valid = batch["hand_supervision_valid"].bool()
    root_depth_error_mm = 1000 * (
        predictions["pred_depth"].float() - batch["root_depth"]
    ).abs().squeeze(-1)
    root_position_error_mm = 1000 * (
        predictions["pred_trans"][:, 0].float() - batch["hand_trans"]
    ).norm(dim=-1)
    return {
        "joint2d_epe_px": masked_mean_metric(joint_epe_px, joint_valid),
        "root_depth_mae_mm": masked_mean_metric(root_depth_error_mm, hand_valid),
        "root_position_epe_mm": masked_mean_metric(
            root_position_error_mm, hand_valid
        ),
    }
