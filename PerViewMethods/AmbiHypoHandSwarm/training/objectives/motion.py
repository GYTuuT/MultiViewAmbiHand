"""Motion training loss and evaluation metrics over predicted rotation edges."""

from dataclasses import dataclass

import torch
from torch import Tensor

from common.kinematics import (
    BilateralManoJointDecoder,
    mano_global_to_local_rotations,
    mano_local_to_global_rotations,
)
from common.training.ddp_runner import MetricContribution

from .support import (
    accumulate_fingers_relative_to_root,
    gt_mano_local_pose,
    masked_mean_loss,
    masked_mean_metric,
    root_aligned_joint_error_m,
    rotation_geodesic_error_rad,
)

__all__ = ["MotionTargets", "compute_motion_loss", "evaluate_motion"]

ROBUST_ROTATION_SCALE_RAD = 0.1
ROBUST_JOINT_SCALE_M = 0.01
MULTI_EDGE_SPANS = (2, 4, 8)


@dataclass(frozen=True, slots=True)
class MotionTargets:
    """GT motion window aligned with the predicted incoming edges.

    Attributes
    ----------
    local_pose : Tensor
        (B, T, 16, 3, 3) camera-frame root rotation and parent-relative
        finger rotations, covering history and current frames.
    decomposed_pose : Tensor
        (B, T, 16, 3, 3) camera-frame root rotation and root-relative
        accumulated finger rotations.
    valid_incoming_edges : Tensor
        (B, T) Boolean edges whose GT endpoints and observation are valid
        and that the model marked usable.
    history_frames : int
        Number of history steps before the current segment.
    current_start : int
        First current frame that has a predecessor in the concatenated
        window. A window without history starts at frame one.
    """

    local_pose: Tensor
    decomposed_pose: Tensor
    valid_incoming_edges: Tensor
    history_frames: int
    current_start: int

    @property
    def current_frames(self) -> slice:
        """Current frames that have a predecessor in the concatenated window."""
        return slice(self.current_start, None)


def compute_motion_loss(
    predictions: dict[str, Tensor],
    batch: dict[str, Tensor],
    mano: BilateralManoJointDecoder,
    *,
    weight_rotation_delta: float = 1.0,
    weight_joint_reconstruction: float = 0.1,
    weight_multi_edge_product: float = 0.2,
    weight_rotation_scale: float = 1.0,
) -> tuple[Tensor, dict[str, MetricContribution]]:
    """Combine current-edge rotation, joint, product and scale losses.

    Products of 2, 4 and 8 valid incoming edges end in the current window.
    The product weight can be ramped by the training recipe. The scale
    likelihood uses camera-frame residuals and only updates scale readouts.
    Distances use metres and rotation scales use radians internally.
    """
    with torch.autocast(
        device_type=predictions["root_delta"].device.type, enabled=False
    ):
        # ---------------------------------------------------------------------------
        # Shared motion targets and increments
        # ---------------------------------------------------------------------------
        targets = build_motion_targets(predictions, batch)
        current_edges = targets.current_frames
        current_edge_valid = targets.valid_incoming_edges[:, current_edges]
        predicted_increments = predicted_rotation_increments(predictions)

        # ---------------------------------------------------------------------------
        # Rotation delta on current edges
        # ---------------------------------------------------------------------------
        target_increments = pose_increments(
            targets.decomposed_pose[:, targets.current_start - 1 :]
        )
        rotation_delta_error = robust_chordal_rotation_error(
            predicted_increments[:, current_edges], target_increments
        )
        rotation_delta_loss, rotation_delta_metric = masked_mean_loss(
            root_and_finger_mean(rotation_delta_error), current_edge_valid
        )

        # ---------------------------------------------------------------------------
        # Joint reconstruction
        # ---------------------------------------------------------------------------
        joint_error_m = reconstructed_current_joint_error_m(
            targets, predictions, batch, mano
        )
        joint_loss, joint_metric = masked_mean_loss(
            robust_penalty((joint_error_m / ROBUST_JOINT_SCALE_M).square()),
            current_edge_valid,
        )

        # ---------------------------------------------------------------------------
        # Multi-edge rotation products
        # ---------------------------------------------------------------------------
        product_loss, product_metrics = multi_edge_product_loss(
            targets, predicted_increments
        )

        # ---------------------------------------------------------------------------
        # Rotation scale likelihood
        # ---------------------------------------------------------------------------
        scale_loss, scale_metric = masked_mean_loss(
            rotation_scale_nll(targets, predictions), current_edge_valid
        )

        total = (
            weight_rotation_delta * rotation_delta_loss
            + weight_joint_reconstruction * joint_loss
            + weight_multi_edge_product * product_loss
            + weight_rotation_scale * scale_loss
        )
    return total, {
        "rotation_delta": rotation_delta_metric,
        "joint_reconstruction": joint_metric,
        "rotation_scale_nll": scale_metric,
        **product_metrics,
    }


@torch.no_grad()
def evaluate_motion(
    predictions: dict[str, Tensor],
    batch: dict[str, Tensor],
    mano: BilateralManoJointDecoder,
) -> dict[str, MetricContribution]:
    """Score valid incoming edges ending in the current segment.

    Root and root-relative finger increment errors are in degrees. Joint
    distances are in mm after root alignment and same-shape decoding, with
    the previous GT pose used as the evaluation anchor.
    """
    # ---------------------------------------------------------------------------
    # Shared motion targets
    # ---------------------------------------------------------------------------
    targets = build_motion_targets(predictions, batch)
    current_edges = targets.current_frames
    current_edge_valid = targets.valid_incoming_edges[:, current_edges]

    # ---------------------------------------------------------------------------
    # Root and finger increment errors
    # ---------------------------------------------------------------------------
    target_increments = pose_increments(
        targets.decomposed_pose[:, targets.current_start - 1 :]
    )
    increment_error_deg = torch.rad2deg(
        rotation_geodesic_error_rad(
            predicted_rotation_increments(predictions)[:, current_edges],
            target_increments,
        )
    )

    # ---------------------------------------------------------------------------
    # Root-aligned reconstruction error
    # ---------------------------------------------------------------------------
    joint_error_mm = 1000 * reconstructed_current_joint_error_m(
        targets, predictions, batch, mano
    ).mean(dim=-1)
    return {
        "root_delta_error_deg": masked_mean_metric(
            increment_error_deg[..., 0], current_edge_valid
        ),
        "finger_root_relative_delta_error_deg": masked_mean_metric(
            increment_error_deg[..., 1:].mean(dim=-1), current_edge_valid
        ),
        "reconstruction_ra_mpjpe_mm": masked_mean_metric(
            joint_error_mm, current_edge_valid
        ),
    }


def build_motion_targets(
    predictions: dict[str, Tensor], batch: dict[str, Tensor]
) -> MotionTargets:
    """Join GT history and current poses into a motion window.

    Finger factors accumulate from the root along each chain. The edge mask
    intersects network observation and GT endpoint validity. Current frames
    start after a real history frame; a window without history skips frame
    zero because it has no predecessor.
    """
    history_local_pose = torch.cat(
        (batch["history_root_rmt"], batch["history_hand_rmt"]), dim=-3
    )
    local_pose = torch.cat(
        (history_local_pose, gt_mano_local_pose(batch)), dim=1
    ).float()
    decomposed_pose = torch.cat(
        (
            local_pose[..., :1, :, :],
            accumulate_fingers_relative_to_root(local_pose[..., 1:, :, :]),
        ),
        dim=-3,
    )
    current_hand_valid = batch["hand_supervision_valid"].bool() & (
        batch["ori_ind"] >= 0
    )
    valid = torch.cat(
        (batch["history_pose_supervision_valid"].bool(), current_hand_valid), dim=1
    )
    gt_pair_valid = torch.cat(
        (torch.zeros_like(valid[:, :1]), valid[:, :-1] & valid[:, 1:]), dim=1
    )
    history_frames = batch["history_valid"].shape[1]
    return MotionTargets(
        local_pose=local_pose,
        decomposed_pose=decomposed_pose,
        valid_incoming_edges=gt_pair_valid & predictions["pair_valid"],
        history_frames=history_frames,
        current_start=max(1, history_frames),
    )


def predicted_rotation_increments(predictions: dict[str, Tensor]) -> Tensor:
    """Pack predicted root and root-relative finger increments in MANO order."""
    return torch.cat(
        (
            predictions["root_delta"].unsqueeze(-3),
            predictions["finger_root_relative_delta"],
        ),
        dim=-3,
    ).float()


def pose_increments(rotations: Tensor) -> Tensor:
    """Return left increments between consecutive frames: R[t] @ R[t-1].T.

    The first frame has no predecessor and is excluded. Autocast is disabled
    so the matrix product keeps FP32 precision.
    """
    with torch.autocast(device_type=rotations.device.type, enabled=False):
        fp32_rotations = rotations.float()
        return fp32_rotations[:, 1:] @ fp32_rotations[:, :-1].transpose(-1, -2)


def reconstructed_current_joint_error_m(
    targets: MotionTargets,
    predictions: dict[str, Tensor],
    batch: dict[str, Tensor],
    mano: BilateralManoJointDecoder,
) -> Tensor:
    """Measure per-joint error of the one-edge pose reconstruction.

    Each current predicted increment is applied to the previous GT
    decomposed pose. Both sides use the first valid current-frame Stage 1
    shape and the same asset side. Returns (B, T_current, 21) root-aligned
    distances in metres. The caller applies the current-edge mask.
    """
    current_edges = targets.current_frames
    history_frames = targets.history_frames
    previous_decomposed_pose = targets.decomposed_pose[
        :, targets.current_start - 1 : -1
    ]
    with torch.autocast(
        device_type=targets.decomposed_pose.device.type, enabled=False
    ):
        reconstructed_pose = (
            predicted_rotation_increments(predictions)[:, current_edges]
            @ previous_decomposed_pose
        )
        root_rotation_camera = reconstructed_pose[..., :1, :, :]
        camera_pose = torch.cat(
            (
                root_rotation_camera,
                root_rotation_camera @ reconstructed_pose[..., 1:, :, :],
            ),
            dim=-3,
        )
        reconstructed_local_pose = mano_global_to_local_rotations(camera_pose)

    current_hand_valid = batch["hand_supervision_valid"].bool() & (
        batch["ori_ind"] >= 0
    )
    first_valid_current_frame = current_hand_valid.long().argmax(dim=1)
    batch_indices = torch.arange(
        first_valid_current_frame.shape[0], device=first_valid_current_frame.device
    )
    frozen_betas = predictions["mano_betas"][
        batch_indices, history_frames + first_valid_current_frame
    ].detach()
    asset_is_right = batch["is_right"][:, targets.current_start - history_frames :]
    frame_betas = (
        frozen_betas[:, None].expand(-1, asset_is_right.shape[1], -1).flatten(0, 1)
    )
    predicted_joints_m = mano(
        reconstructed_local_pose.flatten(0, 1), frame_betas, asset_is_right.flatten()
    )
    with torch.no_grad():
        gt_joints_m = mano(
            targets.local_pose[:, current_edges].flatten(0, 1),
            frame_betas,
            asset_is_right.flatten(),
        )
    return root_aligned_joint_error_m(predicted_joints_m, gt_joints_m).reshape(
        *asset_is_right.shape, 21
    )


def multi_edge_product_loss(
    targets: MotionTargets, predicted_increments: Tensor
) -> tuple[Tensor, dict[str, MetricContribution]]:
    """Supervise products of 2, 4 and 8 valid incoming increments.

    Each product ends in the current segment. The returned loss averages over
    spans that have at least one valid product; metrics keep unweighted sums
    and counts.
    """
    total = predicted_increments[:, :0].sum()
    spans_with_evidence = predicted_increments.new_zeros(())
    metrics = {}
    for span in MULTI_EDGE_SPANS:
        num_products = max(predicted_increments.shape[1] - span, 0)
        predicted_product = torch.eye(
            3, device=predicted_increments.device, dtype=predicted_increments.dtype
        )
        product_valid = targets.valid_incoming_edges[:, span:].clone()
        for offset in range(1, span + 1):
            predicted_product = (
                predicted_increments[:, offset : offset + num_products]
                @ predicted_product
            )
            product_valid &= targets.valid_incoming_edges[
                :, offset : offset + num_products
            ]
        product_ends_in_current_segment = (
            torch.arange(num_products, device=predicted_increments.device) + span
            >= targets.current_start
        )
        target_product = targets.decomposed_pose[:, span:] @ targets.decomposed_pose[
            :, :num_products
        ].transpose(-1, -2)
        product_error = root_and_finger_mean(
            robust_chordal_rotation_error(predicted_product, target_product)
        )
        loss, metrics[f"multi_edge_product_{span}"] = masked_mean_loss(
            product_error, product_valid & product_ends_in_current_segment
        )
        total = total + loss
        spans_with_evidence = (
            spans_with_evidence
            + (product_valid & product_ends_in_current_segment).any()
        )
    return total / spans_with_evidence.clamp_min(1), metrics


def rotation_scale_nll(
    targets: MotionTargets, predictions: dict[str, Tensor]
) -> Tensor:
    """Return the scale likelihood per current edge.

    Squared camera-frame rotation residuals are detached; gradients reach
    only the predicted root and finger scale readouts. Finger values are
    averaged over the three joints of each finger before the NLL.
    """
    current_edges = targets.current_frames
    gt_global_pose = mano_local_to_global_rotations(targets.local_pose)
    gt_global_increment = pose_increments(
        gt_global_pose[:, targets.current_start - 1 :]
    )
    squared_rotation_error = rotation_geodesic_error_rad(
        predictions["global_delta"][:, current_edges].detach(), gt_global_increment
    ).square()
    per_role_squared_error = torch.cat(
        (
            squared_rotation_error[..., :1],
            squared_rotation_error[..., 1:].unflatten(-1, (5, 3)).mean(dim=-1),
        ),
        dim=-1,
    )
    predicted_scale_rad = torch.cat(
        (
            predictions["root_delta_scale_rad"][:, current_edges, None],
            predictions["finger_global_delta_scale_rad"][:, current_edges],
        ),
        dim=-1,
    ).float()
    return root_and_finger_mean(
        per_role_squared_error / (2 * predicted_scale_rad.square())
        + 3 * predicted_scale_rad.log()
    )


def robust_penalty(squared: Tensor) -> Tensor:
    """Return sqrt(1 + squared) - 1 without cancellation near zero."""
    return squared / ((1 + squared).sqrt() + 1)


def robust_chordal_rotation_error(predicted: Tensor, target: Tensor) -> Tensor:
    """Return a robust chordal error per rotation.

    The chordal squared distance is divided by two and normalized by
    ROBUST_ROTATION_SCALE_RAD before the robust penalty.
    """
    chord_squared = (predicted - target).square().sum(dim=(-1, -2)) / 2
    return robust_penalty(chord_squared / ROBUST_ROTATION_SCALE_RAD**2)


def root_and_finger_mean(values: Tensor) -> Tensor:
    """Average the root value with the mean over the fifteen finger values."""
    return (values[..., 0] + values[..., 1:].mean(dim=-1)) / 2
