"""Condition same-frame pose residuals on agreement between MANO and heatmaps."""

from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from common.kinematics import convert_finger_order
from common.modules import RoPEAttention
from common.utils.geometry import RotationCvt

from .pose_flow import PoseResidualFlow


_NUM_FINGERS = 5
_JOINTS_PER_FINGER = 4
_NUM_JOINTS = 1 + _NUM_FINGERS * _JOINTS_PER_FINGER
_NUM_POSE_ROLES = 1 + _NUM_FINGERS
_ROTATION_6D_DIM = 6
_FINGER_ROTATION_6D_DIM = 3 * _ROTATION_6D_DIM


def joint_disagreement(
    heatmap_uv_px: Tensor,
    mano_uv_px: Tensor,
    image_size: tuple[int, int],
    threshold_ratio: float,
) -> tuple[Tensor, Tensor]:
    """Measure distances between matching natural-order joints in crop pixels.

    Both inputs have shape (B, 21, 2). Return distances in px and a Boolean
    ambiguity mask, each of shape (B, 21). A projected joint is ambiguous
    outside the crop or when its distance exceeds the scaled threshold.
    """
    distance = torch.linalg.vector_norm(
        heatmap_uv_px.float() - mano_uv_px.float(), dim=-1
    )
    crop_height, crop_width = image_size
    crop_size_wh = mano_uv_px.new_tensor((crop_width, crop_height))
    outside_crop = ((mano_uv_px < 0) | (mano_uv_px >= crop_size_wh)).any(-1)
    return distance, outside_crop | (distance > threshold_ratio * max(image_size))


class _JointEvidenceAttentionBlock(nn.Module):
    """Let root and finger roles read unambiguous joint feature tokens."""

    def __init__(self, width: int, heads: int, ffn_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.read = RoPEAttention(embed_dim=width, num_heads=heads, drop_rate=0.0)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, width),
        )

    def forward(
        self,
        role_queries: Tensor,
        joint_feature_tokens: Tensor,
        joint_attention_keep_mask: Tensor,
    ) -> Tensor:
        """Update (B, 6, D) roles using the allowed (B, 21, D) joint features."""
        role_queries = role_queries + self.read(
            self.norm(role_queries),
            joint_feature_tokens,
            joint_feature_tokens,
            joint_attention_keep_mask,
            rope_q_hw=(1, _NUM_POSE_ROLES),
            rope_k_hw=(1, _NUM_JOINTS),
        )
        return role_queries + self.ffn(role_queries)


class JointEvidenceEncoder(nn.Module):
    """Pool joint-level image evidence into root and per-finger Flow conditions.

    Role conditions retain the frame pose baseline and reliability patterns.
    Cross-attention reads sampled image features only at reliable joints.
    """

    def __init__(
        self, image_dim: int, width: int, heads: int, layers: int, ffn_dim: int
    ):
        super().__init__()
        self.roles = nn.Parameter(torch.empty(1, _NUM_POSE_ROLES, width))
        nn.init.trunc_normal_(self.roles, std=0.02)
        self.project = nn.Sequential(
            nn.LayerNorm(image_dim), nn.Linear(image_dim, width)
        )
        self.root_pose = nn.Linear(_ROTATION_6D_DIM, width)
        self.finger_pose = nn.Linear(
            _FINGER_ROTATION_6D_DIM + _ROTATION_6D_DIM, width
        )
        self.hand_pattern = nn.Linear(_NUM_JOINTS, width)
        self.finger_pattern = nn.Linear(_JOINTS_PER_FINGER, width)
        self.layers = nn.ModuleList(
            _JointEvidenceAttentionBlock(width, heads, ffn_dim)
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)

    def forward(
        self,
        image_map: Tensor,
        mano_uv_px: Tensor,
        ambiguous: Tensor,
        mano_pose: Tensor,
        image_size: tuple[int, int],
    ) -> Tensor:
        """Encode six role conditions from a patch map and frame geometry.

        Parameters
        ----------
        image_map : Tensor
            Deepest selected patch map of shape (B, Dv, Hp, Wp).
        mano_uv_px : Tensor
            Natural-order MANO projections in crop pixels, shape (B, 21, 2).
        ambiguous : Tensor
            Boolean mask of shape (B, 21). True excludes a joint's patch
            features from attention. The mask pattern still conditions roles.
        mano_pose : Tensor
            Frame rotations of shape (B, 16, 3, 3) in MANO rotation order.
        image_size : tuple of int
            Crop height and width in pixels.

        Returns
        -------
        Tensor
            Conditions of shape (B, 6, D), root first and then fingers in
            MANO rotation order.
        """
        crop_height, crop_width = image_size
        with torch.autocast(device_type=image_map.device.type, enabled=False):
            # Map crop coordinates to the normalized patch sampling grid.
            crop_size_wh = mano_uv_px.new_tensor((crop_width, crop_height))
            joint_grid_xy = 2 * mano_uv_px.float() / crop_size_wh - 1
            sampled_joint_features = F.grid_sample(
                image_map.float(),
                joint_grid_xy.unsqueeze(2),
                align_corners=True,
                padding_mode="border",
            )
        # grid_sample returns (B, Dv, 21, 1); attention uses (B, 21, D).
        joint_feature_tokens = self.project(
            sampled_joint_features.squeeze(-1).transpose(1, 2)
        )
        joint_reliable = ~ambiguous
        hand_reliability_pattern = joint_reliable.to(joint_feature_tokens)
        natural_finger_pattern = hand_reliability_pattern[:, 1:].reshape(
            -1, _NUM_FINGERS, _JOINTS_PER_FINGER
        )
        mano_finger_pattern = cast(
            Tensor, convert_finger_order(natural_finger_pattern, "nature2mano")
        )
        baseline_rotation_6d = RotationCvt.rmt_2_r6d(mano_pose)
        root_rotation_6d = baseline_rotation_6d[:, :1]
        root_condition = self.root_pose(root_rotation_6d)
        finger_baseline_6d = torch.cat(
            (
                baseline_rotation_6d[:, 1:].reshape(
                    -1, _NUM_FINGERS, _FINGER_ROTATION_6D_DIM
                ),
                root_rotation_6d.expand(-1, _NUM_FINGERS, -1),
            ),
            dim=-1,
        )
        finger_pose_condition = self.finger_pose(finger_baseline_6d)
        finger_conditions = finger_pose_condition + self.finger_pattern(
            mano_finger_pattern
        )
        role_queries = (
            self.roles
            + torch.cat((root_condition, finger_conditions), 1)
            + self.hand_pattern(hand_reliability_pattern).unsqueeze(1)
        )
        # RoPE attention uses True to allow a query to read a joint feature.
        joint_attention_keep_mask = joint_reliable.unsqueeze(1).expand(
            -1, _NUM_POSE_ROLES, -1
        )
        for layer in self.layers:
            role_queries = layer(
                role_queries, joint_feature_tokens, joint_attention_keep_mask
            )
        return self.norm(role_queries)


class PoseSampler(nn.Module):
    """Sample pose corrections using projected MANO and heatmap agreement."""

    def __init__(
        self,
        encoder: JointEvidenceEncoder,
        flow: PoseResidualFlow,
        threshold_ratio: float,
        *,
        target_rotvec_noise_std: float,
    ):
        super().__init__()
        self.encoder = encoder
        self.flow = flow
        self.threshold_ratio = threshold_ratio
        self.target_rotvec_noise_std = target_rotvec_noise_std

    def forward(
        self,
        image_map: Tensor,
        heatmap_uv_px: Tensor,
        mano_uv_px: Tensor,
        mano_pose: Tensor,
        image_size: tuple[int, int],
        num_samples: int,
        *,
        target_multi_pose: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return the (B, 21) disagreement diagnostics and (B, S, 16, 3, 3) poses.

        The two input joint sets share natural order and crop pixel coordinates.
        Ambiguity gates visual evidence, while the conditional Flow generates
        residuals for every rotation in the frame MANO pose. The first of S
        samples starts at the prior mean.

        Canonical targets (B, N, 16, 3, 3) produce root and finger Flow
        losses against the detached baseline. In training, positive
        ``target_rotvec_noise_std`` adds independent Gaussian perturbations
        to the residual rotation-vector components in radians.
        """
        joint_disagreement_px, joint_ambiguous = joint_disagreement(
            heatmap_uv_px, mano_uv_px, image_size, self.threshold_ratio
        )
        role_conditions = self.encoder(
            image_map, mano_uv_px, joint_ambiguous, mano_pose, image_size
        )
        if target_multi_pose is None:
            residual_rotations = self.flow(role_conditions, num_samples)
            flow_losses = {}
        else:
            with torch.autocast(device_type=mano_pose.device.type, enabled=False):
                baseline = mano_pose.detach().float().unsqueeze(1)
                target_residuals = target_multi_pose.float() @ baseline.transpose(
                    -1, -2
                )
                num_root_targets = 1
                if self.training and self.target_rotvec_noise_std > 0:
                    target_residual_rotvec_rad = RotationCvt.rmt_2_rvc(
                        target_residuals
                    )
                    noise_rad = (
                        torch.randn_like(target_residual_rotvec_rad)
                        * self.target_rotvec_noise_std
                    )
                    target_residuals = RotationCvt.rvc_2_rmt(
                        target_residual_rotvec_rad + noise_rad
                    )
                    num_root_targets = target_residuals.shape[1]
                target_residuals_6d = RotationCvt.rmt_2_r6d(target_residuals)
            residual_rotations, flow_losses = self.flow.sample_with_flow_losses(
                role_conditions,
                num_samples,
                target_residuals_6d,
                num_root_targets=num_root_targets,
            )
        # Residuals use R_sample @ R_frame.T, so they act on the left.
        with torch.autocast(
            device_type=residual_rotations.device.type, enabled=False
        ):
            pose_samples = residual_rotations @ mano_pose[:, None]
        return {
            "joint_disagreement_px": joint_disagreement_px,
            "joint_ambiguous": joint_ambiguous,
            "pose_samples": pose_samples,
            **flow_losses,
        }
