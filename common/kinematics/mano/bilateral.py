"""Decode mixed-side MANO parameters in the canonical-right joint frame."""

from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from .layers import RotMatrixManolayer
from .pose import flip_mano_pose

__all__ = ["BilateralManoJointDecoder"]


class BilateralManoJointDecoder(torch.nn.Module):
    """Decode mixed-side MANO parameters into canonical-right joints.

    Native-right samples are decoded directly. Native-left samples first mirror
    canonical pose matrices, use the independent left MANO asset, and then
    reflect joint x coordinates. Only natural-order, wrist-centred 21-joint
    geometry is computed with manopth fingertips, in metres and FP32. Pose and
    shape inputs remain differentiable; callers generating targets control
    gradient tracking.

    Parameters
    ----------
    mano_model_path : str or pathlib.Path
        Directory containing ``MANO_LEFT.pkl`` and ``MANO_RIGHT.pkl``.
    fix_left_shapedirs : bool, default=False
        Whether to modify the native-left shape basis. DexYCB requires false.
    """

    def __init__(
        self, mano_model_path: str | Path, fix_left_shapedirs: bool = False
    ) -> None:
        super().__init__()
        model_path = str(mano_model_path)
        self.left_layer = RotMatrixManolayer(
            model_path,
            hand_type="left",
            set_root_as_origin=True,
            fix_left_shapedirs=fix_left_shapedirs,
            finger_tips_mode="manopth",
        )
        self.right_layer = RotMatrixManolayer(
            model_path,
            hand_type="right",
            set_root_as_origin=True,
            finger_tips_mode="manopth",
        )

    def forward(self, pose: Tensor, shape: Tensor, is_right: Tensor) -> Tensor:
        """Return canonical-right natural-order MANO joints.

        Parameters
        ----------
        pose : torch.Tensor
            Canonical-right rotations. Shape: (B, 16, 3, 3).
        shape : torch.Tensor
            MANO shape coefficients. Shape: (B, 10).
        is_right : torch.Tensor
            MANO asset side after sample normalization. Shape: (B,); false
            routes through native left even though pose is canonical-right.

        Returns
        -------
        torch.Tensor
            Float32 wrist-centred joints in canonical-right coordinates and
            natural order. Shape: (B, 21, 3), units metres.
        """
        right_mask = is_right.bool()
        left_mask = ~right_mask
        pose_fp32 = pose.float()
        shape_fp32 = shape.float()
        with torch.autocast(device_type=pose.device.type, enabled=False):
            joints = pose_fp32.new_empty(pose.shape[0], 21, 3)
            if left_mask.any():
                left_pose = cast(Tensor, flip_mano_pose(pose_fp32[left_mask], "rmt"))
                left_joints = self.left_layer.forward_joints(
                    left_pose[:, :1], left_pose[:, 1:], shape_fp32[left_mask]
                )
                joints[left_mask] = torch.stack(
                    [-left_joints[..., 0], left_joints[..., 1], left_joints[..., 2]],
                    dim=-1,
                )
            if right_mask.any():
                right_pose = pose_fp32[right_mask]
                joints[right_mask] = self.right_layer.forward_joints(
                    right_pose[:, :1], right_pose[:, 1:], shape_fp32[right_mask]
                )
        return joints
