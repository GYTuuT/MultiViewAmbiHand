"""Adapt axis angles and distribute wrist twist along the ARMANO forearm."""

import torch
from torch import Tensor

from .model import ArmanoBasic

__all__ = ["RotVectorArmanoLayer"]


class RotVectorArmanoLayer(ArmanoBasic):
    """ARMANO layer that accepts axis-angle rotation vectors.

    The wrist rotation ``(B, 1, 3)`` is divided by the four arm-node count in
    axis-angle space and chained along the forearm, distributing the forearm
    twist evenly.  The division happens before the Rodrigues conversion, so
    four chained sub-rotations compose the full wrist twist exactly for a
    fixed axis and approximately otherwise.

    See Also
    --------
    ArmanoBasic : for full parameter documentation and forward-pass details.
    """

    def __init__(self, model_path: str, **kwargs) -> None:
        super().__init__(model_path, **kwargs)

    def name(self) -> str:
        return "RotVectorArmanoLayer"

    def forward(  # type: ignore[override]
        self,
        global_rvc: Tensor,
        finger_rvc: Tensor,
        wrist_rvc: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Forward pass with axis-angle inputs. See :meth:`ArmanoBasic.forward`.

        Parameters
        ----------
        global_rvc : Tensor
            Global wrist rotation vector. Shape ``(B, 1, 3)``.
        finger_rvc : Tensor
            Per-finger-joint rotation vectors in kintree order.
            Shape ``(B, 15, 3)``.
        wrist_rvc : Tensor
            Forearm twist rotation vector distributed over the arm chain.
            Shape ``(B, 1, 3)``.
        shape : Tensor
            Shape parameters (betas). Shape ``(B, 10)``.
        trans : Tensor or None
            Global translation applied after LBS. Shape ``(B, 3)``.
        """
        arm_rvc = (wrist_rvc / self.arm_node_count).expand(
            -1, self.arm_node_count, -1
        )
        global_rmt = self.batch_rodrigues(global_rvc.reshape(-1, 3)).reshape(
            -1, 1, 3, 3
        )
        finger_rmt = self.batch_rodrigues(finger_rvc.reshape(-1, 3)).reshape(
            -1, 15, 3, 3
        )
        arm_rmt = self.batch_rodrigues(arm_rvc.reshape(-1, 3)).reshape(
            -1, self.arm_node_count, 3, 3
        )
        limb_rmt = torch.cat([finger_rmt, arm_rmt], dim=1)

        return super().forward(global_rmt, limb_rmt, shape, trans)

    @staticmethod
    def batch_rodrigues(rotation_vector: Tensor) -> Tensor:
        """Convert axis-angle vectors to rotation matrices via Rodrigues' formula.

        Implements ``R = I + sin(θ) K + (1 − cos(θ)) K²`` where ``K`` is the
        skew-symmetric matrix of the unit rotation axis.

        Parameters
        ----------
        rotation_vector : Tensor
            Axis-angle vectors. Shape ``(N, 3)``.

        Returns
        -------
        Tensor
            Rotation matrices. Shape ``(N, 3, 3)``.
        """
        batch_size = rotation_vector.shape[0]
        device, dtype = rotation_vector.device, rotation_vector.dtype

        angle = torch.norm(rotation_vector + 1e-8, dim=1, keepdim=True)
        axis = rotation_vector / (angle + 1e-8)

        cos_angle = torch.cos(angle).unsqueeze(-1)
        sin_angle = torch.sin(angle).unsqueeze(-1)

        rx, ry, rz = axis[:, 0], axis[:, 1], axis[:, 2]
        zeros = torch.zeros_like(rx)

        K = torch.stack(
            [
                torch.stack([zeros, -rz, ry], dim=1),
                torch.stack([rz, zeros, -rx], dim=1),
                torch.stack([-ry, rx, zeros], dim=1),
            ],
            dim=1,
        )

        identity = (
            torch.eye(3, dtype=dtype, device=device)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
        )
        rotation_matrix = (
            identity + sin_angle * K + (1 - cos_angle) * torch.bmm(K, K)
        )

        return rotation_matrix
