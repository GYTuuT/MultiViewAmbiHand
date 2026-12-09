"""Adapt anatomical finger angles to the MANO matrix decoder."""

import torch
from torch import Tensor
from torch.nn import functional as F

from common.utils.geometry.rotation_conversions import euler_angles_to_matrix

from .model import ManoBasic

__all__ = ["AnatomicalManoLayer"]


class AnatomicalManoLayer(ManoBasic):
    """Decode MANO with 22 independent anatomical finger angles.

    Axes come from the flat, mean-shape MANO skeleton for the selected hand.
    Rotations use the `XYZ` convention for twist, spread and bend. Fixed axes
    have zero angles. Callers control the range of the remaining angles.

    Notes
    -----
    The 22 angles are radians in MANO asset order. For each of the first four
    fingers (index, middle, pinky, ring), the controls are MCP spread and bend,
    PIP bend, and DIP bend. The last six are thumb CMC twist, spread and bend,
    thumb MCP spread and bend, and thumb IP bend. The public signs describe
    mirrored actions on the two hands.

    See Also
    --------
    ManoBasic : Constructor options, output coordinates and model assets.
    """

    anatomical_basis: Tensor

    def name(self) -> str:
        return "AnatomicalManoLayer"

    def _derive_joint_forward_buffers(self) -> dict[str, Tensor]:
        """Derive the anatomical basis whenever the template joints are rebuilt."""
        buffers = super()._derive_joint_forward_buffers()
        rest_joints = buffers["joint_template"]
        toward_parent = rest_joints[self.kintree_table[1:]] - rest_joints[1:]
        thumb_up_x = 1.0 if self.hand_type == "right" else -1.0
        # manotorch uses an oblique reference for the three thumb joints.
        reference_up = rest_joints.new_tensor(
            [[0.0, 1.0, 0.0]] * 12 + [[thumb_up_x, 1.0, 1.0]] * 3
        )
        twist_axis = F.normalize(toward_parent, dim=-1)
        bend_axis = F.normalize(torch.linalg.cross(twist_axis, reference_up), dim=-1)
        spread_axis = torch.linalg.cross(bend_axis, twist_axis)
        buffers["anatomical_basis"] = torch.stack(
            (twist_axis, spread_axis, bend_axis), dim=-1
        )
        return buffers

    def _finger_rotation_matrices(self, finger_angles: Tensor) -> Tensor:
        """Convert the public controls to parent-relative MANO rotations."""
        basis = self.anatomical_basis
        finger_angles = finger_angles.to(basis)
        non_thumb_angles, thumb_cmc, thumb_mcp, thumb_ip = finger_angles.split(
            (16, 3, 2, 1), dim=-1
        )
        mcp_spread, mcp_bend, pip_bend, dip_bend = non_thumb_angles.unflatten(
            -1, (4, 4)
        ).unbind(-1)
        zero = torch.zeros_like(mcp_spread)
        finger_euler = torch.stack(
            (
                torch.stack((zero, mcp_spread, mcp_bend), dim=-1),
                torch.stack((zero, zero, pip_bend), dim=-1),
                torch.stack((zero, zero, dip_bend), dim=-1),
            ),
            dim=-2,
        )
        thumb_euler = torch.stack(
            (thumb_cmc, F.pad(thumb_mcp, (1, 0)), F.pad(thumb_ip, (2, 0))), dim=-2
        )
        mano_euler = torch.cat((finger_euler.flatten(-3, -2), thumb_euler), dim=-2)
        if self.hand_type == "left":
            # Reflection reverses twist and spread in the left anatomical basis.
            mano_euler = torch.cat(
                (-mano_euler[..., :2], mano_euler[..., 2:]), dim=-1
            )

        with torch.autocast(device_type=basis.device.type, enabled=False):
            anatomy_rotations = euler_angles_to_matrix(mano_euler, "XYZ")
            identity = torch.eye(3, dtype=basis.dtype, device=basis.device)
            # Preserve exact identity at zero angles despite basis roundoff.
            rotation_offsets = basis @ (anatomy_rotations - identity)
            return identity + rotation_offsets @ basis.transpose(-2, -1)

    def forward(  # type: ignore[override]
        self,
        root_rmt: Tensor,
        finger_angles: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Decode the MANO mesh and natural-order joints from anatomical angles.

        Parameters
        ----------
        root_rmt : Tensor
            Global root rotation matrix. Shape: (B, 1, 3, 3).
        finger_angles : Tensor
            Anatomical angles in radians, ordered as in the class notes.
            Shape: (B, 22). Converted to the model buffer dtype and device.
        shape : Tensor
            MANO shape coefficients. Shape: (B, 10).
        trans : Tensor or None, default=None
            Global translation in metres. Shape: (B, 3).

        Returns
        -------
        tuple[Tensor, Tensor]
            Mesh vertices (B, 778, 3) and natural-order joints (B, 21, 3),
            in metres on the model's device.
        """
        return super().forward(
            root_rmt, self._finger_rotation_matrices(finger_angles), shape, trans
        )

    def forward_joints(  # type: ignore[override]
        self,
        root_rmt: Tensor,
        finger_angles: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> Tensor:
        """Decode natural-order joints with the same inputs as ``forward``.

        Returns
        -------
        Tensor
            Joints (B, 21, 3) in metres on the model's device.

        See Also
        --------
        AnatomicalManoLayer.forward : Input shapes, angle order and units.
        """
        return super().forward_joints(
            root_rmt, self._finger_rotation_matrices(finger_angles), shape, trans
        )
