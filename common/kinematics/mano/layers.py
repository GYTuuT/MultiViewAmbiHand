"""Adapt MANO matrix, axis-angle, and quaternion inputs to the Torch model."""

import torch
from torch import Tensor

from .model import ManoBasic

__all__ = ["RotMatrixManolayer", "RotVectorManolayer", "RotQuaternionManolayer"]


class RotMatrixManolayer(ManoBasic):
    """MANO layer that accepts rotation matrices directly.

    Delegates to :class:`ManoBasic.forward` without any format conversion.
    Optionally validates rotation-matrix orthogonality via
    :meth:`_validate_rotation_matrix`.

    See Also
    --------
    ManoBasic : for full parameter documentation and forward-pass details.
    """

    def __init__(self, model_path: str, hand_type: str, **kwargs) -> None:
        super().__init__(model_path, hand_type, **kwargs)

    def name(self) -> str:
        return "RotMatrixManolayer"

    def forward(
        self,
        global_rmt: Tensor,
        finger_rmt: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Forward pass with rotation-matrix inputs. See :meth:`ManoBasic.forward`."""
        return super().forward(global_rmt, finger_rmt, shape, trans)

    @staticmethod
    def _validate_rotation_matrix(
        rotation_matrix: Tensor, tensor_name: str, tolerance: float = 1e-4
    ) -> None:
        """Verify that matrices are valid rotations: ``R @ Rᵀ = I`` and ``det(R) = 1``.

        Parameters
        ----------
        rotation_matrix : Tensor
            Rotation matrices of any leading batch shape with trailing ``(3, 3)``.
        tensor_name : str
            Name used in error messages.
        tolerance : float
            Maximum allowed absolute deviation from identity / unit determinant.

        Raises
        ------
        ValueError
            If orthogonality or determinant constraints are violated.
        """
        R = rotation_matrix.reshape(-1, 3, 3)

        should_be_identity = torch.bmm(R, R.transpose(-2, -1))
        identity = (
            torch.eye(3, device=R.device, dtype=R.dtype)
            .unsqueeze(0)
            .expand_as(should_be_identity)
        )

        orthogonality_error = torch.abs(should_be_identity - identity).max()
        if orthogonality_error > tolerance:
            raise ValueError(
                f"{tensor_name} matrices are not orthogonal. "
                f"Max error: {orthogonality_error:.6f}, tolerance: {tolerance}"
            )

        det = torch.det(R)
        det_error = torch.abs(det - 1.0).max()
        if det_error > tolerance:
            raise ValueError(
                f"{tensor_name} matrices have invalid determinants. "
                f"Max error: {det_error:.6f}, tolerance: {tolerance}"
            )


class RotVectorManolayer(ManoBasic):
    """MANO layer that accepts axis-angle rotation vectors.

    Internally converts rotation vectors to matrices via Rodrigues' formula
    before calling :class:`ManoBasic.forward`.

    See Also
    --------
    ManoBasic : for full parameter documentation and forward-pass details.
    """

    def __init__(self, model_path: str, hand_type: str, **kwargs) -> None:
        super().__init__(model_path, hand_type, **kwargs)

    def name(self) -> str:
        return "RotVectorManolayer"

    def forward(  # type: ignore[override]
        self,
        global_rvc: Tensor,
        finger_rvc: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Forward pass with axis-angle inputs. See :meth:`ManoBasic.forward`."""
        global_rmt = self.batch_rodrigues(global_rvc.reshape(-1, 3)).reshape(
            -1, 1, 3, 3
        )
        finger_rmt = self.batch_rodrigues(finger_rvc.reshape(-1, 3)).reshape(
            -1, 15, 3, 3
        )

        return super().forward(global_rmt, finger_rmt, shape, trans)

    def forward_joints(  # type: ignore[override]
        self,
        global_rvc: Tensor,
        finger_rvc: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> Tensor:
        """Joints-only forward with axis-angle inputs. See :meth:`ManoBasic.forward_joints`."""
        global_rmt = self.batch_rodrigues(global_rvc.reshape(-1, 3)).reshape(
            -1, 1, 3, 3
        )
        finger_rmt = self.batch_rodrigues(finger_rvc.reshape(-1, 3)).reshape(
            -1, 15, 3, 3
        )

        return super().forward_joints(global_rmt, finger_rmt, shape, trans)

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


class RotQuaternionManolayer(ManoBasic):
    """MANO layer that accepts quaternion inputs ``(w, x, y, z)``.

    Converts quaternions to rotation matrices before calling
    :class:`ManoBasic.forward`.

    See Also
    --------
    ManoBasic : for full parameter documentation and forward-pass details.
    """

    def __init__(self, model_path: str, hand_type: str, **kwargs) -> None:
        super().__init__(model_path, hand_type, **kwargs)

    def name(self) -> str:
        return "RotQuaternionManolayer"

    def forward(  # type: ignore[override]
        self,
        global_quat: Tensor,
        finger_quat: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Forward pass with quaternion inputs. See :meth:`ManoBasic.forward`."""
        global_rmt = self.quat2rmt(global_quat.reshape(-1, 4)).reshape(-1, 1, 3, 3)
        finger_rmt = self.quat2rmt(finger_quat.reshape(-1, 4)).reshape(-1, 15, 3, 3)

        return super().forward(global_rmt, finger_rmt, shape, trans)

    def forward_joints(  # type: ignore[override]
        self,
        global_quat: Tensor,
        finger_quat: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> Tensor:
        """Joints-only forward with quaternion inputs. See :meth:`ManoBasic.forward_joints`."""
        global_rmt = self.quat2rmt(global_quat.reshape(-1, 4)).reshape(-1, 1, 3, 3)
        finger_rmt = self.quat2rmt(finger_quat.reshape(-1, 4)).reshape(-1, 15, 3, 3)

        return super().forward_joints(global_rmt, finger_rmt, shape, trans)

    @staticmethod
    def quat2rmt(quat: Tensor) -> Tensor:
        """Convert quaternions ``(w, x, y, z)`` to rotation matrices.

        Parameters
        ----------
        quat : Tensor
            Quaternions with leading batch dimensions. Trailing shape ``(4,)``.

        Returns
        -------
        Tensor
            Rotation matrices. Trailing shape ``(3, 3)``.
        """
        r, i, j, k = torch.unbind(quat, -1)
        two_s = 2.0 / (quat * quat).sum(-1)

        o = torch.stack(
            (
                1 - two_s * (j * j + k * k),
                two_s * (i * j - k * r),
                two_s * (i * k + j * r),
                two_s * (i * j + k * r),
                1 - two_s * (i * i + k * k),
                two_s * (j * k - i * r),
                two_s * (i * k - j * r),
                two_s * (j * k + i * r),
                1 - two_s * (i * i + j * j),
            ),
            -1,
        )
        return o.reshape(quat.shape[:-1] + (3, 3))
