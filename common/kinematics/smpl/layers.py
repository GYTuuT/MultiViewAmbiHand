"""Adapt SMPL matrix, axis-angle, and quaternion inputs to the body model."""

import torch
from torch import Tensor

from .model import SmplBasic

__all__ = ["RotMatrixSmplLayer", "RotVectorSmplLayer", "RotQuaternionSmplLayer"]


class RotMatrixSmplLayer(SmplBasic):
    """SMPL layer with rotation matrix input, directly delegating to SmplBasic.

    Attributes
    ----------
    See SmplBasic for inherited attributes.
    """

    def __init__(self, model_path: str, **kwargs) -> None:
        """See Also
        --------
        SmplBasic.__init__ : Inherited without modification.
        """
        super().__init__(model_path, **kwargs)

    def name(self) -> str:
        """See Also
        --------
        SmplBasic.name : Inherited, returns 'RotMatrixSmplLayer'.
        """
        return "RotMatrixSmplLayer"

    def forward(
        self,
        global_rmt: Tensor,
        body_rmt: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
        scale: Tensor | None = None,
        return_lsp: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """See Also
        --------
        SmplBasic.forward : Inherited without modification.
        """
        return super().forward(global_rmt, body_rmt, shape, trans, scale, return_lsp)


class RotVectorSmplLayer(SmplBasic):
    """SMPL layer with rotation vector (axis-angle) input, converting to matrices internally.

    Attributes
    ----------
    See SmplBasic for inherited attributes.
    """

    def __init__(self, model_path: str, **kwargs) -> None:
        """See Also
        --------
        SmplBasic.__init__ : Inherited without modification.
        """
        super().__init__(model_path, **kwargs)

    def name(self) -> str:
        """See Also
        --------
        SmplBasic.name : Inherited, returns 'RotVectorSmplLayer'.
        """
        return "RotVectorSmplLayer"

    def forward(  # type: ignore[override]
        self,
        global_rvc: Tensor,
        body_rvc: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
        scale: Tensor | None = None,
        return_lsp: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Compute SMPL output from rotation vector (axis-angle) inputs.

        Extended from parent class to convert rotation vectors to matrices
        before delegating to SmplBasic.forward.

        Additional Parameters
        ---------------------
        global_rvc : Tensor
            Global rotation vector (axis-angle). Shape: (B, 1, 3).
        body_rvc : Tensor
            Body rotation vectors (axis-angle). Shape: (B, 23, 3).

        Notes
        -----
        Parameters shape, trans, scale, return_lsp are identical to
        SmplBasic.forward and are not repeated here.
        """
        # Convert rotation vectors to rotation matrices
        global_rmt = self.batch_rodrigues(global_rvc.reshape(-1, 3)).reshape(
            -1, 1, 3, 3
        )
        # (B*1, 3) -> (B*1, 3, 3) -> (B, 1, 3, 3)
        body_rmt = self.batch_rodrigues(body_rvc.reshape(-1, 3)).reshape(
            -1, 23, 3, 3
        )
        # (B*23, 3) -> (B*23, 3, 3) -> (B, 23, 3, 3)

        return super().forward(global_rmt, body_rmt, shape, trans, scale, return_lsp)

    @staticmethod
    def batch_rodrigues(rotation_vector: Tensor) -> Tensor:
        """Convert rotation vectors (axis-angle) to rotation matrices via Rodrigues' formula.

        Parameters
        ----------
        rotation_vector : Tensor
            Rotation vectors (axis-angle). Shape: (N, 3).

        Returns
        -------
        Tensor
            Rotation matrices. Shape: (N, 3, 3).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        batch_size = rotation_vector.shape[0]
        device, dtype = rotation_vector.device, rotation_vector.dtype

        # Compute rotation angle and axis
        angle = torch.norm(
            rotation_vector + 1e-8, dim=1, keepdim=True
        )  # (N, 3) -> (N, 1)
        axis = rotation_vector / (angle + 1e-8)  # (N, 3)

        # Rodrigues' formula components
        cos_angle = torch.cos(angle).unsqueeze(-1)  # (N, 1) -> (N, 1, 1)
        sin_angle = torch.sin(angle).unsqueeze(-1)  # (N, 1) -> (N, 1, 1)

        # Cross product matrix K
        rx, ry, rz = axis[:, 0], axis[:, 1], axis[:, 2]  # (N,)
        zeros = torch.zeros_like(rx)

        K = torch.stack(
            [
                torch.stack([zeros, -rz, ry], dim=1),
                torch.stack([rz, zeros, -rx], dim=1),
                torch.stack([-ry, rx, zeros], dim=1),
            ],
            dim=1,
        )  # (N, 3, 3)

        # Rodrigues' formula: R = I + sin(theta)K + (1-cos(theta))K^2
        identity = (
            torch.eye(3, dtype=dtype, device=device)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
        )
        rotation_matrix = (
            identity + sin_angle * K + (1 - cos_angle) * torch.bmm(K, K)
        )
        # (N, 3, 3) + (N, 1, 1)*(N, 3, 3) + (N, 1, 1)*(N, 3, 3) -> (N, 3, 3)

        return rotation_matrix


class RotQuaternionSmplLayer(SmplBasic):
    """SMPL layer with quaternion input, converting to rotation matrices internally.

    Quaternions use w-first convention: (w, x, y, z).

    Attributes
    ----------
    See SmplBasic for inherited attributes.
    """

    def __init__(self, model_path: str, **kwargs) -> None:
        """See Also
        --------
        SmplBasic.__init__ : Inherited without modification.
        """
        super().__init__(model_path, **kwargs)

    def name(self) -> str:
        """See Also
        --------
        SmplBasic.name : Inherited, returns 'RotQuaternionSmplLayer'.
        """
        return "RotQuaternionSmplLayer"

    def forward(  # type: ignore[override]
        self,
        global_quat: Tensor,
        body_quat: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
        scale: Tensor | None = None,
        return_lsp: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Compute SMPL output from quaternion inputs.

        Extended from parent class to convert quaternions to matrices
        before delegating to SmplBasic.forward.

        Additional Parameters
        ---------------------
        global_quat : Tensor
            Global rotation quaternion (w, x, y, z). Shape: (B, 1, 4).
        body_quat : Tensor
            Body rotation quaternions (w, x, y, z). Shape: (B, 23, 4).

        Notes
        -----
        Parameters shape, trans, scale, return_lsp are identical to
        SmplBasic.forward and are not repeated here.
        """
        # Convert rotation quaternions to rotation matrices
        global_rmt = self.quat2rmt(global_quat.reshape(-1, 4)).reshape(-1, 1, 3, 3)
        # (B*1, 4) -> (B*1, 3, 3) -> (B, 1, 3, 3)
        body_rmt = self.quat2rmt(body_quat.reshape(-1, 4)).reshape(-1, 23, 3, 3)
        # (B*23, 4) -> (B*23, 3, 3) -> (B, 23, 3, 3)

        return super().forward(global_rmt, body_rmt, shape, trans, scale, return_lsp)

    @staticmethod
    def quat2rmt(quat: Tensor) -> Tensor:
        """Convert quaternions (w-first) to rotation matrices.

        Implementation adapted from pytorch3d.transforms.quaternion_to_matrix.

        Parameters
        ----------
        quat : Tensor
            Quaternions with real part first. Shape: (..., 4).

        Returns
        -------
        Tensor
            Rotation matrices. Shape: (..., 3, 3).

        Raises
        ------
        None
            This method does not raise any exceptions.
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
        return o.reshape(quat.shape[:-1] + (3, 3))  # (..., 9) -> (..., 3, 3)
