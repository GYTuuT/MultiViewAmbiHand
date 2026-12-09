"""Adapt NIMBLE axis-angle and quaternion inputs to the three-tissue model."""

from torch import Tensor

from .model import NimbleBasic, NimbleOutput

__all__ = ["RotVectorNimbleLayer", "RotQuaternionNimbleLayer"]


class RotVectorNimbleLayer(NimbleBasic):
    """Adapt NIMBLE root and 19 non-root axis angles to the matrix core.

    Parameters
    ----------
    model_path : str or Path
        Prepared model directory. Other constructor parameters are inherited
        from ``NimbleBasic``.
    """

    def forward(  # type: ignore[override]
        self,
        global_rvc: Tensor,
        finger_rvc: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> NimbleOutput:
        """Decode axis angles in radians.

        Parameters
        ----------
        global_rvc : Tensor
            Root axis angle. Shape: (B, 1, 3).
        finger_rvc : Tensor
            Native non-root axis angles. Shape: (B, 19, 3).
        shape : Tensor
            Normalized shape coefficients. Shape: (B, shape_ncomps).
        trans : Tensor or None
            Translation in metres. Shape: (B, 3).

        Returns
        -------
        NimbleOutput
            Same geometry and frame semantics as ``NimbleBasic.forward``.
        """
        # Defer common.utils' eager renderer imports until an adapter is used.
        from common.utils.geometry.rotation_conversions import axis_angle_to_matrix

        return super().forward(
            axis_angle_to_matrix(global_rvc.to(self.verts_template)),
            axis_angle_to_matrix(finger_rvc.to(self.verts_template)),
            shape,
            trans,
        )


class RotQuaternionNimbleLayer(NimbleBasic):
    """Adapt real-first NIMBLE quaternions to the matrix core.

    Parameters
    ----------
    model_path : str or Path
        Prepared model directory. Other constructor parameters are inherited
        from ``NimbleBasic``.
    """

    def forward(  # type: ignore[override]
        self,
        global_quat: Tensor,
        finger_quat: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> NimbleOutput:
        """Decode nonzero wxyz quaternions.

        Parameters
        ----------
        global_quat : Tensor
            Root quaternion. Shape: (B, 1, 4).
        finger_quat : Tensor
            Native non-root quaternions. Shape: (B, 19, 4).
        shape : Tensor
            Normalized shape coefficients. Shape: (B, shape_ncomps).
        trans : Tensor or None
            Translation in metres. Shape: (B, 3).

        Returns
        -------
        NimbleOutput
            Same geometry and frame semantics as ``NimbleBasic.forward``.
        """
        from common.utils.geometry.rotation_conversions import quaternion_to_matrix

        return super().forward(
            quaternion_to_matrix(global_quat.to(self.verts_template)),
            quaternion_to_matrix(finger_quat.to(self.verts_template)),
            shape,
            trans,
        )
