"""Bilateral MANO resources, neutral shape geometry and joint decoding."""

from copy import deepcopy
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from common.kinematics import RotMatrixManolayer
from common.utils.geometry.camera_models import PinholeCamera, ProjectionModel
from common.utils.geometry.rotation_conversions_native import quaternion_to_matrix

from .numeric_policy import validate_dtype

__all__ = ["HandModel", "neutral_shape_metric", "decode_mano_joints"]


class HandModel:
    """Own the MANO layers and cached neutral-shape metrics for selection.

    Parameters
    ----------
    mano_model_path : str
        Directory with native left and right MANO assets.
    device, dtype
        Candidate and scoring device and floating-point precision. Shape
        metrics and graph results are stored on CPU.
    projection_model : ProjectionModel
        Camera projection implementation matching the supplied calibration.
    mano_backend : {"torch", "native"}
        MANO backend for candidate joint decoding on the scoring device.
    """

    def __init__(
        self,
        mano_model_path: str,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        projection_model: ProjectionModel = PinholeCamera,
        mano_backend: Literal["torch", "native"] = "native",
    ) -> None:
        validate_dtype(dtype)
        self.device = torch.device(device)
        self.dtype = dtype
        self.projection_model = projection_model
        self._left = (
            RotMatrixManolayer(mano_model_path, "left", backend=mano_backend)
            .to(device=self.device, dtype=dtype)
            .eval()
        )
        self._right = (
            RotMatrixManolayer(mano_model_path, "right", backend=mano_backend)
            .to(device=self.device, dtype=dtype)
            .eval()
        )
        self._shape_metrics = {}

    def layer(self, is_right: bool) -> RotMatrixManolayer:
        """Get the matrix-input MANO decoder for the physical hand side."""
        return self._right if is_right else self._left

    def shape_metric(self, is_right: bool):
        """Get the cached neutral-mesh shape metric for the given hand side."""
        if is_right not in self._shape_metrics:
            self._shape_metrics[is_right] = neutral_shape_metric(
                self.layer(is_right)
            )
        return self._shape_metrics[is_right]


@torch.no_grad()
def neutral_shape_metric(
    mano: RotMatrixManolayer,
) -> NDArray[np.float32 | np.float64]:
    """Build a CPU input-dtype (10,10) neutral-mesh metric in squared millimetres.

    Decode eleven neutral shapes with Torch on CPU so both candidate backends
    share the same calibration. Subtract the natural root before forming the basis.
    The returned Gram matrix measures RMS over all vertices, not beta norm.
    """
    layer = deepcopy(mano).cpu()
    layer.backend = "torch"
    beta = torch.cat((torch.zeros(1, 10), torch.eye(10))).to(layer.verts_template)
    identity = torch.eye(3, dtype=beta.dtype, device=beta.device)
    neutral_rotations = identity.expand(len(beta), 16, 3, 3)
    vertices, joints = layer(
        neutral_rotations[:, :1], neutral_rotations[:, 1:], beta
    )
    vertices = (vertices - joints[:, :1]) * 1000
    basis = (vertices[1:] - vertices[:1]).reshape(10, -1).numpy()
    return basis @ basis.T / vertices.shape[1]


def decode_mano_joints(
    mano: RotMatrixManolayer,
    pose_reference: Tensor,
    translation_reference: Tensor,
    mano_shape: Tensor,
) -> Tensor:
    """Decode corresponding joints for complete reference-frame MANO poses.

    Parameters
    ----------
    mano : RotMatrixManolayer
        Decoder matching handedness, floating dtype and device.
    pose_reference : Tensor
        Unit wxyz poses (...,C,16,4), root rotation followed by fifteen local rotations.
    translation_reference : Tensor
        Candidate roots (...,C,3) in reference-frame metres.
    mano_shape : Tensor
        Shared shape (...,10); candidate poses and joints use this same geometry.

    Returns
    -------
    Tensor
        Natural-order reference joints (...,C,21,3), in metres on the input device.
    """
    rotations = quaternion_to_matrix(pose_reference.reshape(-1, 16, 4))
    return mano.forward_joints(
        rotations[:, :1],
        rotations[:, 1:],
        mano_shape.unsqueeze(-2)
        .expand(*pose_reference.shape[:-2], 10)
        .reshape(-1, 10),
        translation_reference.reshape(-1, 3),
    ).reshape(*pose_reference.shape[:-2], 21, 3)
