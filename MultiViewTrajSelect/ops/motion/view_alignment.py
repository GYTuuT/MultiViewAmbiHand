"""Align source Motion increments to a common reference frame."""

import torch
from torch import Tensor

from common.utils.geometry.rotation_conversions_native import (
    matrix_to_quaternion,
    quaternion_to_matrix,
)

__all__ = ["motion_delta_to_reference"]


def motion_delta_to_reference(
    delta_camera: Tensor, previous_rotation: Tensor, current_rotation: Tensor
) -> Tensor:
    """Align root increments while retaining camera-invariant finger increments.

    Parameters
    ----------
    delta_camera : Tensor
        Source-restored wxyz ``(...,E,S,16,4)`` increments: root followed by
        fifteen cumulative root-relative fingers, in MANO parameter order.
    previous_rotation, current_rotation : Tensor
        Camera-to-reference ``(...,E,3,3)`` at the two endpoints, on the
        same device and dtype as the deltas.

    Returns
    -------
    Tensor
        Same layout/device/dtype. Only root is transformed as A_cur D A_prev.T;
        root-relative fingers are invariant even when endpoint cameras differ.
    """
    root = (
        current_rotation[..., None, :, :]
        @ quaternion_to_matrix(delta_camera[..., 0, :])
        @ previous_rotation[..., None, :, :].transpose(-1, -2)
    )
    return torch.cat(
        (matrix_to_quaternion(root).unsqueeze(-2), delta_camera[..., 1:, :]), dim=-2
    )
