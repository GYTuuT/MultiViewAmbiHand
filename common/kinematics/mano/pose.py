"""MANO pose means, finger order, handedness, and parent-frame conversions."""

import numpy as np
import torch
from numpy import ndarray
from torch import Tensor

__all__ = [
    "Mano_Rotvec_Mean_Left",
    "Mano_Rotvec_Mean_Right",
    "convert_finger_order",
    "flip_mano_pose",
    "mano_local_to_global_rotations",
    "mano_global_to_local_rotations",
]


# fmt: off
# MANO pose-mean rotation vectors for the right hand (48D, 16 joints × 3).
Mano_Rotvec_Mean_Right = [
    0.        ,  0.        ,  0.        ,  0.11167871, -0.04289218,  0.41644183,
    0.10881133,  0.06598568,  0.75622000, -0.09639297,  0.09091566,  0.18845929,
   -0.11809504, -0.05094385,  0.52958450, -0.14369841, -0.05524170,  0.70485710,
   -0.01918292,  0.09233685,  0.33791350, -0.45703298,  0.19628395,  0.62545750,
   -0.21465237,  0.06599829,  0.50689423, -0.36972436,  0.06034463,  0.07949023,
   -0.14186970,  0.08585263,  0.63552827, -0.30334160,  0.05788098,  0.63138920,
   -0.17612089,  0.13209307,  0.37335458,  0.85096430, -0.27692273,  0.09154807,
   -0.49983943, -0.02655647, -0.05288088,  0.53555920, -0.04596104,  0.27735803,
]
# Left-hand mean: same magnitudes as right but with y,z signs flipped (see flip_mano_pose).
Mano_Rotvec_Mean_Left = [
    0.        ,  0.        ,  0.        ,  0.11167871,  0.04289218, -0.41644183,
    0.10881133, -0.06598568, -0.75622000, -0.09639297, -0.09091566, -0.18845929,
   -0.11809504,  0.05094385, -0.52958450, -0.14369841,  0.05524170, -0.70485710,
   -0.01918292, -0.09233685, -0.33791350, -0.45703298, -0.19628395, -0.62545750,
   -0.21465237, -0.06599829, -0.50689423, -0.36972436, -0.06034463, -0.07949023,
   -0.14186970, -0.08585263, -0.63552827, -0.30334160, -0.05788098, -0.63138920,
   -0.17612089, -0.13209307, -0.37335458,  0.85096430,  0.27692273, -0.09154807,
   -0.49983943,  0.02655647,  0.05288088,  0.53555920,  0.04596104, -0.27735803,
]

# Joint order mapping: official SMPL-X canonical order vs custom natural order


# Offical MANO Joints Order ('smplx')     |         Custom (Nature) Joints Order
#      ------------------------------     |        ------------------------------
#             19    18                    |                16    12
# TIP     20   |    |    17               |           20    |    |    8
#         |    |    |    |                |            |    |    |    |
# DIP     9   12    6    3   16           |           19   15    11   7    4
#         |    |    |    |    |           |            |    |    |    |    |
# PIP     8   11    5    2   15           |           18   14    10   6    3
#         |    |    |    |    |           |            |    |    |    |    |
# MCP     7   10    4    1   14           |           17   13    9    5   2
#          \   |    |   /   /             |             \   |    |   /   /
#            \  \   /  /  13              |               \  \   /  /   1
#              \   /                      |                 \   /
# Root           0                        |                   0
#   -------------------------------       |        ------------------------------
# fmt: on


def convert_finger_order(
    inputs: ndarray | Tensor, conversion_type: str, dim: int = 1
) -> ndarray | Tensor:
    """Reorder a finger dimension between SMPL-X canonical and natural ordering.

    SMPL-X canonical: ``[index, middle, pinky, ring, thumb]``
    Natural order:    ``[thumb, index, middle, ring, pinky]``

    Parameters
    ----------
    inputs : ndarray or Tensor
        Array / tensor with a finger dimension of size 5.
    conversion_type : str
        ``'mano2nature'`` or ``'nature2mano'``.
    dim : int
        Axis along which to reorder (default 1).

    Returns
    -------
    ndarray or Tensor
        Same type and shape as *inputs*, with the finger axis reordered.

    Raises
    ------
    ValueError
        If ``conversion_type`` is invalid or the target dimension is not size 5.
    """
    if conversion_type not in ["mano2nature", "nature2mano"]:
        raise ValueError(
            f"Invalid conversion_type: {conversion_type}. Must be 'mano2nature' or 'nature2mano'"
        )

    if dim < 0:
        dim = len(inputs.shape) + dim

    if inputs.shape[dim] != 5:
        raise ValueError(
            f"Expected 5 fingers in dimension {dim}, got {inputs.shape[dim]}"
        )

    if conversion_type == "mano2nature":
        reorder_indices = [4, 0, 1, 3, 2]
    else:
        reorder_indices = [1, 2, 4, 3, 0]

    indexing: list = [slice(None)] * len(inputs.shape)
    indexing[dim] = reorder_indices

    return inputs[tuple(indexing)]


def flip_mano_pose(pose: Tensor | ndarray, representation: str) -> Tensor | ndarray:
    """Mirror a hand pose across the YZ-plane to convert between left and right.

    Applies the conjugate transformation ``R' = S @ R @ S`` where
    ``S = diag(1, −1, −1)``.  The operation is an involution: applying it
    twice recovers the original pose.

    Parameters
    ----------
    pose : Tensor or ndarray
        Hand pose in the specified representation.
    representation : str
        ``'rvc'`` (axis-angle), ``'rmt'`` (rotation matrix), or
        ``'quat'`` (quaternion).

    Returns
    -------
    Tensor or ndarray
        Flipped pose; same type, dtype, device, and shape as input.

    Raises
    ------
    ValueError
        If ``representation`` is unsupported or the trailing shape does not
        match the expected dimension for the chosen representation.
    TypeError
        If *pose* is neither a :class:`torch.Tensor` nor a :class:`numpy.ndarray`.

    Notes
    -----
    Per-element flip rules:

    - **rvc**: ``[rx, ry, rz] → [rx, −ry, −rz]``
    - **rmt**: ``R → S @ R @ S``
    - **quat**: ``[w, x, y, z] → [w, x, −y, −z]``
    """
    if representation not in {"rvc", "rmt", "quat"}:
        raise ValueError(
            f"Invalid representation: '{representation}'. "
            "Expected one of ['rvc', 'rmt', 'quat']"
        )

    is_torch = isinstance(pose, Tensor)
    is_numpy = isinstance(pose, np.ndarray)

    if not (is_torch or is_numpy):
        raise TypeError(
            f"Expected torch.Tensor or numpy.ndarray, got {type(pose).__name__}"
        )

    if representation == "rvc":
        if pose.shape[-1] != 3:
            raise ValueError(
                f"Axis-angle representation requires shape [..., 3], got {pose.shape}"
            )
        if is_torch:
            flip_mask = pose.new_tensor([1.0, -1.0, -1.0])
        else:
            flip_mask = np.array([1.0, -1.0, -1.0], dtype=pose.dtype)
        return pose * flip_mask

    elif representation == "rmt":
        if pose.shape[-2:] != (3, 3):
            raise ValueError(
                f"Rotation matrix requires shape [..., 3, 3], got {pose.shape}"
            )
        if is_torch:
            reflection = torch.diag(pose.new_tensor([1.0, -1.0, -1.0]))
        else:
            reflection = np.diag(np.array([1.0, -1.0, -1.0], dtype=pose.dtype))
        return reflection @ pose @ reflection

    else:  # quat
        if pose.shape[-1] != 4:
            raise ValueError(
                f"Quaternion representation requires shape [..., 4], got {pose.shape}"
            )
        if is_torch:
            flip_mask = pose.new_tensor([1.0, 1.0, -1.0, -1.0])
        else:
            flip_mask = np.array([1.0, 1.0, -1.0, -1.0], dtype=pose.dtype)
        return pose * flip_mask


def mano_local_to_global_rotations(pose: Tensor) -> Tensor:
    """Accumulate MANO rotations along the five three-joint finger chains.

    ``pose`` has shape ``(..., 16, 3, 3)`` in root-first natural order. Its
    root is global and its finger rotations are parent-relative. The result
    expresses every joint in the same external frame as the root rotation
    (usually the camera).
    Shape and translation are unnecessary. Dtype and gradients are preserved;
    matrix products disable autocast so mixed-precision contexts keep
    input-dtype precision.
    """
    root = pose[..., :1, :, :]
    fingers = pose[..., 1:, :, :].reshape(*pose.shape[:-3], 5, 3, 3, 3)
    with torch.autocast(device_type=pose.device.type, enabled=False):
        first = root @ fingers[..., 0, :, :]
        second = first @ fingers[..., 1, :, :]
        third = second @ fingers[..., 2, :, :]
    global_fingers = torch.stack((first, second, third), dim=-3)
    return torch.cat((root, global_fingers.flatten(-4, -3)), dim=-3)


def mano_global_to_local_rotations(pose: Tensor) -> Tensor:
    """Recover MANO root-global/finger-local rotations from global rotations.

    Input and output have shape ``(..., 16, 3, 3)`` in root-first natural
    order. Each child uses its same-frame parent's transpose:
    ``L_child = G_parent.T @ G_child``. Dtype and gradients are preserved;
    matrix products disable autocast so mixed-precision contexts keep
    input-dtype precision.
    """
    root = pose[..., :1, :, :]
    fingers = pose[..., 1:, :, :].reshape(*pose.shape[:-3], 5, 3, 3, 3)
    with torch.autocast(device_type=pose.device.type, enabled=False):
        first = root.transpose(-2, -1) @ fingers[..., 0, :, :]
        remaining = (
            fingers[..., :-1, :, :].transpose(-2, -1) @ fingers[..., 1:, :, :]
        )
    local_fingers = torch.cat((first.unsqueeze(-3), remaining), dim=-3)
    return torch.cat((root, local_fingers.flatten(-4, -3)), dim=-3)
