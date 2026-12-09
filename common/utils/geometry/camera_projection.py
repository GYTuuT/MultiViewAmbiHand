"""Camera projection, back-projection, and relative camera transforms."""

import os
import sys

sys.path.append(os.getcwd())

import numpy as np
import torch

Arr = np.ndarray | torch.Tensor

__all__ = [
    "perspective_projection",
    "inverse_perspective_projection",
    "compute_relative_camera_transform",
]


def _validate_and_broadcast_intrinsics(
    intrinsics: Arr, batch_size: int, is_tensor: bool
) -> Arr:
    """
    Validate and broadcast camera intrinsic matrices to match batch size.

    Args:
        intrinsics: Camera intrinsic matrices. Shape: [3, 3], [1, 3, 3], or [B, 3, 3].
        batch_size: Target batch size.
        is_tensor: Whether inputs are torch.Tensor (True) or np.ndarray (False).

    Returns:
        Broadcasted intrinsic matrices. Shape: [batch_size, 3, 3].

    Raises:
        AssertionError: If intrinsics shape is invalid or batch size mismatch.
    """
    if intrinsics.ndim == 2:
        # Single intrinsic matrix [3, 3], expand to batch dimension
        if intrinsics.shape != (3, 3):
            raise AssertionError(
                f"intrinsics should have shape [3, 3], [1, 3, 3], or [B, 3, 3], got {intrinsics.shape}"
            )
        if is_tensor:
            intrinsics_t = intrinsics  # type: ignore
            return intrinsics_t.unsqueeze(0).expand(batch_size, -1, -1)  # type: ignore
        else:
            return np.tile(intrinsics[None, ...], (batch_size, 1, 1))
    elif intrinsics.ndim == 3:
        if intrinsics.shape[-2:] != (3, 3):
            raise AssertionError(
                f"intrinsics should have shape [3, 3], [1, 3, 3], or [B, 3, 3], got {intrinsics.shape}"
            )
        intrinsics_batch = intrinsics.shape[0]
        if intrinsics_batch != batch_size and intrinsics_batch != 1:
            raise AssertionError(
                f"Batch size mismatch: expected {batch_size} or 1, got {intrinsics_batch}"
            )
        # Broadcast if needed
        if intrinsics_batch == 1 and batch_size > 1:
            if is_tensor:
                intrinsics_t = intrinsics  # type: ignore
                return intrinsics_t.expand(batch_size, -1, -1)  # type: ignore
            else:
                return np.tile(intrinsics, (batch_size, 1, 1))
        return intrinsics
    else:
        raise AssertionError(
            f"intrinsics should have shape [3, 3], [1, 3, 3], or [B, 3, 3], got {intrinsics.shape}"
        )


def perspective_projection(xyz: Arr, intrinsics: Arr, epsilon: float = 1e-5) -> Arr:
    """
    Compute the 2D projection using 3D coordinates and camera intrinsic matrix.

    This function performs perspective projection: projects 3D points (X, Y, Z) to 2D image
    coordinates (u, v) using the camera intrinsic matrix K:
        [u]     [fx  0  cx]   [X/Z]
        [v] = K [0  fy  cy] * [Y/Z]
        [1]     [0   0   1]   [ 1 ]

    Args:
        xyz: 3D coordinates. Shape: [B, N, 3] where B is batch size, N is number of points.
        intrinsics: Camera intrinsic matrices. Shape: [B, 3, 3] or [3, 3] (broadcastable).
            Each matrix should be of the form:
            [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]
        epsilon: Small value to prevent division by zero. Default: 1e-5.

    Returns:
        Projected 2D coordinates. Shape: [B, N, 2] where the last dimension is [u, v].

    Raises:
        AssertionError: If input shapes are invalid.
        ValueError: If inputs are not of the same type (both numpy or both torch).
    """
    # Type checking
    is_tensor = isinstance(xyz, torch.Tensor)
    if is_tensor:
        if not isinstance(intrinsics, torch.Tensor):
            raise ValueError("Both xyz and intrinsics must be torch.Tensor")
    else:
        if not isinstance(intrinsics, np.ndarray):
            raise ValueError("Both xyz and intrinsics must be np.ndarray")

    # Validate input shapes
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise AssertionError(f"xyz should have shape [B, N, 3], got {xyz.shape}")

    # Validate and broadcast intrinsics to match batch size
    intrinsics = _validate_and_broadcast_intrinsics(
        intrinsics, xyz.shape[0], is_tensor
    )

    # Perspective division: normalize by depth (Z coordinate)
    # Add epsilon to prevent division by zero
    z = xyz[..., 2:3] + epsilon  # [B, N, 1]
    xyz_normalized = xyz / z  # [B, N, 3]

    # Apply intrinsic matrix: uv = K @ xyz_normalized
    # For batch matrix multiplication: [B, N, 3] @ [B, 3, 3]^T -> [B, N, 3]
    if is_tensor:
        # Use @ operator for batch matrix multiplication
        uv = xyz_normalized @ intrinsics.transpose(-1, -2)
    else:
        # For numpy, use einsum for batch matrix multiplication
        intrinsics_T = np.transpose(
            intrinsics, (0, 2, 1)
        )  # [B, 3, 3] -> [B, 3, 3]^T
        uv = np.einsum("bnj,bjk->bnk", xyz_normalized, intrinsics_T)

    # Extract u, v coordinates (first two components)
    return uv[..., :2]


def inverse_perspective_projection(uv: Arr, depth: Arr, intrinsics: Arr) -> Arr:
    """
    Compute 3D coordinates from 2D image coordinates, depth, and camera intrinsic matrix.

    This function performs inverse perspective projection: reconstructs 3D points from 2D
    image coordinates (u, v) and depth Z using the camera intrinsic matrix K:
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        Z = depth

    Args:
        uv: 2D image coordinates. Shape: [B, N, 2] where B is batch size, N is number of points.
            The last dimension is [u, v].
        depth: Depth values (Z coordinates). Shape: [B, N, 1].
        intrinsics: Camera intrinsic matrices. Shape: [B, 3, 3] or [3, 3] (broadcastable).
            Each matrix should be of the form:
            [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]

    Returns:
        3D coordinates. Shape: [B, N, 3] where the last dimension is [X, Y, Z].

    Raises:
        AssertionError: If input shapes are invalid.
        ValueError: If inputs are not of the same type (both numpy or both torch).
    """
    # Type checking
    is_tensor = isinstance(uv, torch.Tensor)
    if is_tensor:
        if not isinstance(depth, torch.Tensor) or not isinstance(
            intrinsics, torch.Tensor
        ):
            raise ValueError("All inputs must be torch.Tensor")
    else:
        if not isinstance(depth, np.ndarray) or not isinstance(
            intrinsics, np.ndarray
        ):
            raise ValueError("All inputs must be np.ndarray")

    # Validate input shapes - only support batched inputs
    if uv.ndim != 3 or uv.shape[-1] != 2:
        raise AssertionError(f"uv should have shape [B, N, 2], got {uv.shape}")
    batch_size, num_points = uv.shape[:2]

    if depth.ndim != 3 or depth.shape[-1] != 1:
        raise AssertionError(f"depth should have shape [B, N, 1], got {depth.shape}")
    if depth.shape[:2] != (batch_size, num_points):
        raise AssertionError(
            f"Shape mismatch: uv has shape {uv.shape[:2]}, depth has shape {depth.shape[:2]}"
        )

    # Validate and broadcast intrinsics to match batch size
    intrinsics = _validate_and_broadcast_intrinsics(
        intrinsics, batch_size, is_tensor
    )

    # Extract intrinsic parameters
    # fx = intrinsics[:, 0, 0], fy = intrinsics[:, 1, 1]
    # cx = intrinsics[:, 0, 2], cy = intrinsics[:, 1, 2]
    fx = intrinsics[:, 0:1, 0:1]  # [B, 1, 1]
    fy = intrinsics[:, 1:2, 1:2]  # [B, 1, 1]
    cx = intrinsics[:, 0:1, 2:3]  # [B, 1, 1]
    cy = intrinsics[:, 1:2, 2:3]  # [B, 1, 1]

    # Compute 3D coordinates
    # X = (u - cx) * Z / fx
    # Y = (v - cy) * Z / fy
    # Z = depth
    u = uv[..., 0:1]  # [B, N, 1]
    v = uv[..., 1:2]  # [B, N, 1]

    x = (u - cx) * depth / fx  # [B, N, 1]
    y = (v - cy) * depth / fy  # [B, N, 1]
    z = depth  # [B, N, 1]

    # Concatenate to form [X, Y, Z]
    if is_tensor:
        xyz = torch.cat([x, y, z], dim=-1)  # type: ignore  # [B, N, 3]
    else:
        xyz = np.concatenate([x, y, z], axis=-1)  # [B, N, 3]

    return xyz


def compute_relative_camera_transform(extrinsic_a: Arr, extrinsic_b: Arr) -> Arr:
    """Compute the relative camera transform from camera A to camera B.

    Given two world-to-camera 4×4 extrinsic matrices, compute the homogeneous
    transform that maps points from camera A's coordinate system to camera B's
    coordinate system.

    Derivation::

        x_a = E_a @ x_world
        x_b = E_b @ x_world
        =>  x_b = E_b @ inv(E_a) @ x_a

    Therefore: ``T_{A→B} = E_b @ inv(E_a)``.

    Args:
        extrinsic_a: World-to-camera extrinsic matrix for camera A.
            Shape: (..., 4, 4).
        extrinsic_b: World-to-camera extrinsic matrix for camera B.
            Shape: (..., 4, 4).

    Returns:
        Homogeneous transform from camera A to camera B coordinates.
        Shape: (..., 4, 4). The returned type matches the input type.

    Raises:
        TypeError: If the two inputs are not of the same type (both
            ``torch.Tensor`` or both ``np.ndarray``).
    """
    if type(extrinsic_a) is not type(extrinsic_b):
        raise TypeError(
            f"extrinsic_a and extrinsic_b must have the same type, "
            f"got {type(extrinsic_a)} and {type(extrinsic_b)}."
        )

    if isinstance(extrinsic_a, torch.Tensor):
        return extrinsic_b @ torch.linalg.inv(extrinsic_a)
    return extrinsic_b @ np.linalg.inv(extrinsic_a)
