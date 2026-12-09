"""Pure frame-level geometry derived from OakInk annotations."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .._base.joint_supervision import joint_image_support

__all__ = [
    "compute_joint_validity",
    "project_camera_points",
    "transform_object_vertices",
]


def project_camera_points(
    points3d: NDArray[np.floating], intrinsics: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Project OpenCV camera-space points into image pixel coordinates.

    Parameters
    ----------
    points3d : numpy.ndarray
        Camera-space points in meters. Shape: (P, 3).
    intrinsics : numpy.ndarray
        Pixel-space camera intrinsics. Shape: (3, 3).

    Returns
    -------
    numpy.ndarray
        Pixel coordinates. Shape: (P, 2). Dtype: float32.
    """
    points = np.asarray(points3d, dtype=np.float32)
    camera_matrix = np.asarray(intrinsics, dtype=np.float32).reshape(3, 3)
    projected = points / (points[:, 2:3] + np.float32(1e-8)) @ camera_matrix.T
    return np.asarray(projected[:, :2], dtype=np.float32)


def compute_joint_validity(
    joint3d: NDArray[np.floating],
    joint2d: NDArray[np.floating],
    image_hw: tuple[int, int],
) -> NDArray[np.bool_]:
    """Compute image-bound, positive-depth, finite joint validity."""
    return joint_image_support(joint3d, joint2d, image_hw)


def transform_object_vertices(
    vertices: NDArray[np.floating], transform: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Transform object-local vertices into the OpenCV camera frame."""
    object_vertices = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    object_to_camera = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    return np.asarray(
        (object_to_camera[:3, :3] @ object_vertices.T).T + object_to_camera[:3, 3],
        dtype=np.float32,
    )
