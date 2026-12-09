"""Pure frame-level operations derived from H2O3D annotations."""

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
        Camera-space points in meters with positive depth. Shape: (P, 3).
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
    source_valid: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    """Combine source annotation validity with image-bound geometry validity.

    The geometric test keeps only joints with positive depth, finite values,
    and projections inside the image. Source validity can only remove joints;
    it never re-enables a joint the official annotation marks invalid.

    Parameters
    ----------
    joint3d : numpy.ndarray
        OpenCV camera-space joints in meters. Shape: (J, 3).
    joint2d : numpy.ndarray
        Pixel-space joint projections. Shape: (J, 2).
    image_hw : tuple[int, int]
        Image ``(height, width)`` in pixels.
    source_valid : numpy.ndarray or None, default=None
        Official per-joint validity masks. Shape: (J,).

    Returns
    -------
    numpy.ndarray
        Combined validity. Shape: (J,). Dtype: bool.
    """
    valid = joint_image_support(joint3d, joint2d, image_hw)
    if source_valid is not None:
        valid &= np.asarray(source_valid, dtype=np.bool_)
    return valid


def transform_object_vertices(
    vertices: NDArray[np.floating], transform: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Transform object-local vertices into the OpenCV camera frame.

    Parameters
    ----------
    vertices : numpy.ndarray
        Object-local vertices in meters. Shape: (V, 3).
    transform : numpy.ndarray
        Object-to-OpenCV-camera rigid transform. Shape: (4, 4).

    Returns
    -------
    numpy.ndarray
        Camera-space vertices. Shape: (V, 3). Dtype: float32.
    """
    object_vertices = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    object_to_camera = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    return np.asarray(
        (object_to_camera[:3, :3] @ object_vertices.T).T + object_to_camera[:3, 3],
        dtype=np.float32,
    )
