"""Derive image support and object geometry from TACO camera-space truth."""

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
    """Project native camera geometry with the release pinhole convention.

    Parameters
    ----------
    points3d : numpy.ndarray
        OpenCV camera-space metric points (P,3).
    intrinsics : numpy.ndarray
        Pixel-space K (3,3).

    Returns
    -------
    numpy.ndarray
        Float32 pixel coordinates (P,2). Depth division retains the frame
        pipeline's 1e-8 metre epsilon; image support is computed separately.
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
    """Intersect geometric image support with any earlier source support.

    Parameters
    ----------
    joint3d, joint2d : numpy.ndarray
        OpenCV metric joints (J,3) and pixel projections (J,2).
    image_hw : tuple of int
        Current image height and width in pixels.
    source_valid : numpy.ndarray or None
        Optional bool (J,) earlier support; unsupported joints stay invalid.

    Returns
    -------
    numpy.ndarray
        Bool (J,), finite joints with positive depth and in-image pixels.
    """
    valid = joint_image_support(joint3d, joint2d, image_hw)
    if source_valid is not None:
        valid &= np.asarray(source_valid, dtype=np.bool_)
    return valid


def transform_object_vertices(
    vertices: NDArray[np.floating], transform: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Place canonical object geometry in the observed camera frame.

    Parameters
    ----------
    vertices : numpy.ndarray
        Object-local vertices (V,3), in metres.
    transform : numpy.ndarray
        Object-to-OpenCV-camera transform (4,4), with metric translation.

    Returns
    -------
    numpy.ndarray
        Float32 camera-space vertices (V,3), applying R @ p + t.
    """
    vertices = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    return np.asarray(vertices @ transform[:3, :3].T + transform[:3, 3], np.float32)
