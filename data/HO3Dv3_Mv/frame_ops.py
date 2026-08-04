"""Pure geometry operations for HO3Dv3-Mv frame assembly."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "compute_joint_validity",
    "project_camera_points",
    "transform_object_vertices",
]


def project_camera_points(
    points_camera: NDArray[np.floating], intrinsics: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Project camera-space metric points into image pixel coordinates."""
    points = np.asarray(points_camera, dtype=np.float32).reshape(-1, 3)
    camera_matrix = np.asarray(intrinsics, dtype=np.float32).reshape(3, 3)
    homogeneous = points @ camera_matrix.T
    return np.asarray(homogeneous[:, :2] / homogeneous[:, 2:3], dtype=np.float32)


def compute_joint_validity(
    joint3d_camera: NDArray[np.floating],
    joint2d: NDArray[np.floating],
    image_hw: tuple[int, int],
) -> NDArray[np.bool_]:
    """Mark finite, positive-depth joints contained by an image.

    Parameters
    ----------
    joint3d_camera : numpy.ndarray
        Camera-space joints in metres. Shape: (J, 3).
    joint2d : numpy.ndarray
        Pixel coordinates aligned with ``image_hw``. Shape: (J, 2).
    image_hw : tuple[int, int]
        Image height and width in pixels.

    Returns
    -------
    numpy.ndarray
        Joint mask. Shape: (J,). Dtype: bool.
    """
    joints3d = np.asarray(joint3d_camera)
    joints2d = np.asarray(joint2d)
    image_height, image_width = image_hw
    valid = np.isfinite(joints3d).all(axis=1) & np.isfinite(joints2d).all(axis=1)
    valid &= joints3d[:, 2] > 0.0
    valid &= (joints2d[:, 0] >= 0.0) & (joints2d[:, 0] < image_width)
    valid &= (joints2d[:, 1] >= 0.0) & (joints2d[:, 1] < image_height)
    return np.asarray(valid, dtype=np.bool_)


def transform_object_vertices(
    vertices_object: NDArray[np.floating],
    transform_object_to_camera: NDArray[np.floating],
) -> NDArray[np.float32]:
    """Transform object-model vertices into the current camera frame."""
    vertices = np.asarray(vertices_object, dtype=np.float32).reshape(-1, 3)
    transform = np.asarray(transform_object_to_camera, dtype=np.float32).reshape(
        4, 4
    )
    return np.asarray(
        vertices @ transform[:3, :3].T + transform[:3, 3], dtype=np.float32
    )
