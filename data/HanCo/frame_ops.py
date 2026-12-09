"""Pure geometry operations for HanCo frame assembly."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .._base.joint_supervision import joint_image_support

__all__ = ["compute_joint_validity", "project_camera_points"]


def project_camera_points(
    points_camera: NDArray[np.floating], intrinsics: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Project camera-space metric points into image pixel coordinates.

    Parameters
    ----------
    points_camera : numpy.ndarray
        Camera-space points in metres. Shape: (J, 3).
    intrinsics : numpy.ndarray
        Pixel camera matrix. Shape: (3, 3).

    Returns
    -------
    numpy.ndarray
        Image coordinates. Shape: (J, 2). Dtype: float32.
    """
    points = np.asarray(points_camera, dtype=np.float32).reshape(-1, 3)
    camera_matrix = np.asarray(intrinsics, dtype=np.float32).reshape(3, 3)
    projected = points @ camera_matrix.T
    return np.asarray(projected[:, :2] / projected[:, 2:3], dtype=np.float32)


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
    return joint_image_support(joint3d_camera, joint2d, image_hw)
