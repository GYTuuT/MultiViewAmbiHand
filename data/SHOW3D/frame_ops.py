"""Project SHOW3D camera-space joints and retain original-image support."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .._base.joint_supervision import joint_image_support

__all__ = ["project_camera_points", "compute_joint_validity"]


def project_camera_points(
    points3d: NDArray[np.floating], intrinsics: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Project metric OpenCV points (J,3) with pixel K (3,3) to float32 (J,2).

    Zero-depth points project to nonfinite pixels and are removed by
    compute_joint_validity; negative-depth points remain unsupported.
    """
    projected = points3d @ intrinsics.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(projected[..., :2] / projected[..., 2:], np.float32)


def compute_joint_validity(
    joint3d: NDArray[np.floating],
    joint2d: NDArray[np.floating],
    image_hw: tuple[int, int],
) -> NDArray[np.bool_]:
    """Return (J,) finite, positive-depth original-image support.

    Points are OpenCV camera metres (J,3); projections are pixels (J,2).
    image_hw is (height,width). This mask does not describe occlusion.
    """
    return joint_image_support(joint3d, joint2d, image_hw)
