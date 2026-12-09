"""Derive image-bound joint validity from SynGraspXL source-MANO geometry."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .._base.joint_supervision import joint_image_support

__all__ = ["compute_joint_validity"]


def compute_joint_validity(
    joint3d: NDArray[np.floating],
    joint2d: NDArray[np.floating],
    image_hw: tuple[int, int],
) -> NDArray[np.bool_]:
    """Mark finite, positive-depth joints within the current image bounds.

    Parameters
    ----------
    joint3d : numpy.ndarray
        OpenCV camera joints in metres, shape (J,3).
    joint2d : numpy.ndarray
        Corresponding pixel projections, shape (J,2).
    image_hw : tuple[int, int]
        Current image height and width in pixels.

    Returns
    -------
    numpy.ndarray
        Boolean (J,) validity. This mask does not measure occlusion.
    """
    return joint_image_support(joint3d, joint2d, image_hw)
