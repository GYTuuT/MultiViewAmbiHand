"""Measure geometric support in HRDexDB JPEGs and model crops."""

import numpy as np
from numpy.typing import NDArray

from .._base.joint_supervision import joint_image_support

__all__ = ["compute_joint_support"]


def compute_joint_support(
    joint3d: NDArray[np.floating],
    joint2d: NDArray[np.floating],
    image_hw: tuple[int, int],
) -> NDArray[np.bool_]:
    """Identify joints with finite positive depth and in-image projections.

    Parameters
    ----------
    joint3d, joint2d : ndarray
        Camera-space metres (..., J, 3) and pixel coordinates (..., J, 2).
    image_hw : tuple[int, int]
        Height and width of the images that define the pixel bounds.

    Returns
    -------
    ndarray
        Geometric support of shape (..., J).
    """
    return joint_image_support(joint3d, joint2d, image_hw)
