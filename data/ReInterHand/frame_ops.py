"""Pure image and hand geometry operations for ReInterHand frame assembly."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .._base.joint_supervision import joint_image_support

__all__ = ["bbox_xywh_to_corners", "compute_joint_validity", "project_camera_points"]


def bbox_xywh_to_corners(bbox: NDArray[np.floating]) -> NDArray[np.float32]:
    """Convert an ``xywh`` box into four pixel-space crop corners."""
    x_coord, y_coord, width, height = np.asarray(bbox, dtype=np.float32).reshape(4)
    return np.asarray(
        [
            [x_coord, y_coord],
            [x_coord + width, y_coord],
            [x_coord + width, y_coord + height],
            [x_coord, y_coord + height],
        ],
        dtype=np.float32,
    )


def project_camera_points(
    points_camera: NDArray[np.floating], intrinsics: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Project OpenCV camera-space metric points into source-image pixels."""
    points = np.asarray(points_camera, dtype=np.float32).reshape(-1, 3)
    camera_matrix = np.asarray(intrinsics, dtype=np.float32).reshape(3, 3)
    projected = points @ camera_matrix.T
    return np.asarray(projected[:, :2] / projected[:, 2:3], dtype=np.float32)


def compute_joint_validity(
    joint3d_camera: NDArray[np.floating],
    joint2d: NDArray[np.floating],
    image_hw: tuple[int, int],
    *,
    source_valid: NDArray[np.bool_] | NDArray[np.integer],
    hand_type_valid: bool,
) -> NDArray[np.bool_]:
    """Tighten source validity with hand-type and observable geometry.

    ReInterHand joints are MANO-derived, so the source mask marks
    derivation validity only; observable geometry is the only tightening
    signal and the result is never an occlusion-visibility mask.

    Parameters
    ----------
    joint3d_camera : numpy.ndarray
        Natural-order camera-space joints in metres. Shape: (J, 3).
    joint2d : numpy.ndarray
        Source- or model-image pixel coordinates. Shape: (J, 2).
    image_hw : tuple[int, int]
        Image height and width in pixels.
    source_valid : numpy.ndarray
        Source joint-validity mask. Shape: (J,). It can only be tightened.
    hand_type_valid : bool
        Source confidence in the frame-level hand-type classification.

    Returns
    -------
    numpy.ndarray
        Derived mask aligned with natural MANO joint order. Dtype: bool.
    """
    return (
        joint_image_support(
            np.asarray(joint3d_camera), np.asarray(joint2d), image_hw
        )
        & np.asarray(source_valid, dtype=np.bool_).reshape(-1)
        & bool(hand_type_valid)
    )
