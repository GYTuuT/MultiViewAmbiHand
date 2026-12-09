"""Project the Contact4D Exo fisheye and rectify a local pinhole image."""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from .._base.joint_supervision import joints_inside_image

__all__ = [
    "crop_calibration",
    "image_support",
    "hand_projection",
    "project_source_hand",
    "local_pinhole",
    "rectify_image",
]


def crop_calibration(
    source_K: NDArray[np.float32],
    box: tuple[int, int, int, int],
    output_wh: tuple[int, int] | None = None,
) -> tuple[NDArray[np.float32], tuple[int, int]]:
    """Express fisheye intrinsics and dimensions in the cropped JPEG domain."""
    left, top, right, bottom = box
    crop_wh = (right - left, bottom - top)
    image_K = source_K.copy()
    image_K[:2, 2] -= (left, top)
    if output_wh is None:
        return image_K, crop_wh
    scale_xy = np.asarray(output_wh, dtype=np.float64) / crop_wh
    image_K[:2, :2] *= scale_xy[:, None]
    image_K[:2, 2] = (image_K[:2, 2] + 0.5) * scale_xy - 0.5
    return image_K, output_wh


def image_support(
    joints_cam: NDArray[np.floating],
    pixels: NDArray[np.floating],
    image_wh: NDArray[np.integer] | tuple[int, int],
) -> NDArray[np.bool_]:
    """Identify positive-depth joints inside the specified pixel domain."""
    return (joints_cam[..., 2] > 0) & joints_inside_image(
        pixels, (int(image_wh[1]), int(image_wh[0]))
    )


def project_source_hand(
    joints_cam: NDArray[np.floating],
    intrinsics: NDArray[np.floating],
    distortion: NDArray[np.floating],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return normalized rays and their fisheye pixels before rectification."""
    with np.errstate(divide="ignore", invalid="ignore"):
        rays = np.asarray(joints_cam[:, :2] / joints_cam[:, 2:], dtype=np.float32)
    if not np.isfinite(joints_cam).all() or not np.isfinite(rays).all():
        return rays, np.full_like(rays, np.nan)
    pixels = cast(
        NDArray[np.float32],
        cv2.fisheye.distortPoints(rays.reshape(-1, 1, 2), intrinsics, distortion),
    ).reshape(-1, 2)
    return rays, pixels


def hand_projection(
    joints_cam: NDArray[np.floating],
    intrinsics: NDArray[np.floating],
    distortion: NDArray[np.floating],
    image_wh: NDArray[np.integer] | tuple[int, int],
) -> tuple[NDArray[np.float32], NDArray[np.bool_], bool]:
    """Return pinhole rays, fisheye image support, and local crop eligibility."""
    rays, pixels = project_source_hand(joints_cam, intrinsics, distortion)
    support = image_support(joints_cam, pixels, image_wh)
    crop_valid = bool(support.sum() >= 2 and np.ptp(rays[support], axis=0).max() > 0)
    return rays, support, crop_valid


def local_pinhole(
    rays: NDArray[np.float32], size: int, bbox_expansion: float
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Map normalized rays to a square intermediate image without rotating axes.

    Leave room for the subsequent expanded crop and its geometric augmentation.
    """
    low, high = rays.min(axis=0), rays.max(axis=0)
    focal = size / (2.0 * bbox_expansion * float((high - low).max()))
    principal = (size - 1) / 2.0 - (low + high) * (focal / 2.0)
    intrinsics = np.array(
        [[focal, 0, principal[0]], [0, focal, principal[1]], [0, 0, 1]],
        dtype=np.float32,
    )
    return (rays * focal + principal).astype(np.float32), intrinsics


def rectify_image(
    image: NDArray[np.uint8],
    intrinsics: NDArray[np.float32],
    distortion: NDArray[np.float32],
    local_intrinsics: NDArray[np.float32],
    size: int,
) -> NDArray[np.uint8]:
    """Sample original RGB at the rays of a same-axis local pinhole camera."""
    map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
        intrinsics,
        distortion,
        np.eye(3),
        local_intrinsics,
        (size, size),
        cv2.CV_32FC1,
    )
    return cast(NDArray[np.uint8], cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR))
