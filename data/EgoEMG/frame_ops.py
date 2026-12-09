"""Project EgoEMG's native lenses and rectify hand regions to pinhole pixels."""

from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from ..Contact4D.frame_ops import local_pinhole

from .._base.joint_supervision import joints_inside_image

__all__ = [
    "image_support",
    "local_pinhole",
    "project_native",
    "rectify_image",
    "crop_support",
]

_PROJECT = {"equidistant": cv2.fisheye.projectPoints, "opencv": cv2.projectPoints}
_RECTIFY = {
    "equidistant": cv2.fisheye.initUndistortRectifyMap,
    "opencv": cv2.initUndistortRectifyMap,
}


def image_support(
    joints_cam: NDArray[np.floating],
    pixels: NDArray[np.floating],
    image_wh: NDArray[np.integer] | tuple[int, int],
) -> NDArray[np.bool_]:
    """Mask positive-depth points inside the pixel domain, preserving batch axes."""
    return (joints_cam[..., 2] > 0) & joints_inside_image(
        pixels, (int(image_wh[1]), int(image_wh[0]))
    )


def project_native(
    joints_cam: NDArray[np.floating],
    intrinsics: NDArray[np.float64],
    distortion: NDArray[np.float64],
    distortion_model: str,
) -> NDArray[np.float64]:
    """Project (...,3) camera-metre points into (...,2) original JPEG pixels."""
    points = np.ascontiguousarray(joints_cam, dtype=np.float64).reshape(-1, 1, 3)
    if not len(points):
        return np.empty((*joints_cam.shape[:-1], 2), dtype=np.float64)
    pixels, _ = _PROJECT[distortion_model](
        points, np.zeros(3), np.zeros(3), intrinsics, distortion
    )
    return pixels.reshape(*joints_cam.shape[:-1], 2)


def crop_support(
    joints_cam: NDArray[np.floating],
    pixels: NDArray[np.floating],
    image_wh: NDArray[np.integer],
) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.bool_]]:
    """Return pinhole rays, original-image support, and per-hand crop eligibility.

    Leading axes are preserved. The penultimate dimension indexes the 21 joints.
    A zero-depth point has undefined projection and is masked from support.
    """
    depth = joints_cam[..., 2:]
    rays = np.divide(
        joints_cam[..., :2],
        depth,
        out=np.zeros_like(joints_cam[..., :2]),
        where=depth != 0,
    ).astype(np.float32)
    support = image_support(joints_cam, pixels, image_wh) & np.isfinite(rays).all(
        axis=-1
    )
    low = np.where(support[..., None], rays, np.inf).min(axis=-2)
    high = np.where(support[..., None], rays, -np.inf).max(axis=-2)
    eligible = (support.sum(axis=-1) >= 2) & ((high - low).max(axis=-1) > 0)
    return rays, support, eligible


def rectify_image(
    image: NDArray[np.uint8],
    intrinsics: NDArray[np.float64],
    distortion: NDArray[np.float64],
    distortion_model: str,
    local_intrinsics: NDArray[np.float32],
    size: int,
) -> NDArray[np.uint8]:
    """Sample an RGB square with the same optical axes and the given pinhole K."""
    map_x, map_y = _RECTIFY[distortion_model](
        intrinsics,
        distortion,
        np.eye(3),
        local_intrinsics,
        (size, size),
        cv2.CV_32FC1,
    )
    return cast(NDArray[np.uint8], cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR))
