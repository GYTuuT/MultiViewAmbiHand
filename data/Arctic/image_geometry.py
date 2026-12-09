"""ARCTIC ego lens calibration and its fixed pinhole image geometry."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from numpy.typing import NDArray

__all__ = [
    "EGO_IMAGE_SIZE",
    "ego_pinhole_intrinsics",
    "project_distorted_points",
    "undistort_ego_image",
]

EGO_IMAGE_SIZE = (840, 600)  # width, height of the official 0.3-scale ego JPEG


def undistort_ego_image(
    image: NDArray[np.uint8],
    source_intrinsics: NDArray[np.floating],
    distortion: NDArray[np.floating],
) -> NDArray[np.uint8]:
    """Resample once into the fixed ego pinhole space, sharing lens maps."""
    map_x, map_y = _ego_maps(
        tuple(source_intrinsics.ravel()), tuple(distortion.ravel())
    )
    return np.asarray(
        cv2.remap(
            image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        ),
        dtype=np.uint8,
    )


@lru_cache(maxsize=8)
def _ego_maps(
    intrinsics: tuple[float, ...], distortion: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    source_k = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)
    coefficients = np.asarray(distortion, dtype=np.float64)
    return cv2.initUndistortRectifyMap(
        source_k,
        coefficients,
        np.eye(3),
        ego_pinhole_intrinsics(source_k, coefficients),
        EGO_IMAGE_SIZE,
        cv2.CV_32FC1,
    )


def ego_pinhole_intrinsics(
    source_intrinsics: NDArray[np.floating], distortion: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Retain the original ego field of view on an 840-by-600 pinhole canvas."""
    intrinsics, _ = cv2.getOptimalNewCameraMatrix(
        np.asarray(source_intrinsics, dtype=np.float64),
        np.asarray(distortion, dtype=np.float64),
        EGO_IMAGE_SIZE,
        1.0,
        EGO_IMAGE_SIZE,
    )
    return np.asarray(intrinsics, dtype=np.float32)


def project_distorted_points(
    points: NDArray[np.floating],
    intrinsics: NDArray[np.floating],
    distortion: NDArray[np.floating],
) -> NDArray[np.float32]:
    """Project camera-space geometry into the calibrated source pixel space."""
    projected, _ = cv2.projectPoints(
        np.asarray(points, dtype=np.float64).reshape(-1, 3),
        np.zeros(3),
        np.zeros(3),
        np.asarray(intrinsics, dtype=np.float64),
        np.asarray(distortion, dtype=np.float64),
    )
    return projected.reshape(*points.shape[:-1], 2).astype(np.float32)
