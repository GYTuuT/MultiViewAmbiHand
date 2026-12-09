"""Shared OpenCV pinhole calibration calculations for capture IO."""

from typing import Any

import cv2
import numpy as np

__all__ = ["camera_matrix", "distortion_coefficients", "corrected_camera_matrix"]


def camera_matrix(intrinsic: dict[str, Any]) -> np.ndarray:
    """Build float32 K from named source focal lengths and principal point."""
    return np.array(
        [
            [intrinsic["fx"], 0, intrinsic["cx"]],
            [0, intrinsic["fy"], intrinsic["cy"]],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )


def distortion_coefficients(intrinsic: dict[str, Any]) -> np.ndarray:
    """Return OpenCV Brown coefficients in k1,k2,p1,p2,k3 order."""
    return np.asarray(
        [intrinsic[key] for key in ("k1", "k2", "p1", "p2", "k3")], dtype=np.float32
    )


def corrected_camera_matrix(
    camera_k: np.ndarray, distortion: np.ndarray, image_size_hw: tuple[int, int]
) -> np.ndarray:
    """Keep the full source field with alpha=1 and unchanged image dimensions."""
    height, width = image_size_hw
    corrected, _ = cv2.getOptimalNewCameraMatrix(
        camera_k, distortion, (width, height), 1.0, (width, height)
    )
    return np.asarray(corrected, dtype=np.float32)
