"""Pure frame-level operations derived from HO3Dv3 annotations."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "compute_joint_validity",
    "project_camera_points",
    "sample_ambihand_hand_rvc",
    "transform_object_vertices",
]


def project_camera_points(
    points3d: NDArray[np.floating], intrinsics: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Project OpenCV camera-space points into image pixel coordinates.

    Parameters
    ----------
    points3d : numpy.ndarray
        Camera-space points in meters. Shape: (P, 3).
    intrinsics : numpy.ndarray
        Pixel-space camera intrinsics. Shape: (3, 3).

    Returns
    -------
    numpy.ndarray
        Pixel coordinates. Shape: (P, 2). Dtype: float32.
    """
    points = np.asarray(points3d, dtype=np.float32)
    camera_matrix = np.asarray(intrinsics, dtype=np.float32).reshape(3, 3)
    projected = points / (points[:, 2:3] + np.float32(1e-8)) @ camera_matrix.T
    return np.asarray(projected[:, :2], dtype=np.float32)


def compute_joint_validity(
    joint3d: NDArray[np.floating],
    joint2d: NDArray[np.floating],
    image_hw: tuple[int, int],
) -> NDArray[np.bool_]:
    """Compute image-bound, positive-depth, finite joint validity."""
    image_height, image_width = image_hw
    valid = np.ones((joint3d.shape[0],), dtype=np.bool_)
    valid &= (joint2d[:, 0] >= 0.0) & (joint2d[:, 0] < image_width)
    valid &= (joint2d[:, 1] >= 0.0) & (joint2d[:, 1] < image_height)
    valid &= joint3d[:, 2] > 0.0
    valid &= np.isfinite(joint3d).all(axis=1)
    valid &= np.isfinite(joint2d).all(axis=1)
    return valid


def sample_ambihand_hand_rvc(
    finger_pose_banks: tuple[NDArray[np.float32], ...],
    *,
    num_hypotheses: int,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """Sample complete hand-pose hypotheses from five AmbiHand banks.

    The supplied generator owns and advances the sampling sequence.

    Returns
    -------
    numpy.ndarray
        Hand-only axis-angle hypotheses. Shape: (N, 15, 3). Dtype: float32.
    """
    if len(finger_pose_banks) != 5:
        raise ValueError(
            "AmbiHand sampling requires exactly five finger pose banks, "
            f"got {len(finger_pose_banks)}"
        )
    if num_hypotheses <= 0:
        raise ValueError(f"num_hypotheses must be positive, got {num_hypotheses}")

    sampled_fingers = np.empty((num_hypotheses, 5, 3, 3), dtype=np.float32)
    for finger_idx, raw_pose_bank in enumerate(finger_pose_banks):
        pose_bank = np.asarray(raw_pose_bank, dtype=np.float32)
        if pose_bank.ndim != 3 or pose_bank.shape[1:] != (3, 3):
            raise ValueError(
                f"AmbiHand finger {finger_idx} pose bank must have shape "
                f"(H_i, 3, 3), got {pose_bank.shape}"
            )
        if len(pose_bank) == 0:
            raise ValueError(
                f"AmbiHand finger {finger_idx} pose bank must be non-empty"
            )
        sample_indices = rng.integers(0, len(pose_bank), size=num_hypotheses)
        sampled_fingers[:, finger_idx] = pose_bank[sample_indices]
    return sampled_fingers.reshape(num_hypotheses, 15, 3)


def transform_object_vertices(
    vertices: NDArray[np.floating], transform: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Transform object-local vertices into the OpenCV camera frame."""
    object_vertices = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    object_to_camera = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    return np.asarray(
        (object_to_camera[:3, :3] @ object_vertices.T).T + object_to_camera[:3, 3],
        dtype=np.float32,
    )
