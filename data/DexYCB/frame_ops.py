"""Pure frame-level operations derived from DexYCB annotations."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["compute_joint_validity", "sample_ambihand_hand_rvc"]


def compute_joint_validity(
    joint3d: NDArray[np.floating],
    joint2d: NDArray[np.floating],
    image_hw: tuple[int, int],
) -> NDArray[np.bool_]:
    """Compute source-image joint validity from geometry and image bounds.

    Parameters
    ----------
    joint3d : numpy.ndarray
        Camera-space joints in meters. Shape: (J, 3).
    joint2d : numpy.ndarray
        Source-image pixel coordinates. Shape: (J, 2).
    image_hw : tuple[int, int]
        Source image height and width in pixels.

    Returns
    -------
    numpy.ndarray
        Finite, positive-depth joints inside the image. Shape: (J,). Dtype: bool.
    """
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

    Each output combines one independently sampled row from each finger bank.
    The supplied random generator is advanced by this operation.

    Parameters
    ----------
    finger_pose_banks : tuple[numpy.ndarray, ...]
        Five per-finger pose banks. Each bank has shape ``(H_i, 3, 3)``.
    num_hypotheses : int
        Number of complete hand-pose hypotheses to sample.
    rng : numpy.random.Generator
        Generator whose state owns the sampling sequence.

    Returns
    -------
    numpy.ndarray
        Sampled hand axis-angle vectors. Shape: (N, 15, 3). Dtype: float32.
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
