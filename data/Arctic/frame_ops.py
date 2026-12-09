"""Pure frame-level operations derived from ARCTIC annotations."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .._base.joint_supervision import joint_image_support

__all__ = [
    "compute_joint_validity",
    "sample_ambihand_hand_rvc",
    "transform_articulated_object_vertices",
]


def compute_joint_validity(
    joint3d: NDArray[np.floating],
    joint2d: NDArray[np.floating],
    image_hw: tuple[int, int],
) -> NDArray[np.bool_]:
    """Derive finite, positive-depth joint validity inside image bounds."""
    return joint_image_support(joint3d, joint2d, image_hw)


def sample_ambihand_hand_rvc(
    finger_pose_banks: tuple[NDArray[np.float32], ...],
    *,
    num_hypotheses: int,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """Sample full-hand axis-angle hypotheses from five independent banks.

    The supplied generator owns and advances the random sequence. Each source
    bank is ordered exactly as stored by ARCTIC/AmbiHand.
    """
    if len(finger_pose_banks) != 5:
        raise ValueError(
            "AmbiHand sampling requires exactly five finger pose banks, "
            f"got {len(finger_pose_banks)}"
        )
    sampled = np.empty((num_hypotheses, 5, 3, 3), dtype=np.float32)
    for finger_idx, raw_bank in enumerate(finger_pose_banks):
        bank = np.asarray(raw_bank, dtype=np.float32).reshape(-1, 3, 3)
        if len(bank) == 0:
            raise ValueError(
                f"AmbiHand finger {finger_idx} pose bank must be non-empty"
            )
        indices = rng.integers(0, len(bank), size=num_hypotheses)
        sampled[:, finger_idx] = bank[indices]
    return sampled.reshape(num_hypotheses, 15, 3)


def transform_articulated_object_vertices(
    vertices: NDArray[np.floating],
    is_top: NDArray[np.bool_],
    transforms: NDArray[np.floating],
) -> NDArray[np.float32]:
    """Transform canonical mesh parts into the OpenCV camera frame.

    Parameters
    ----------
    vertices : numpy.ndarray
        Object-local vertices in metres. Shape: (V, 3).
    is_top : numpy.ndarray
        Top-part membership aligned with vertices. Shape: (V,). Dtype: bool.
    transforms : numpy.ndarray
        Object-part-to-camera transforms ordered ``[top, bottom]``.
        Shape: (2, 4, 4).
    """
    source = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    top_mask = np.asarray(is_top, dtype=np.bool_).reshape(len(source))
    object_to_camera = np.asarray(transforms, dtype=np.float32).reshape(2, 4, 4)
    result = np.empty_like(source)
    for part_idx, mask in enumerate((top_mask, ~top_mask)):
        rotation = object_to_camera[part_idx, :3, :3]
        translation = object_to_camera[part_idx, :3, 3]
        result[mask] = source[mask] @ rotation.T + translation
    return result
