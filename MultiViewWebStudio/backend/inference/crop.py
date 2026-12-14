"""Match Swarm training's square crops and canonical-right image space."""

from typing import cast

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from common.training.dataprocessing.single_warp_augmentation import (
    CropResizeOp,
    SingleWarpAugmentState,
)

__all__ = ["CROP_SIZE", "crop_hand", "render_crop", "scorer_affine"]

CROP_SIZE = 256
_CROP = CropResizeOp((CROP_SIZE, CROP_SIZE), bbox_expansion=1.5)
_PIXEL_FLIP = np.array(
    [[-1, 0, CROP_SIZE - 1], [0, 1, 0], [0, 0, 1]], dtype=np.float32
)
_CAMERA_FLIP = np.diag(np.array([-1, 1, 1], dtype=np.float32))


def crop_hand(
    image_bgr: np.ndarray, box_xyxy: np.ndarray, k: np.ndarray, is_right: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return canonical RGB, original-to-crop affine and canonical-camera K."""
    state = SingleWarpAugmentState(
        cast(NDArray[np.uint8], cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)),
        pts2d=box_xyxy.astype(np.float32).reshape(2, 2),
        cam_K=k.astype(np.float32),
    )
    cropped = _CROP.apply(state, _CROP.sample(state))
    affine = cropped.extras["crop_transform"]
    canonical_k = affine @ state.cam_K
    if is_right:
        return cropped.image, affine, canonical_k
    return (
        cv2.flip(cropped.image, 1),
        _PIXEL_FLIP @ affine,
        _PIXEL_FLIP @ canonical_k @ _CAMERA_FLIP,
    )


def render_crop(image_bgr: np.ndarray, image_to_crop: np.ndarray) -> np.ndarray:
    """Rasterize saved crop geometry, including training's post-warp left mirror."""
    if image_to_crop[0, 0] < 0:
        affine = _PIXEL_FLIP @ image_to_crop
        return cv2.flip(
            cv2.warpAffine(image_bgr, affine[:2], (CROP_SIZE, CROP_SIZE)), 1
        )
    return cv2.warpAffine(image_bgr, image_to_crop[:2], (CROP_SIZE, CROP_SIZE))


def scorer_affine(
    image_to_crop: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    """Map original pixels to the selector's [0,W] × [0,H] align-corners grid."""
    # Swarm heatmap cell x lives at x * crop_width / W. The selector maps W
    # to sample index W-1, so the conversion must account for both scales.
    scale = image_to_crop.new_tensor(
        [
            width**2 / (CROP_SIZE * (width - 1)),
            height**2 / (CROP_SIZE * (height - 1)),
        ]
    )
    return image_to_crop[..., :2, :] * scale[:, None]
