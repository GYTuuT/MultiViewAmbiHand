"""WiLoR single-frame hand detection on CPU or CUDA."""

import platform
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.nn.utils import convert_conv2d_weight_memory_format
from torchvision.ops import nms

from ProjectPathManager import PROJECT_PATH_MANAGER

from .model import (
    KEYPOINT_COUNT,
    MAX_LEVEL_STRIDE,
    NUM_CLASSES,
    WiLoRDetectionNetwork,
)

__all__ = ["DEFAULT_WILOR_CHECKPOINT_PATH", "WiLoRDetections", "WiLoRHandDetector"]

DEFAULT_WILOR_CHECKPOINT_PATH = (
    PROJECT_PATH_MANAGER.repo_root
    / "checkpoints"
    / "PerViewMethods"
    / "WiLoRDetector"
    / "detector_state_dict.pt"
)
# Bound the NMS input on dense frames; matches the upstream detector's limit.
_MAX_NMS_CANDIDATES = 30000
_MAX_DETECTIONS = 300
# torchvision NMS is class-agnostic; this offset separates the two hand classes.
_CLASS_AWARE_NMS_OFFSET = 7680
_RIGHT_CLASS_ID = 1
_BOX_COLUMNS = slice(0, 4)
_CLASS_SCORE_COLUMNS = slice(4, 4 + NUM_CLASSES)
_KEYPOINT_COLUMNS = slice(4 + NUM_CLASSES, None)


@dataclass(frozen=True)
class _LetterboxTransform:
    """Map letterboxed network pixels back to source-image pixels.

    Attributes
    ----------
    source_hw : tuple[int, int]
        Source image height and width in pixels.
    resize_gain : float
        Scale applied to the source image before padding.
    pad_left_top : tuple[int, int]
        Left and top padding added after resizing.
    """

    source_hw: tuple[int, int]
    resize_gain: float
    pad_left_top: tuple[int, int]

    def to_source_xy(self, xy_network: torch.Tensor) -> torch.Tensor:
        """Map network-pixel ``(..., 2)`` coordinates to clamped source pixels."""
        source_height, source_width = self.source_hw
        pad_left, pad_top = self.pad_left_top
        source_x = (xy_network[..., 0] - pad_left) / self.resize_gain
        source_y = (xy_network[..., 1] - pad_top) / self.resize_gain
        return torch.stack(
            (source_x.clamp(0, source_width), source_y.clamp(0, source_height)),
            dim=-1,
        )


@dataclass(frozen=True)
class WiLoRDetections:
    """Carry same-row box, handedness and keypoint predictions in source space.

    Attributes
    ----------
    boxes_xyxy : numpy.ndarray
        Unexpanded float32 boxes in original-image pixels, shape ``(N, 4)``.
    scores : numpy.ndarray
        Float32 detection probabilities in descending order, shape ``(N,)``.
    class_ids : numpy.ndarray
        Int64 labels with ``0`` for left and ``1`` for right, shape ``(N,)``.
    is_right : numpy.ndarray
        Boolean handedness mask, shape ``(N,)``.
    keypoints_xy : numpy.ndarray
        Float32 points in original-image pixels and detector joint order,
        shape ``(N, 21, 2)``.
    keypoint_scores : numpy.ndarray
        Float32 probabilities, shape ``(N, 21)``.
    """

    boxes_xyxy: NDArray[np.float32]
    scores: NDArray[np.float32]
    class_ids: NDArray[np.int64]
    is_right: NDArray[np.bool_]
    keypoints_xy: NDArray[np.float32]
    keypoint_scores: NDArray[np.float32]

    def __len__(self) -> int:
        return len(self.boxes_xyxy)

    @classmethod
    def empty(cls) -> "WiLoRDetections":
        """Return zero detections with the same field dtypes and trailing axes."""
        return cls(
            boxes_xyxy=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            class_ids=np.empty((0,), dtype=np.int64),
            is_right=np.empty((0,), dtype=np.bool_),
            keypoints_xy=np.empty((0, KEYPOINT_COUNT, 2), dtype=np.float32),
            keypoint_scores=np.empty((0, KEYPOINT_COUNT), dtype=np.float32),
        )


def _letterbox(
    image_bgr: NDArray[np.uint8], image_size: int, device: torch.device
) -> tuple[torch.Tensor, _LetterboxTransform]:
    """Return normalized BCHW RGB and its source-coordinate transform.

    The long side is resized to ``image_size`` rounded up to
    ``MAX_LEVEL_STRIDE``; the short side is padded with gray to the same
    aligned size.
    """
    source_height, source_width = image_bgr.shape[:2]
    aligned_size = (image_size + MAX_LEVEL_STRIDE - 1) // MAX_LEVEL_STRIDE
    target_size = aligned_size * MAX_LEVEL_STRIDE
    resize_gain = target_size / max(source_height, source_width)
    resized_width = round(source_width * resize_gain)
    resized_height = round(source_height * resize_gain)
    pad_width = (target_size - resized_width) % MAX_LEVEL_STRIDE
    pad_height = (target_size - resized_height) % MAX_LEVEL_STRIDE
    pad_left = pad_width // 2
    pad_top = pad_height // 2
    resized_bgr = (
        image_bgr
        if (resized_width, resized_height) == (source_width, source_height)
        else cv2.resize(
            image_bgr,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )
    )
    padded_bgr = cv2.copyMakeBorder(
        resized_bgr,
        pad_top,
        pad_height - pad_top,
        pad_left,
        pad_width - pad_left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    image_rgb = (
        torch.from_numpy(padded_bgr)
        .unsqueeze(0)
        .to(device)
        .permute(0, 3, 1, 2)
        .flip(1)
        .contiguous()
        .float()
        .div_(255)
    )
    return image_rgb, _LetterboxTransform(
        source_hw=(source_height, source_width),
        resize_gain=resize_gain,
        pad_left_top=(pad_left, pad_top),
    )


def _select_candidates(
    raw_prediction: torch.Tensor, confidence: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return network-space boxes, scores, class ids, and keypoints.

    ``raw_prediction`` is the ``(1, 69, A)`` pose-head output for one image, so
    the batch axis is dropped and each remaining row is one anchor's columns:
    4 box values, ``NUM_CLASSES`` class scores, and 21 ``(x, y, score)``
    triples. Candidates below ``confidence`` and beyond the NMS input limit are
    discarded.
    """
    anchor_rows = raw_prediction[0].transpose(0, 1)
    class_scores, class_ids = anchor_rows[:, _CLASS_SCORE_COLUMNS].max(dim=1)
    candidate_indices = (class_scores > confidence).nonzero().flatten()
    if len(candidate_indices) > _MAX_NMS_CANDIDATES:
        top_order = class_scores[candidate_indices].argsort(descending=True)[
            :_MAX_NMS_CANDIDATES
        ]
        candidate_indices = candidate_indices[top_order]

    candidates = anchor_rows[candidate_indices]
    boxes_network_xywh = candidates[:, _BOX_COLUMNS]
    centers_xy = boxes_network_xywh[:, :2]
    half_sizes_wh = boxes_network_xywh[:, 2:4] / 2
    boxes_network_xyxy = torch.cat(
        (centers_xy - half_sizes_wh, centers_xy + half_sizes_wh), dim=1
    )
    keypoints_network = candidates[:, _KEYPOINT_COLUMNS].reshape(
        -1, KEYPOINT_COUNT, 3
    )
    return (
        boxes_network_xyxy,
        class_scores[candidate_indices],
        class_ids[candidate_indices],
        keypoints_network,
    )


def _class_aware_nms(
    boxes_network_xyxy: torch.Tensor,
    scores: torch.Tensor,
    class_ids: torch.Tensor,
    iou_threshold: float,
) -> torch.Tensor:
    """Return kept indices after suppressing overlaps separately per class.

    ``torchvision.ops.nms`` treats every box as one class. Adding a large
    per-class coordinate offset keeps a left-hand box from suppressing an
    overlapping right-hand box.
    """
    offset_boxes = boxes_network_xyxy + class_ids[:, None] * _CLASS_AWARE_NMS_OFFSET
    return nms(offset_boxes, scores, iou_threshold)[:_MAX_DETECTIONS]


def _restore_source_geometry(
    boxes_network_xyxy: torch.Tensor,
    keypoints_network: torch.Tensor,
    transform: _LetterboxTransform,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map network-space boxes and keypoints back to source-image pixels."""
    boxes_source_xyxy = transform.to_source_xy(
        boxes_network_xyxy.reshape(-1, 2)
    ).reshape(-1, 4)
    keypoints_source_xy = transform.to_source_xy(keypoints_network[..., :2])
    return boxes_source_xyxy, keypoints_source_xy


def _postprocess(
    raw_prediction: torch.Tensor,
    confidence: float,
    iou_threshold: float,
    transform: _LetterboxTransform,
) -> WiLoRDetections:
    """Select detections and restore their coordinates to source pixels."""
    (boxes_network_xyxy, scores, class_ids, keypoints_network) = _select_candidates(
        raw_prediction, confidence
    )
    if len(scores) == 0:
        return WiLoRDetections.empty()
    kept_indices = _class_aware_nms(
        boxes_network_xyxy, scores, class_ids, iou_threshold
    )
    boxes_source_xyxy, keypoints_source_xy = _restore_source_geometry(
        boxes_network_xyxy[kept_indices], keypoints_network[kept_indices], transform
    )
    kept_class_ids = class_ids[kept_indices]
    return WiLoRDetections(
        boxes_xyxy=boxes_source_xyxy.cpu().numpy(),
        scores=scores[kept_indices].cpu().numpy(),
        class_ids=kept_class_ids.cpu().numpy(),
        is_right=(kept_class_ids == _RIGHT_CLASS_ID).cpu().numpy(),
        keypoints_xy=keypoints_source_xy.cpu().numpy(),
        keypoint_scores=keypoints_network[kept_indices, :, 2].cpu().numpy(),
    )


def _load_network(checkpoint_path: Path) -> WiLoRDetectionNetwork:
    """Build the graph on the meta device and load the released tensors.

    Constructing on ``meta`` avoids allocating an uninitialized copy of every
    weight; ``assign=True`` then installs the checkpoint tensors directly.
    """
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    with torch.device("meta"):
        network = WiLoRDetectionNetwork()
    network.load_state_dict(state_dict, strict=True, assign=True)
    network.float().eval().requires_grad_(False)
    network.fuse()
    return network


def _enable_cpu_channels_last(network: nn.Module, device: torch.device) -> None:
    """Use channels-last convolutions on the x86 CPU oneDNN path.

    The conversion only helps when MKLDNN is available and enabled; other
    backends keep the default contiguous layout.
    """
    if device.type != "cpu":
        return
    if platform.system() not in {"Linux", "Windows"}:
        return
    if platform.machine() not in {"AMD64", "x86_64"}:
        return
    if not (torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled):
        return
    convert_conv2d_weight_memory_format(network, torch.channels_last)


class WiLoRHandDetector:
    """Load the WiLoR detector and run FP32 single-frame inference.

    Parameters
    ----------
    checkpoint_path : str or pathlib.Path, optional
        Pure tensor state dictionary produced by the WiLoR weight converter.
        Defaults to the project's
        ``checkpoints/PerViewMethods/WiLoRDetector/detector_state_dict.pt``.
    device : str or torch.device, default="cpu"
        Device for image preprocessing, inference, and NMS.

    Attributes
    ----------
    checkpoint_path : pathlib.Path
        The loaded tensor checkpoint.
    device : torch.device
        The inference device.
    """

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_WILOR_CHECKPOINT_PATH,
        device: str | torch.device = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        self._network = _load_network(self.checkpoint_path)
        _enable_cpu_channels_last(self._network, self.device)
        self._network.to(self.device)

    @torch.inference_mode()
    def predict_bgr(
        self,
        image_bgr: NDArray[np.uint8],
        *,
        confidence: float = 0.3,
        image_size: int = 512,
        iou_threshold: float = 0.7,
    ) -> WiLoRDetections:
        """Detect all surviving hands and their keypoints in one original image.

        Parameters
        ----------
        image_bgr : numpy.ndarray
            HWC uint8 image with three channels in OpenCV BGR order.
        confidence : float, default=0.3
            Keep candidates whose best class probability is above this threshold.
        image_size : int, default=512
            Long-side inference size, rounded up to a multiple of 32. The short
            side uses the smallest padding compatible with that stride.
        iou_threshold : float, default=0.7
            IoU threshold for class-aware NMS.

        Returns
        -------
        WiLoRDetections
            NumPy arrays with source-image coordinates and per-point scores.

        Raises
        ------
        ValueError
            If the image layout or dtype is invalid, or either threshold is
            outside the interval [0, 1].
        """
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(
                f"Expected an HWC BGR image, got shape {image_bgr.shape}"
            )
        if image_bgr.dtype != np.uint8:
            raise ValueError(
                f"Expected a uint8 BGR image, got dtype {image_bgr.dtype}"
            )
        if not 0 <= confidence <= 1 or not 0 <= iou_threshold <= 1:
            raise ValueError(
                "Expected confidence and IoU in [0, 1], got "
                f"{confidence=} and {iou_threshold=}"
            )

        network_input, transform = _letterbox(image_bgr, image_size, self.device)
        # Keep the released FP32 weights and NMS on their numeric path even if
        # the caller enabled global autocast for other models.
        with torch.autocast(self.device.type, enabled=False):
            raw_prediction = self._network(network_input)
            return _postprocess(raw_prediction, confidence, iou_threshold, transform)
