"""Fixed YOLOv8m-Pose inference graph for the WiLoR detector.

Module and attribute names follow the released checkpoint's ``state_dict``
keys (``model.<layer>.<attribute>...``), so renaming ``conv``, ``bn``,
``cv1``-``cv4``, ``m``, ``dfl``, or reordering ``self.model`` requires a key
mapping. Class names and helper functions are not part of the checkpoint
layout and use local terminology.
"""

from typing import cast

import torch
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval

__all__ = [
    "KEYPOINT_COUNT",
    "MAX_LEVEL_STRIDE",
    "NUM_CLASSES",
    "WiLoRDetectionNetwork",
]

KEYPOINT_COUNT = 21
NUM_CLASSES = 2
_DFL_BINS = 16
_POSE_CHANNELS = KEYPOINT_COUNT * 3
# One entry per FPN level, ordered by increasing stride.
_LEVEL_STRIDES = (8, 16, 32)
_LEVEL_INPUT_CHANNELS = (192, 384, 576)
MAX_LEVEL_STRIDE = _LEVEL_STRIDES[-1]
# Layer indices consumed by the pose head (P3, P4, P5).
_HEAD_FEATURE_LAYERS = (15, 18, 21)
# Concat layer index -> earlier layer output concatenated to the current branch.
_CONCAT_SKIP_SOURCES = {11: 6, 14: 4, 17: 12, 20: 9}


class _ConvBNSiLU(nn.Module):
    """Convolution, BatchNorm, and SiLU used throughout the YOLO graph."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel: int, stride: int = 1
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel,
            stride,
            padding=kernel // 2,
            bias=False,
        )
        self.bn: nn.Module = nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.03)
        self.act = nn.SiLU(inplace=True)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(feature)))

    def fuse(self) -> None:
        """Fold the BatchNorm statistics into the convolution for inference."""
        self.conv = fuse_conv_bn_eval(self.conv, cast(nn.BatchNorm2d, self.bn))
        self.bn = nn.Identity()


class _Bottleneck(nn.Module):
    """Two 3x3 convolutions with an optional residual add."""

    def __init__(self, channels: int, residual: bool):
        super().__init__()
        self.cv1 = _ConvBNSiLU(channels, channels, 3)
        self.cv2 = _ConvBNSiLU(channels, channels, 3)
        self.residual = residual

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        output = self.cv2(self.cv1(feature))
        return feature + output if self.residual else output


class _C2fBlock(nn.Module):
    """CSP block: split ``cv1`` output, run bottlenecks, concat all branches.

    The attribute names ``cv1``, ``cv2``, and ``m`` are checkpoint keys.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        repeats: int,
        residual: bool = False,
    ):
        super().__init__()
        hidden_channels = out_channels // 2
        self.cv1 = _ConvBNSiLU(in_channels, 2 * hidden_channels, 1)
        self.cv2 = _ConvBNSiLU((2 + repeats) * hidden_channels, out_channels, 1)
        self.m = nn.ModuleList(
            _Bottleneck(hidden_channels, residual) for _ in range(repeats)
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        branch_outputs = list(self.cv1(feature).chunk(2, dim=1))
        for block in self.m:
            branch_outputs.append(block(branch_outputs[-1]))
        return self.cv2(torch.cat(branch_outputs, dim=1))


class _SpatialPyramidPooling(nn.Module):
    """SPPF: three serial 5x5 max-pools over half the channels, then concat."""

    def __init__(self, channels: int):
        super().__init__()
        self.cv1 = _ConvBNSiLU(channels, channels // 2, 1)
        self.cv2 = _ConvBNSiLU(2 * channels, channels, 1)
        self.pool = nn.MaxPool2d(5, stride=1, padding=2)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        reduced = self.cv1(feature)
        pooled_once = self.pool(reduced)
        pooled_twice = self.pool(pooled_once)
        pooled_thrice = self.pool(pooled_twice)
        return self.cv2(
            torch.cat((reduced, pooled_once, pooled_twice, pooled_thrice), dim=1)
        )


class _ConcatSkip(nn.Module):
    """Concatenate the current feature with a skip connection."""

    def forward(self, feature: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return torch.cat((feature, skip), dim=1)


class _DistanceExpectation(nn.Module):
    """DFL: reduce 16 distance-bin logits to one expected distance per edge.

    Input ``(B, 4 * 16, A)`` logits; output ``(B, 4, A)`` distances in level
    pixels. The convolution weights hold the bin coordinates and are loaded
    from the checkpoint.
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(_DFL_BINS, 1, 1, bias=False)

    def forward(self, distance_logits: torch.Tensor) -> torch.Tensor:
        batch_size, _, num_anchors = distance_logits.shape
        bin_logits = distance_logits.reshape(batch_size, 4, _DFL_BINS, num_anchors)
        bin_probabilities = bin_logits.transpose(1, 2).softmax(dim=1)
        return self.conv(bin_probabilities).squeeze(1)


def _make_level_branches(
    hidden_channels: int, output_channels: int
) -> nn.ModuleList:
    """Create one prediction branch per FPN level."""
    return nn.ModuleList(
        nn.Sequential(
            _ConvBNSiLU(in_channels, hidden_channels, 3),
            _ConvBNSiLU(hidden_channels, hidden_channels, 3),
            nn.Conv2d(hidden_channels, output_channels, 1),
        )
        for in_channels in _LEVEL_INPUT_CHANNELS
    )


def _concat_level_predictions(
    branches: nn.ModuleList, features: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """Run each level branch and concatenate their flattened anchor outputs."""
    return torch.cat(
        [
            branch(feature).flatten(2)
            for branch, feature in zip(branches, features, strict=True)
        ],
        dim=-1,
    )


def _level_grid_centers(
    features: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return grid-cell centers and strides for every anchor of every level.

    The pose head is anchor-free, so ``centers`` holds cell centers in level
    pixels as ``(2, A)`` in ``(x, y)`` order and ``strides`` maps each anchor
    to network pixels as ``(A,)``.
    """
    centers = []
    strides = []
    for feature, stride in zip(features, _LEVEL_STRIDES, strict=True):
        height, width = feature.shape[-2:]
        row_positions = torch.arange(
            height, dtype=feature.dtype, device=feature.device
        )
        col_positions = torch.arange(
            width, dtype=feature.dtype, device=feature.device
        )
        grid_y, grid_x = torch.meshgrid(
            row_positions + 0.5, col_positions + 0.5, indexing="ij"
        )
        centers.append(torch.stack((grid_x.flatten(), grid_y.flatten())))
        strides.append(feature.new_full((height * width,), stride))
    return torch.cat(centers, dim=1), torch.cat(strides)


class _PoseHead(nn.Module):
    """Decode boxes, left/right scores, and keypoints from three FPN levels.

    Inputs are the stride-8/16/32 feature maps. The output is ``(B, 69, A)``
    with 4 box values (center x, center y, width, height), ``NUM_CLASSES``
    class scores, and 21 keypoints as interleaved ``(x, y, score)`` triples.
    All coordinates are network pixels inside the letterboxed frame.
    """

    def __init__(self):
        super().__init__()
        # Hidden widths are fixed by the released checkpoint.
        self.cv2 = _make_level_branches(64, 4 * _DFL_BINS)
        self.cv3 = _make_level_branches(192, NUM_CLASSES)
        self.cv4 = _make_level_branches(63, _POSE_CHANNELS)
        self.dfl = _DistanceExpectation()

    def forward(self, features: tuple[torch.Tensor, ...]) -> torch.Tensor:
        grid_center_xy, level_strides = _level_grid_centers(features)

        box_distance_logits = _concat_level_predictions(self.cv2, features)
        top_left_dist_xy, bottom_right_dist_xy = self.dfl(box_distance_logits).chunk(
            2, dim=1
        )
        # DFL distances are in level pixels; multiplying by the stride maps the
        # box back to network pixels.
        box_top_left_xy = grid_center_xy - top_left_dist_xy
        box_bottom_right_xy = grid_center_xy + bottom_right_dist_xy
        box_center_xy = (box_top_left_xy + box_bottom_right_xy) * 0.5
        box_size_wh = box_bottom_right_xy - box_top_left_xy
        boxes_network_xywh = (
            torch.cat((box_center_xy, box_size_wh), dim=1) * level_strides
        )

        class_scores = _concat_level_predictions(self.cv3, features).sigmoid()
        keypoint_logits = _concat_level_predictions(self.cv4, features).unflatten(
            1, (KEYPOINT_COUNT, 3)
        )
        # Keypoint offsets are relative to the cell's top-left corner;
        # ``grid_center_xy - 0.5`` converts the +0.5 cell center to that corner.
        keypoint_xy_network = (
            keypoint_logits[:, :, :2] * 2 + (grid_center_xy - 0.5)
        ) * level_strides
        keypoint_scores = keypoint_logits[:, :, 2:].sigmoid()
        keypoint_values = torch.cat(
            (keypoint_xy_network, keypoint_scores), dim=2
        ).flatten(1, 2)
        return torch.cat((boxes_network_xywh, class_scores, keypoint_values), dim=1)


class WiLoRDetectionNetwork(nn.Module):
    """Full WiLoR detector graph with the released checkpoint's layer order.

    ``self.model`` holds layers ``0`` through ``22`` because the checkpoint
    keys are ``model.<index>...``. Layers 0-8 form the backbone, 9-21 the
    neck, and 22 the pose head.
    """

    def __init__(self):
        super().__init__()
        self.model = nn.ModuleList(
            [
                _ConvBNSiLU(3, 48, 3, 2),  # 0
                _ConvBNSiLU(48, 96, 3, 2),  # 1
                _C2fBlock(96, 96, 2, residual=True),  # 2
                _ConvBNSiLU(96, 192, 3, 2),  # 3
                _C2fBlock(192, 192, 4, residual=True),  # 4 -> skip for 14
                _ConvBNSiLU(192, 384, 3, 2),  # 5
                _C2fBlock(384, 384, 4, residual=True),  # 6 -> skip for 11
                _ConvBNSiLU(384, 576, 3, 2),  # 7
                _C2fBlock(576, 576, 2, residual=True),  # 8
                _SpatialPyramidPooling(576),  # 9 -> skip for 20
                nn.Upsample(scale_factor=2, mode="nearest"),  # 10
                _ConcatSkip(),  # 11 <- 6
                _C2fBlock(960, 384, 2),  # 12 -> skip for 17
                nn.Upsample(scale_factor=2, mode="nearest"),  # 13
                _ConcatSkip(),  # 14 <- 4
                _C2fBlock(576, 192, 2),  # 15 -> head P3
                _ConvBNSiLU(192, 192, 3, 2),  # 16
                _ConcatSkip(),  # 17 <- 12
                _C2fBlock(576, 384, 2),  # 18 -> head P4
                _ConvBNSiLU(384, 384, 3, 2),  # 19
                _ConcatSkip(),  # 20 <- 9
                _C2fBlock(960, 576, 2),  # 21 -> head P5
                _PoseHead(),  # 22
            ]
        )

    def fuse(self) -> None:
        """Fold every BatchNorm into its convolution before inference."""
        for layer in self.modules():
            if isinstance(layer, _ConvBNSiLU):
                layer.fuse()

    def forward(self, image_rgb: torch.Tensor) -> torch.Tensor:
        """Return ``(B, 69, A)`` predictions with coordinates in network pixels."""
        layer_outputs: list[torch.Tensor] = []
        current = image_rgb
        for layer_index in range(len(self.model) - 1):
            layer = self.model[layer_index]
            skip_source = _CONCAT_SKIP_SOURCES.get(layer_index)
            if skip_source is None:
                current = layer(current)
            else:
                current = layer(current, layer_outputs[skip_source])
            layer_outputs.append(current)
        head = self.model[-1]
        return head(tuple(layer_outputs[index] for index in _HEAD_FEATURE_LAYERS))
