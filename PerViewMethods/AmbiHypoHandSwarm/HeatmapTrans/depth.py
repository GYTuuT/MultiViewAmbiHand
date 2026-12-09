"""Regress one root depth coefficient and recover metric depth from crop intrinsics."""

from typing import cast

import torch
from torch import Tensor, nn

from common.modules import CrossRoPEAttentionBlock

from ..feature_extractor import ImageFeatures

# Hand-camera distances outside this range are not meaningful for these
# datasets and restoring an unbounded log coefficient would overflow.
MIN_HAND_DEPTH_M = 0.01
MAX_HAND_DEPTH_M = 20.0


class DepthQueryDecoder(nn.Module):
    """Aggregate the selected patch levels into one context for root depth.

    The same query reads each level from deepest to shallowest, with a
    separate token projection and set of attention blocks per level.

    Parameters
    ----------
    image_dim : int
        Input patch token width.
    width : int
        Depth query and projected patch token width.
    levels : int
        Number of selected backbone levels.
    layers_per_level : int
        Number of cross-attention blocks at each level.
    heads : int
        Number of attention heads per block.
    ffn_expansion : int
        Ratio of the FFN hidden width to the depth query width.
    """

    def __init__(
        self,
        image_dim: int,
        width: int,
        levels: int,
        layers_per_level: int,
        heads: int,
        ffn_expansion: int,
    ):
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, 1, width))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.projections = nn.ModuleList(
            nn.Linear(image_dim, width) for _ in range(levels)
        )
        self.blocks = nn.ModuleList(
            nn.ModuleList(
                CrossRoPEAttentionBlock(
                    width,
                    num_heads=heads,
                    drop_rate=0.0,
                    hidden_expansion=ffn_expansion,
                )
                for _ in range(layers_per_level)
            )
            for _ in range(levels)
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, features: ImageFeatures) -> Tensor:
        """Pool selected patch levels into one depth context of shape (B, Dz).

        The single depth query first reads the deepest visual features, then
        incorporates shallower features. For RoPE the query occupies a 1x1
        grid, while the keys retain the backbone patch grid.
        """
        depth_query = self.query.expand(features.tokens[-1].shape[0], -1, -1)
        for patch_tokens, projection, level_blocks in zip(
            reversed(features.tokens), self.projections, self.blocks, strict=True
        ):
            projected_patch_tokens = projection(patch_tokens)
            for block in cast(nn.ModuleList, level_blocks):
                depth_query = block(
                    depth_query,
                    projected_patch_tokens,
                    query_hw=(1, 1),
                    key_value_hw=features.grid,
                )
        return self.norm(depth_query[:, 0])


class DepthCoeffHead(nn.Sequential):
    """Read a dimensionless log-depth coefficient (B, 1) from (B, Dz) context."""

    def __init__(self, width: int, hidden_dim: int):
        super().__init__(
            nn.LayerNorm(width),
            nn.Linear(width, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )


def focal_lengths_px(proj_K: Tensor) -> Tensor:
    """Read (fx, fy) in px as (B, 2) from the crop intrinsics (B, 3, 3)."""
    return proj_K.diagonal(dim1=-2, dim2=-1)[:, :2]


def coefficient_to_depth(
    coeff: Tensor,
    focal_px: Tensor,
    image_size: tuple[int, int],
    reference_area_m2: float,
    log_scale: float,
) -> Tensor:
    """Convert a dimensionless coefficient (B, 1) to FP32 depth in metres.

    The reference depth is sqrt(fx * fy * area) divided by the longer crop
    side. Focal lengths (B, 2) and crop size (H, W) are in px, and area is
    in square metres. The coefficient encodes log_scale times the natural
    logarithm of depth divided by reference depth.
    """
    depth_m = (
        _reference_depth(focal_px, image_size, reference_area_m2)
        * (coeff.float() / log_scale).exp()
    )
    return depth_m.clamp(min=MIN_HAND_DEPTH_M, max=MAX_HAND_DEPTH_M)


def depth_to_coefficient(
    depth_m: Tensor,
    focal_px: Tensor,
    image_size: tuple[int, int],
    reference_area_m2: float,
    log_scale: float,
) -> Tensor:
    """Encode metric root depths (B, 1) as FP32 coefficients.

    Focal lengths (B, 2) in px and crop height/width match the inference
    reference depth. Depths are clamped to the same physical range used by
    ``coefficient_to_depth``. The dimensionless result has shape (B, 1).
    """
    reference_depth_m = _reference_depth(focal_px, image_size, reference_area_m2)
    bounded_depth_m = depth_m.float().clamp(
        min=MIN_HAND_DEPTH_M, max=MAX_HAND_DEPTH_M
    )
    return log_scale * (bounded_depth_m / reference_depth_m).log()


def _reference_depth(
    focal_px: Tensor, image_size: tuple[int, int], reference_area_m2: float
) -> Tensor:
    return (
        focal_px.float().prod(-1, keepdim=True) * reference_area_m2
    ).sqrt() / max(image_size)
