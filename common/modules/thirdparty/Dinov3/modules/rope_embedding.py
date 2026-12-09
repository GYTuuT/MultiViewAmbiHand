"""
RoPE (Rotary Position Embedding) Position Encoding Module.

This module implements axial RoPE position encoding without coordinate mixing and without learnable weights.
Supports two parametrization methods: using `rope_base` or using `min_period` and `max_period`.
"""

import math
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn


class RopePositionEmbedding(nn.Module):
    """
    RoPE Position Encoding Module.

    Implements Rotary Position Embedding (RoPE), encoding position information through rotation matrices.
    Supports data augmentation during training (coordinate shifting, jittering, rescaling) to improve model generalization.

    Args:
        embed_dim: Embedding dimension, must be a multiple of 4 * num_heads
        num_heads: Number of attention heads
        rope_base: Base period parameter for RoPE. If provided, uses base parametrization to compute periods.
                   Mutually exclusive with min_period/max_period, default value is 100.0
        min_period: Minimum period value. When used with max_period, periods will be linearly distributed
                    in the range [min_period, max_period]
        max_period: Maximum period value. When used with min_period, periods will be linearly distributed
                    in the range [min_period, max_period]
        coord_normalization: Coordinate normalization method.
                            - "min": Normalize using the minimum of H and W
                            - "max": Normalize using the maximum of H and W
                            - "separate": Normalize H and W separately (default)
        shift_range: Range for coordinate shifting during training. Uniformly samples shift amount
                     in the range [-shift_range, shift_range]
        jitter_range: Range for coordinate jittering during training. Log-uniformly samples scaling factor
                      in the range [1/jitter_range, jitter_range]
        rescale_range: Range for coordinate rescaling during training. Log-uniformly samples scaling factor
                       in the range [1/rescale_range, rescale_range]
        dtype: Data type of tensors, if None uses default type
        device: Device of tensors, if None uses default device
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int,
        rope_base: float | None = 100.0,
        min_period: float | None = None,
        max_period: float | None = None,
        coord_normalization: Literal["min", "max", "separate"] = "separate",
        shift_range: float | None = None,
        jitter_range: float | None = None,
        rescale_range: float | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ):
        super().__init__()

        # Validate that embed_dim must be a multiple of 4 * num_heads
        assert embed_dim % (4 * num_heads) == 0, (
            f"embed_dim ({embed_dim}) must be divisible by 4 * num_heads ({4 * num_heads})"
        )

        # Validate parametrization: rope_base and (min_period, max_period) must be mutually exclusive
        has_periods = min_period is not None and max_period is not None
        if (rope_base is None and not has_periods) or (
            rope_base is not None and has_periods
        ):
            raise ValueError(
                "Either `rope_base` or (`min_period` + `max_period`) must be provided, but not both."
            )

        # Calculate dimension per attention head
        dim_per_head = embed_dim // num_heads

        # Save configuration parameters
        self.rope_base = rope_base
        self.min_period = min_period
        self.max_period = max_period
        self.dim_per_head = dim_per_head
        self.coord_normalization = coord_normalization
        self.shift_range = shift_range
        self.jitter_range = jitter_range
        self.rescale_range = rescale_range

        # Save dtype (cannot rely on self.periods.dtype since periods may be uninitialized)
        # persistent=True is needed for correct initialization when doing teacher.load_state_dict(student.state_dict())
        self.dtype = dtype
        self.register_buffer(
            "periods",
            torch.empty(dim_per_head // 4, device=device, dtype=dtype),
            persistent=True,
        )
        self.periods: Tensor

        # Initialize period parameters
        self._init_weights()

    def forward(self, *, H: int, W: int) -> tuple[Tensor, Tensor]:
        """
        Forward pass, generates sin and cos values for RoPE position encoding.

        Args:
            H: Height of the feature map
            W: Width of the feature map

        Returns:
            tuple[Tensor, Tensor]: Returns (sin, cos) two tensors, both with shape [H*W, embed_dim]
        """
        tensor_kwargs = {"device": self.periods.device, "dtype": self.dtype}

        # ========== Step 1: Prepare normalized coordinates (range [-1, +1]) ==========
        if self.coord_normalization == "max":
            # Normalize using the maximum of H and W
            max_hw = max(H, W)
            coords_h = torch.arange(0.5, H, **tensor_kwargs) / max_hw  # [H]
            coords_w = torch.arange(0.5, W, **tensor_kwargs) / max_hw  # [W]
        elif self.coord_normalization == "min":
            # Normalize using the minimum of H and W
            min_hw = min(H, W)
            coords_h = torch.arange(0.5, H, **tensor_kwargs) / min_hw  # [H]
            coords_w = torch.arange(0.5, W, **tensor_kwargs) / min_hw  # [W]
        elif self.coord_normalization == "separate":
            # Normalize H and W separately
            coords_h = torch.arange(0.5, H, **tensor_kwargs) / H  # [H]
            coords_w = torch.arange(0.5, W, **tensor_kwargs) / W  # [W]
        else:
            raise ValueError(
                f"Unknown coord_normalization: {self.coord_normalization}"
            )

        # Generate grid coordinates and flatten
        coords = torch.stack(
            torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1
        )  # [H, W, 2]
        coords = coords.flatten(0, 1)  # [H*W, 2]
        # Transform coordinate range from [0, 1] to [-1, +1]
        coords = 2.0 * coords - 1.0  # [H*W, 2]

        # ========== Step 2: Data augmentation during training (only applied in training mode) ==========
        # Coordinate shifting: uniformly sample shift amount in range [-shift_range, shift_range]
        if self.training and self.shift_range is not None:
            shift_hw = torch.empty(2, **tensor_kwargs).uniform_(
                -self.shift_range, self.shift_range
            )
            coords = coords + shift_hw[None, :]  # [H*W, 2]

        # Coordinate jittering: log-uniformly sample scaling factor in range [1/jitter_range, jitter_range]
        if self.training and self.jitter_range is not None:
            jitter_max = np.log(self.jitter_range)
            jitter_min = -jitter_max
            jitter_hw = (
                torch.empty(2, **tensor_kwargs)
                .uniform_(jitter_min, jitter_max)
                .exp()
            )
            coords = coords * jitter_hw[None, :]  # [H*W, 2]

        # Coordinate rescaling: log-uniformly sample scaling factor in range [1/rescale_range, rescale_range]
        if self.training and self.rescale_range is not None:
            rescale_max = np.log(self.rescale_range)
            rescale_min = -rescale_max
            rescale_hw = (
                torch.empty(1, **tensor_kwargs)
                .uniform_(rescale_min, rescale_max)
                .exp()
            )
            coords = coords * rescale_hw  # [H*W, 2]

        # ========== Step 3: Compute rotation angles and sin/cos values ==========
        # Compute angles: angles[i, j, k] = 2π * coords[i, j] / periods[k]
        # periods is a registered buffer (Tensor type)
        periods_tensor: Tensor = self.periods  # type: ignore[assignment]
        periods_expanded = periods_tensor[None, None, :]  # [1, 1, D//4]
        angles = (
            2 * math.pi * coords[:, :, None] / periods_expanded
        )  # [H*W, 2, D//4]
        angles = angles.flatten(1, 2)  # [H*W, D//2]
        # Tile angles twice to match full embedding dimension
        angles = angles.tile(2)  # [H*W, D]
        # Compute sin and cos values
        cos = torch.cos(angles)  # [H*W, D]
        sin = torch.sin(angles)  # [H*W, D]

        return (sin, cos)

    def _init_weights(self) -> None:
        """
        Initialize period parameters.

        Computes period values for each frequency component based on the configured
        rope_base or (min_period, max_period).
        """
        device: torch.device = self.periods.device

        if self.rope_base is not None:
            # Use rope_base parametrization: periods[k] = rope_base^(2k / (D//2))
            # Periods will exponentially grow from rope_base^0 = 1 to rope_base^2
            num_freqs = self.dim_per_head // 4
            indices = torch.arange(num_freqs, device=device, dtype=self.dtype)  # type: ignore[arg-type]
            exponents = 2 * indices / (self.dim_per_head // 2)  # [D//4]
            periods = self.rope_base**exponents  # [D//4]
        else:
            # Use min_period and max_period parametrization
            # min_period and max_period are guaranteed to be not None by initialization check
            assert self.min_period is not None and self.max_period is not None
            # Compute base ratio
            base_ratio = self.max_period / self.min_period
            # Generate linearly distributed exponents in range [0, 1]
            num_freqs = self.dim_per_head // 4
            exponents = torch.linspace(
                0.0, 1.0, num_freqs, device=device, dtype=self.dtype
            )  # type: ignore[arg-type]  # [D//4]
            # Compute periods: linearly grow from min_period to max_period
            periods = (
                base_ratio**exponents
            )  # [D//4], range [1, max_period/min_period]
            periods = (
                periods / base_ratio
            )  # [D//4], range [min_period/max_period, 1]
            periods = (
                periods * self.max_period
            )  # [D//4], range [min_period, max_period]

        # Assign computed period values to buffer
        self.periods.data = periods
