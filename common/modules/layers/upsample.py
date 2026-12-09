"""
Upsampling Module Collection
=============================

Recommended Configurations:
- Feature Pyramid Upsampling: PixelShuffleUpsample (efficient & high quality)
- Segmentation/Detection Heads: BilinearUpsample (simple & stable)
- Generative Tasks: DeconvUpsample (learnable & expressive)
"""

import sys
import warnings
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "BilinearUpsample",
    "PixelShuffleUpsample",
    "DeconvUpsample",
    "LightweightUpsample",
    "build_upsample",
]

# Scale factor validation thresholds
SCALE_FACTOR_RECOMMENDED_MAX = 8  # Optimal range: 1-8
SCALE_FACTOR_SAFE_MAX = 16  # Safe but with warning: 9-16
SCALE_FACTOR_ABSOLUTE_MAX = 32  # Absolute maximum: 17-32 (strong warning)


def _validate_scale_factor(scale_factor: int, module_name: str = "Upsample") -> None:
    """Validate scale factor bounds and warnings."""
    if scale_factor < 1:
        raise ValueError(
            f"{module_name}: scale_factor must be >= 1 for upsampling, "
            f"got {scale_factor}"
        )

    if scale_factor > SCALE_FACTOR_ABSOLUTE_MAX:
        raise ValueError(
            f"{module_name}: scale_factor={scale_factor} exceeds absolute maximum "
            f"({SCALE_FACTOR_ABSOLUTE_MAX}).\n"
            f"This would create extremely large parameter count and memory usage.\n"
            f"Recommendation: Use multiple upsampling stages instead.\n"
            f"Example: For 64× upsampling, use 4× → 4× → 4× instead of single 64× step."
        )

    if scale_factor > SCALE_FACTOR_SAFE_MAX:
        warnings.warn(
            f"{module_name}: scale_factor={scale_factor} is in extreme range "
            f"({SCALE_FACTOR_SAFE_MAX + 1}-{SCALE_FACTOR_ABSOLUTE_MAX}).\n"
            f"This may cause:\n"
            f"  - Very high memory consumption\n"
            f"  - Reduced numerical stability\n"
            f"  - Slow training/inference\n"
            f"Strong recommendation: Use multiple upsampling stages for better stability.",
            RuntimeWarning,
            stacklevel=3,
        )
    elif scale_factor > SCALE_FACTOR_RECOMMENDED_MAX:
        warnings.warn(
            f"{module_name}: scale_factor={scale_factor} exceeds recommended maximum "
            f"({SCALE_FACTOR_RECOMMENDED_MAX}).\n"
            f"Consider using multiple upsampling stages for better stability and performance.\n"
            f"Example: For {scale_factor}× upsampling, consider {scale_factor // 2}× → 2× stages.",
            UserWarning,
            stacklevel=3,
        )


def _build_normalization(
    norm_type: str | None, num_channels: int, norm_kwargs: dict | None = None
) -> nn.Module | None:
    """Build a normalization layer by name."""
    if norm_type is None:
        return None

    norm_kwargs = norm_kwargs or {}

    if norm_type == "BatchNorm":
        return nn.BatchNorm2d(num_channels, **norm_kwargs)

    if norm_type == "InstanceNorm":
        return nn.InstanceNorm2d(num_channels, **norm_kwargs)

    if norm_type == "GroupNorm":
        num_groups = norm_kwargs.get("num_groups")
        if num_groups is None:
            # Ensure num_groups divides num_channels evenly
            num_groups = max(1, min(32, num_channels // 8))
            while num_channels % num_groups != 0 and num_groups > 1:
                num_groups -= 1
        filtered_kwargs = {k: v for k, v in norm_kwargs.items() if k != "num_groups"}
        return nn.GroupNorm(
            num_groups=num_groups, num_channels=num_channels, **filtered_kwargs
        )

    raise ValueError(
        f"Unsupported norm type: {norm_type}. "
        f"Supported: ['BatchNorm', 'InstanceNorm', 'GroupNorm']"
    )


def _build_activation(
    activation_type: str | None, activation_kwargs: dict | None = None
) -> nn.Module | None:
    """Build an activation layer by name."""
    if activation_type is None:
        return None

    activation_kwargs = activation_kwargs or {}

    activation_registry = {
        "ReLU": nn.ReLU,
        "LeakyReLU": nn.LeakyReLU,
        "ELU": nn.ELU,
        "GELU": nn.GELU,
        "SiLU": nn.SiLU,
    }

    if activation_type not in activation_registry:
        raise ValueError(
            f"Unsupported activation type: {activation_type}. "
            f"Supported: {list(activation_registry.keys())}"
        )

    activation_class = activation_registry[activation_type]

    # Enable inplace operation for ReLU-based activations to save memory
    if activation_type in {"ReLU", "LeakyReLU"}:
        activation_kwargs.setdefault("inplace", True)

    return activation_class(**activation_kwargs)


def _make_conv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    dilation: int = 1,
    groups: int = 1,
    norm_type: str | None = "GroupNorm",
    norm_kwargs: dict | None = None,
    activation_type: str | None = "SiLU",
    activation_kwargs: dict | None = None,
    bias: bool | None = None,
) -> nn.Sequential:
    """Build a Conv-Norm-Activation block."""
    # Auto-determine bias: use bias only when no normalization is applied
    if bias is None:
        bias = norm_type is None

    # Ensure groups evenly divides both in_channels and out_channels
    if groups > 1:
        while (
            in_channels % groups != 0 or out_channels % groups != 0
        ) and groups > 1:
            groups -= 1
        groups = max(1, groups)

    layers: list[nn.Module] = [
        nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
    ]

    # Add normalization if specified
    norm_layer = _build_normalization(norm_type, out_channels, norm_kwargs)
    if norm_layer is not None:
        layers.append(norm_layer)

    # Add activation if specified
    activation_layer = _build_activation(activation_type, activation_kwargs)
    if activation_layer is not None:
        layers.append(activation_layer)

    return nn.Sequential(*layers)


def _icnr_init(
    weight_tensor: torch.Tensor,
    scale_factor: int = 2,
    initializer=nn.init.kaiming_normal_,
) -> torch.Tensor:
    """Apply ICNR-style init to PixelShuffle weights."""
    out_channels, in_channels, kernel_h, kernel_w = weight_tensor.shape
    sub_out_channels = out_channels // (scale_factor**2)

    # Initialize a sub-kernel
    sub_kernel = torch.zeros(
        sub_out_channels,
        in_channels,
        kernel_h,
        kernel_w,
        device=weight_tensor.device,
        dtype=weight_tensor.dtype,
    )
    initializer(sub_kernel)

    # Replicate sub-kernel to all sub-pixel positions
    full_kernel = sub_kernel.repeat_interleave(scale_factor**2, dim=0)
    weight_tensor.data.copy_(full_kernel)

    return weight_tensor


class BilinearUpsample(nn.Module):
    """Upsample features with bilinear interpolation and local refinement.

    Attributes
    ----------
    scale_factor : int
        Spatial upsampling ratio, shape=N/A, default=2
    mode : str
        Interpolation algorithm passed to ``torch.nn.functional.interpolate``, shape=N/A, default='bilinear'
    align_corners : bool or None
        Corner alignment flag for linear-family interpolation modes, shape=N/A, default=False
    refine : nn.Sequential
        Post-interpolation refinement block, shape=N/A
    use_residual : bool
        Residual toggle enabled when channel counts are equal, shape=N/A

    Examples
    --------
    >>> module = BilinearUpsample(in_channels=64, out_channels=64, scale_factor=2)
    >>> y = module(torch.randn(2, 64, 32, 32))
    >>> y.shape
    torch.Size([2, 64, 64, 64])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale_factor: int = 2,
        mode: str = "bilinear",
        align_corners: bool = False,
        norm_type: str | None = "GroupNorm",
        norm_kwargs: dict | None = None,
        activation_type: str | None = "SiLU",
        activation_kwargs: dict | None = None,
        **kwargs,
    ) -> None:
        """Initialize BilinearUpsample.

        Parameters
        ----------
        in_channels : int
            Input channel count. Must be positive.
        out_channels : int
            Output channel count. Must be positive.
        scale_factor : int, optional
            Spatial upsampling ratio. Must be >= 1. Default: 2.
        mode : str, optional
            Interpolation mode used by ``interpolate``. Default: 'bilinear'.
        align_corners : bool, optional
            Corner alignment flag for linear-family interpolation modes. Default: False.
        norm_type : str or None, optional
            Normalization type for the refine block. Default: 'GroupNorm'.
        norm_kwargs : dict or None, optional
            Extra normalization keyword arguments. Default: None.
        activation_type : str or None, optional
            Activation type for the refine block. Default: 'SiLU'.
        activation_kwargs : dict or None, optional
            Extra activation keyword arguments. Default: None.
        **kwargs : dict
            Additional arguments forwarded to the internal convolution block.

        Raises
        ------
        ValueError
            If ``in_channels`` or ``out_channels`` is not positive, or ``scale_factor`` is invalid.
        """
        super().__init__()

        # Boundary checks
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError(
                f"in_channels and out_channels must be positive, "
                f"got in_channels={in_channels}, out_channels={out_channels}"
            )

        # Validate scale_factor with stability warnings
        _validate_scale_factor(scale_factor, "BilinearUpsample")

        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = (
            align_corners if mode in {"bilinear", "bicubic"} else None
        )

        # Single refine conv to recover high-frequency details
        self.refine = _make_conv_block(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            norm_type=norm_type,
            norm_kwargs=norm_kwargs,
            activation_type=activation_type,
            activation_kwargs=activation_kwargs,
            **kwargs,
        )

        # Use residual only when channels match (avoid extra 1x1 projection overhead)
        self.use_residual = in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample an input feature map with bilinear interpolation.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map. Shape: (B, C_in, H, W).

        Returns
        -------
        torch.Tensor
            Refined upsampled feature map. Shape: (B, C_out, H*scale_factor, W*scale_factor).

        Raises
        ------
        None
            This method does not raise any exceptions directly.
        """
        # Perform interpolation
        if self.align_corners is not None:
            x_upsampled = F.interpolate(
                x,
                scale_factor=self.scale_factor,
                mode=self.mode,
                align_corners=self.align_corners,
            )  # (B, C_in, H, W) -> (B, C_in, H*s, W*s)
        else:
            x_upsampled = F.interpolate(
                x, scale_factor=self.scale_factor, mode=self.mode
            )  # (B, C_in, H, W) -> (B, C_in, H*s, W*s)

        # Refine with convolution
        output = self.refine(x_upsampled)

        # Add residual if channels match
        if self.use_residual:
            output = output + x_upsampled

        return output


class PixelShuffleUpsample(nn.Module):
    """Upsample features via sub-pixel rearrangement and refinement.

    Attributes
    ----------
    scale_factor : int
        Spatial upsampling ratio, shape=N/A, default=2
    pre_shuffle : nn.Conv2d
        Channel expansion projection before shuffling, shape=N/A
    pixel_shuffle : nn.PixelShuffle
        Sub-pixel rearrangement layer, shape=N/A
    refine : nn.Sequential
        Post-shuffle refinement block, shape=N/A

    Examples
    --------
    >>> module = PixelShuffleUpsample(in_channels=64, out_channels=32, scale_factor=2)
    >>> y = module(torch.randn(1, 64, 16, 16))
    >>> y.shape
    torch.Size([1, 32, 32, 32])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale_factor: int = 2,
        norm_type: str | None = "GroupNorm",
        norm_kwargs: dict | None = None,
        activation_type: str | None = "SiLU",
        activation_kwargs: dict | None = None,
        **kwargs,
    ) -> None:
        """Initialize PixelShuffleUpsample.

        Parameters
        ----------
        in_channels : int
            Input channel count. Must be positive.
        out_channels : int
            Output channel count. Must be positive.
        scale_factor : int, optional
            Spatial upsampling ratio. Must be >= 1. Default: 2.
        norm_type : str or None, optional
            Normalization type for the refine block. Default: 'GroupNorm'.
        norm_kwargs : dict or None, optional
            Extra normalization keyword arguments. Default: None.
        activation_type : str or None, optional
            Activation type for the refine block. Default: 'SiLU'.
        activation_kwargs : dict or None, optional
            Extra activation keyword arguments. Default: None.
        **kwargs : dict
            Additional arguments forwarded to the internal convolution block.

        Raises
        ------
        ValueError
            If ``in_channels`` or ``out_channels`` is not positive, or ``scale_factor`` is invalid.
        """
        super().__init__()

        # Boundary checks
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError(
                f"in_channels and out_channels must be positive, "
                f"got in_channels={in_channels}, out_channels={out_channels}"
            )

        # Validate scale_factor with stability warnings
        _validate_scale_factor(scale_factor, "PixelShuffleUpsample")

        self.scale_factor = scale_factor
        expand_channels = out_channels * (scale_factor**2)

        # 1x1 conv to expand channels, with ICNR initialization
        self.pre_shuffle = nn.Conv2d(
            in_channels=in_channels,
            out_channels=expand_channels,
            kernel_size=1,
            bias=False,
        )
        _icnr_init(self.pre_shuffle.weight, scale_factor)

        self.pixel_shuffle = nn.PixelShuffle(scale_factor)

        # Lightweight refine: 3x3 conv to recover details
        self.refine = _make_conv_block(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            norm_type=norm_type,
            norm_kwargs=norm_kwargs,
            activation_type=activation_type,
            activation_kwargs=activation_kwargs,
            **kwargs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample an input feature map with PixelShuffle.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map. Shape: (B, C_in, H, W).

        Returns
        -------
        torch.Tensor
            Refined upsampled feature map. Shape: (B, C_out, H*scale_factor, W*scale_factor).

        Raises
        ------
        None
            This method does not raise any exceptions directly.
        """
        # Expand channels and shuffle pixels
        x_upsampled = self.pixel_shuffle(
            self.pre_shuffle(x)
        )  # (B, C_in, H, W) -> (B, C_out, H*s, W*s)

        # Refine and add residual
        return self.refine(x_upsampled) + x_upsampled


class DeconvUpsample(nn.Module):
    """Upsample features with transposed convolution or resize-conv fallback.

    Attributes
    ----------
    scale_factor : int
        Spatial upsampling ratio, shape=N/A, default=2
    use_resize_conv : bool
        Fallback flag for resize-conv mode, shape=N/A, default=False
    deconv : nn.Module
        Upsampling core layer (``ConvTranspose2d`` or ``Conv2d``), shape=N/A
    refine : nn.Sequential
        Post-upsampling refinement block, shape=N/A
    use_residual : bool
        Residual toggle for output stabilization, shape=N/A, default=True

    Examples
    --------
    >>> module = DeconvUpsample(in_channels=32, out_channels=32, scale_factor=2)
    >>> y = module(torch.randn(1, 32, 24, 24))
    >>> y.shape
    torch.Size([1, 32, 48, 48])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale_factor: int = 2,
        use_resize_conv: bool = False,
        norm_type: str | None = "GroupNorm",
        norm_kwargs: dict | None = None,
        activation_type: str | None = "SiLU",
        activation_kwargs: dict | None = None,
        **kwargs,
    ) -> None:
        """Initialize DeconvUpsample.

        Parameters
        ----------
        in_channels : int
            Input channel count. Must be positive.
        out_channels : int
            Output channel count. Must be positive.
        scale_factor : int, optional
            Spatial upsampling ratio. Must be >= 1. Default: 2.
        use_resize_conv : bool, optional
            If True, use nearest-neighbor resize followed by 3x3 convolution. Default: False.
        norm_type : str or None, optional
            Normalization type for the refine block. Default: 'GroupNorm'.
        norm_kwargs : dict or None, optional
            Extra normalization keyword arguments. Default: None.
        activation_type : str or None, optional
            Activation type for the refine block. Default: 'SiLU'.
        activation_kwargs : dict or None, optional
            Extra activation keyword arguments. Default: None.
        **kwargs : dict
            Additional arguments forwarded to the internal convolution block.

        Raises
        ------
        ValueError
            If ``in_channels`` or ``out_channels`` is not positive, or ``scale_factor`` is invalid.
        """
        super().__init__()

        # Boundary checks
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError(
                f"in_channels and out_channels must be positive, "
                f"got in_channels={in_channels}, out_channels={out_channels}"
            )

        # Validate scale_factor with stability warnings
        _validate_scale_factor(scale_factor, "DeconvUpsample")

        self.scale_factor = scale_factor
        self.use_resize_conv = use_resize_conv

        if not use_resize_conv:
            # Anti-checkerboard design: kernel = 2 * scale, padding = scale // 2
            # This ensures each output pixel is covered uniformly by the kernel
            kernel_size = 2 * scale_factor
            padding = scale_factor // 2

            self.deconv = nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=scale_factor,
                padding=padding,
                bias=False,
            )
            # Initialize with bilinear interpolation kernel
            self._init_bilinear_kernel(self.deconv.weight, scale_factor)
        else:
            # Resize-Conv mode: nearest interpolation first, then 3x3 conv
            self.deconv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            )

        # Lightweight refine
        self.refine = _make_conv_block(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            norm_type=norm_type,
            norm_kwargs=norm_kwargs,
            activation_type=activation_type,
            activation_kwargs=activation_kwargs,
            **kwargs,
        )

        self.use_residual = True

    @staticmethod
    def _init_bilinear_kernel(weight: torch.Tensor, scale_factor: int) -> None:
        """Fill deconv weights with a bilinear kernel."""
        out_channels, in_channels, kernel_h, kernel_w = weight.shape
        factor = (kernel_h + 1) // 2
        center = factor - 0.5 if kernel_h % 2 == 0 else factor - 1

        # Create bilinear kernel
        bilinear_kernel = torch.zeros(kernel_h, kernel_w)
        for i in range(kernel_h):
            for j in range(kernel_w):
                bilinear_kernel[i, j] = (1 - abs(i - center) / factor) * (
                    1 - abs(j - center) / factor
                )

        # Apply to all channel pairs
        with torch.no_grad():
            for i in range(out_channels):
                for j in range(in_channels):
                    weight[i, j] = bilinear_kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample an input feature map with deconvolution.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map. Shape: (B, C_in, H, W).

        Returns
        -------
        torch.Tensor
            Refined upsampled feature map. Shape: (B, C_out, H*scale_factor, W*scale_factor).

        Raises
        ------
        None
            This method does not raise any exceptions directly.
        """
        # Apply upsampling
        if self.use_resize_conv:
            x_upsampled = F.interpolate(
                x, scale_factor=self.scale_factor, mode="nearest"
            )  # (B, C_in, H, W) -> (B, C_in, H*s, W*s)
            x_upsampled = self.deconv(x_upsampled)
        else:
            x_upsampled = self.deconv(x)  # (B, C_in, H, W) -> (B, C_out, H*s, W*s)

        # Refine and add residual
        output = self.refine(x_upsampled)
        if self.use_residual:
            output = output + x_upsampled

        return output


class LightweightUpsample(nn.Module):
    """Upsample features with interpolation and optional 1x1 projection.

    Attributes
    ----------
    scale_factor : int
        Spatial upsampling ratio, shape=N/A, default=2
    mode : str
        Interpolation algorithm passed to ``interpolate``, shape=N/A, default='nearest'
    channel_proj : nn.Module
        Channel projection layer (``Conv2d`` or ``Identity``), shape=N/A

    Examples
    --------
    >>> module = LightweightUpsample(in_channels=32, out_channels=16, scale_factor=2)
    >>> y = module(torch.randn(4, 32, 20, 20))
    >>> y.shape
    torch.Size([4, 16, 40, 40])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale_factor: int = 2,
        mode: str = "nearest",
        **kwargs,
    ) -> None:
        """Initialize LightweightUpsample.

        Parameters
        ----------
        in_channels : int
            Input channel count. Must be positive.
        out_channels : int
            Output channel count. Must be positive.
        scale_factor : int, optional
            Spatial upsampling ratio. Must be >= 1. Default: 2.
        mode : str, optional
            Interpolation mode used by ``interpolate``. Default: 'nearest'.
        **kwargs : dict
            Reserved keyword arguments for API compatibility.

        Raises
        ------
        ValueError
            If ``in_channels`` or ``out_channels`` is not positive, or ``scale_factor`` is invalid.
        """
        super().__init__()

        # Boundary checks
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError(
                f"in_channels and out_channels must be positive, "
                f"got in_channels={in_channels}, out_channels={out_channels}"
            )

        # Validate scale_factor (LightweightUpsample is most tolerant to large scales)
        _validate_scale_factor(scale_factor, "LightweightUpsample")

        self.scale_factor = scale_factor
        self.mode = mode

        # Only use projection when channel count changes
        if in_channels != out_channels:
            self.channel_proj = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                bias=False,
            )
        else:
            self.channel_proj = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample an input feature map with lightweight operators.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map. Shape: (B, C_in, H, W).

        Returns
        -------
        torch.Tensor
            Upsampled output feature map. Shape: (B, C_out, H*scale_factor, W*scale_factor).

        Raises
        ------
        None
            This method does not raise any exceptions directly.
        """
        # Upsample spatially
        x_upsampled = F.interpolate(
            x, scale_factor=self.scale_factor, mode=self.mode
        )  # (B, C_in, H, W) -> (B, C_in, H*s, W*s)

        # Adjust channels
        return self.channel_proj(x_upsampled)


# =============================================================================
# Factory Function
# =============================================================================

UpsampleType = Literal["bilinear", "pixelshuffle", "deconv", "lightweight"]


def build_upsample(
    upsample_type: UpsampleType,
    in_channels: int,
    out_channels: int,
    scale_factor: int = 2,
    **kwargs,
) -> nn.Module:
    """Build an upsampling module from a unified type registry.

    Parameters
    ----------
    upsample_type : UpsampleType
        Upsampling strategy name.
    in_channels : int
        Input channel count passed to the selected module.
    out_channels : int
        Output channel count passed to the selected module.
    scale_factor : int, optional
        Spatial upsampling ratio passed to the selected module. Default: 2.
    **kwargs : dict
        Additional keyword arguments forwarded to the selected module constructor.

    Returns
    -------
    nn.Module
        Instantiated upsampling module.

    Raises
    ------
    ValueError
        If ``upsample_type`` is not one of the supported registry keys.
    """
    upsample_registry = {
        "bilinear": BilinearUpsample,
        "pixelshuffle": PixelShuffleUpsample,
        "deconv": DeconvUpsample,
        "lightweight": LightweightUpsample,
    }

    if upsample_type not in upsample_registry:
        raise ValueError(
            f"Unknown upsample type: '{upsample_type}'. "
            f"Supported types: {list(upsample_registry.keys())}"
        )

    upsample_class = upsample_registry[upsample_type]
    return upsample_class(in_channels, out_channels, scale_factor, **kwargs)


if __name__ == "__main__":
    # Simple test cases
    x = torch.randn(1, 64, 32, 32)

    upsample_types: list[UpsampleType] = [
        "bilinear",
        "pixelshuffle",
        "deconv",
        "lightweight",
    ]

    print("Testing Upsampling Modules:")
    print("-" * 50)
    for upsample_type in upsample_types:
        upsample = build_upsample(upsample_type, 64, 32, scale_factor=2, groups=8)
        num_params = sum(p.numel() for p in upsample.parameters() if p.requires_grad)
        print(f"{upsample_type} number of parameters: {num_params}")
        y = upsample(x)
        print(f"{upsample_type} output shape: {y.shape}")
        print("-" * 50)
