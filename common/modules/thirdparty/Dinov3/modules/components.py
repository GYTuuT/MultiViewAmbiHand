"""
Vision Transformer Components Module.

This module provides essential components for building Vision Transformer models,
including MLP layers, SwiGLU feed-forward networks, patch embedding, normalization,
and layer scaling modules.
"""

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ============================================================================
# Feed-Forward Networks
# ============================================================================


class Mlp(nn.Module):
    """
    Multi-Layer Perceptron (MLP) Module.

    A standard two-layer MLP with activation function and dropout layers.
    Commonly used as the feed-forward network in Transformer blocks.

    Args:
        in_features: Number of input features
        hidden_features: Number of hidden features. If None, defaults to in_features
        out_features: Number of output features. If None, defaults to in_features
        act_layer: Activation layer constructor, default is GELU
        drop: Dropout probability, default is 0.0
        bias: Whether to use bias in linear layers, default is True
        device: Device to place the module on, if None uses default device
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias, device=device)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias, device=device)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through the MLP.

        Args:
            x: Input tensor with shape [B, N, in_features]

        Returns:
            Output tensor with shape [B, N, out_features]
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class SwiGLUFFN(nn.Module):
    """
    SwiGLU Feed-Forward Network Module.

    Implements the SwiGLU (Swish-Gated Linear Unit) activation function in a
    feed-forward network. The hidden dimension is set to 2/3 of the specified
    hidden_features and aligned to a multiple of align_to for efficient computation.

    Args:
        in_features: Number of input features
        hidden_features: Number of hidden features. If None, defaults to in_features.
                         The actual hidden dimension will be (2/3 * hidden_features)
                         aligned to align_to
        out_features: Number of output features. If None, defaults to in_features
        act_layer: Activation layer constructor (unused, kept for API compatibility)
        drop: Dropout probability (unused, kept for API compatibility)
        bias: Whether to use bias in linear layers, default is True
        align_to: Alignment value for hidden dimension, default is 8
        device: Device to place the module on, if None uses default device
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: Callable[..., nn.Module] | None = None,
        drop: float = 0.0,
        bias: bool = True,
        align_to: int = 8,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        # SwiGLU uses 2/3 of the hidden dimension
        hidden_dim_2_3 = int(hidden_features * 2 / 3)
        # Align to multiple of align_to for efficient computation
        swiglu_hidden_features = hidden_dim_2_3 + (-hidden_dim_2_3 % align_to)
        self.w1 = nn.Linear(
            in_features, swiglu_hidden_features, bias=bias, device=device
        )
        self.w2 = nn.Linear(
            in_features, swiglu_hidden_features, bias=bias, device=device
        )
        self.w3 = nn.Linear(
            swiglu_hidden_features, out_features, bias=bias, device=device
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through the SwiGLU feed-forward network.

        Args:
            x: Input tensor with shape [B, N, in_features]

        Returns:
            Output tensor with shape [B, N, out_features]
        """
        x1 = self.w1(x)
        x2 = self.w2(x)
        hidden = F.silu(x1) * x2
        return self.w3(hidden)


# ============================================================================
# Patch Embedding
# ============================================================================


def _make_2tuple(x: int | tuple[int, int]) -> tuple[int, int]:
    """
    Convert input to a 2-tuple.

    If input is already a tuple of length 2, return it as is.
    If input is an integer, return a tuple of (x, x).

    Args:
        x: Input value to convert to 2-tuple. Can be an integer or a tuple
           of two integers.

    Returns:
        A 2-tuple of the form (a, b).
    """
    if isinstance(x, tuple):
        assert len(x) == 2, f"Expected tuple of length 2, got length {len(x)}"
        return x

    assert isinstance(x, int), f"Expected int or tuple, got {type(x)}"
    return (x, x)


class PatchEmbed(nn.Module):
    """
    2D Image to Patch Embedding Module.

    Converts input images into patch embeddings using a convolutional projection.
    Transforms input from (B, C, H, W) to (B, N, D) where N is the number of patches.

    Args:
        img_size: Expected image size. Can be an integer (square image) or a tuple (H, W)
        patch_size: Size of each patch. Can be an integer (square patch) or a tuple (H, W)
        in_chans: Number of input image channels, default is 3
        embed_dim: Number of linear projection output channels (embedding dimension),
                  default is 768
        norm_layer: Normalization layer constructor. If None, no normalization is applied
        flatten_embedding: Whether to flatten the embedding to (B, N, D).
                          If False, returns (B, H, W, D)
    """

    def __init__(
        self,
        img_size: int | tuple[int, int] = 224,
        patch_size: int | tuple[int, int] = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Callable | None = None,
        flatten_embedding: bool = True,
    ) -> None:
        super().__init__()

        # ========== Step 1: Convert inputs to 2-tuples ==========
        image_HW = _make_2tuple(img_size)
        patch_HW = _make_2tuple(patch_size)
        patch_grid_size = (image_HW[0] // patch_HW[0], image_HW[1] // patch_HW[1])

        # ========== Step 2: Store configuration parameters ==========
        self.img_size = image_HW
        self.patch_size = patch_HW
        self.patches_resolution = patch_grid_size
        self.num_patches = patch_grid_size[0] * patch_grid_size[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.flatten_embedding = flatten_embedding

        # ========== Step 3: Initialize projection and normalization layers ==========
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_HW, stride=patch_HW
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass: convert image to patch embeddings.

        Args:
            x: Input image tensor with shape [B, C, H, W]

        Returns:
            Patch embeddings with shape [B, N, D] if flatten_embedding is True,
            or [B, H, W, D] if flatten_embedding is False, where N = H * W
        """
        batch_size, num_channels, input_H, input_W = x.shape

        # ========== Step 1: Project image to patch embeddings ==========
        x = self.proj(x)  # [B, embed_dim, H, W]
        patch_H, patch_W = x.size(2), x.size(3)

        # ========== Step 2: Flatten spatial dimensions ==========
        x = x.flatten(2).transpose(1, 2)  # [B, H*W, embed_dim]

        # ========== Step 3: Apply normalization ==========
        x = self.norm(x)

        # ========== Step 4: Reshape if needed ==========
        if not self.flatten_embedding:
            x = x.reshape(
                batch_size, patch_H, patch_W, self.embed_dim
            )  # [B, H, W, embed_dim]

        return x

    def flops(self) -> float:
        """
        Calculate the number of floating point operations (FLOPs) for the patch embedding.

        Returns:
            Total number of FLOPs
        """
        patch_H, patch_W = self.patches_resolution
        kernel_size = self.patch_size[0] * self.patch_size[1]

        # Convolution FLOPs: output_size * kernel_size * in_channels * out_channels
        flops = patch_H * patch_W * self.embed_dim * self.in_chans * kernel_size

        # Normalization FLOPs (if applicable)
        if self.norm is not None:
            flops += patch_H * patch_W * self.embed_dim

        return flops

    def reset_parameters(self) -> None:
        """
        Reset parameters using uniform initialization.

        Initializes the convolutional projection weights and bias using uniform
        distribution based on the input channels and patch size.
        """
        # Xavier-like initialization: uniform in [-sqrt(k), sqrt(k)]
        k = 1 / (self.in_chans * (self.patch_size[0] ** 2))
        init_range = math.sqrt(k)
        nn.init.uniform_(self.proj.weight, -init_range, init_range)
        if self.proj.bias is not None:
            nn.init.uniform_(self.proj.bias, -init_range, init_range)


# ============================================================================
# Normalization and Scaling
# ============================================================================


class LayerScale(nn.Module):
    """
    Layer Scale Module.

    Applies learnable scaling to the input tensor. This is commonly used in modern
    Transformer architectures to stabilize training and improve performance.

    Args:
        dim: Dimension of the input tensor (and the scaling parameter)
        init_values: Initial value for the scaling parameter, default is 1e-5
        inplace: Whether to perform in-place multiplication, default is False
        device: Device to place the module on, if None uses default device
    """

    def __init__(
        self,
        dim: int,
        init_values: float | Tensor = 1e-5,
        inplace: bool = False,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(torch.empty(dim, device=device))
        self.init_values = init_values

    def reset_parameters(self) -> None:
        """
        Reset the scaling parameter to its initial value.
        """
        if isinstance(self.init_values, Tensor):
            self.gamma.data.copy_(self.init_values)
        else:
            nn.init.constant_(self.gamma, self.init_values)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass: scale the input tensor.

        Args:
            x: Input tensor with shape [..., dim]

        Returns:
            Scaled tensor with shape [..., dim]
        """
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization Module.

    Implements RMSNorm, a simplified variant of LayerNorm that normalizes using the
    root mean square of the input instead of the mean and variance.

    Args:
        dim: Dimension of the input tensor (and the normalization parameter)
        eps: Small value added to the denominator for numerical stability,
            default is 1e-5
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def reset_parameters(self) -> None:
        """
        Reset the normalization weight parameter to ones.
        """
        nn.init.constant_(self.weight, 1)

    def _norm(self, x: Tensor) -> Tensor:
        """
        Apply RMS normalization to the input tensor.

        Args:
            x: Input tensor with shape [..., dim]

        Returns:
            Normalized tensor with shape [..., dim]
        """
        # Compute root mean square: sqrt(mean(x^2))
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass: apply RMS normalization and scale.

        Args:
            x: Input tensor with shape [..., dim]

        Returns:
            Normalized and scaled tensor with shape [..., dim]
        """
        # Normalize in float32 for numerical stability, then cast back to original dtype
        normalized = self._norm(x.float()).type_as(x)
        return normalized * self.weight
