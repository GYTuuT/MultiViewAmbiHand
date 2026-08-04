"""
Transformer Block Module.

This module implements Transformer blocks for Vision Transformers, including standard
self-attention blocks with RoPE support and causal self-attention blocks for
autoregressive models.
"""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from .attention import CausalSelfAttention, SelfAttention
from .components import LayerScale, Mlp, SwiGLUFFN

# Configure torch.compile settings for better performance
torch._dynamo.config.automatic_dynamic_shapes = False
torch._dynamo.config.accumulated_cache_size_limit = 1024


# ============================================================================
# Self-Attention Block
# ============================================================================


class SelfAttentionBlock(nn.Module):
    """
    Self-Attention Transformer Block.

    Implements a standard Transformer block with self-attention and feed-forward network.
    Supports RoPE (Rotary Position Embedding) and includes optional drop path
    regularization for training.

    Args:
        dim: Embedding dimension
        num_heads: Number of attention heads
        ffn_ratio: Ratio of feed-forward hidden dimension to embedding dimension,
                  default is 4.0
        qkv_bias: Whether to use bias in QKV projection, default is False
        proj_bias: Whether to use bias in attention output projection, default is True
        ffn_bias: Whether to use bias in feed-forward network, default is True
        drop: Dropout probability for feed-forward network, default is 0.0
        attn_drop: Attention dropout probability, default is 0.0
        init_values: Initial value for layer scale. If None, no layer scaling is applied
        drop_path: Drop path probability for stochastic depth, default is 0.0
        act_layer: Activation layer constructor, default is GELU
        norm_layer: Normalization layer constructor, default is LayerNorm
        attn_class: Attention class to use, default is SelfAttention
        ffn_layer: Feed-forward layer class to use, default is Mlp
        mask_k_bias: Whether to mask K bias in attention, default is False
        device: Device to place the module on, if None uses default device
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values: float | None = None,
        drop_path: float = 0.0,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = SelfAttention,
        ffn_layer: Callable[..., nn.Module] = Mlp,
        mask_k_bias: bool = False,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()

        # ========== Step 1: Initialize normalization and attention layers ==========
        self.norm1 = norm_layer(dim)
        self.attn = attn_class(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            mask_k_bias=mask_k_bias,
            device=device,
        )
        self.ls1 = (
            LayerScale(dim, init_values=init_values, device=device)
            if init_values
            else nn.Identity()
        )

        # ========== Step 2: Initialize feed-forward network layers ==========
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * ffn_ratio)
        self.mlp = ffn_layer(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
            bias=ffn_bias,
            device=device,
        )
        self.ls2 = (
            LayerScale(dim, init_values=init_values, device=device)
            if init_values
            else nn.Identity()
        )

        # ========== Step 3: Store drop path configuration ==========
        self.sample_drop_ratio = drop_path

    @staticmethod
    def _maybe_index_rope(
        rope: tuple[Tensor, Tensor] | None, indices: Tensor
    ) -> tuple[Tensor, Tensor] | None:
        """
        Conditionally index RoPE embeddings if they have a batch dimension.

        Args:
            rope: Optional tuple of (sin, cos) tensors
            indices: Indices to select from batch dimension

        Returns:
            Indexed RoPE embeddings if rope has batch dimension,
            otherwise original rope
        """
        if rope is None:
            return None

        sin, cos = rope
        assert sin.ndim == cos.ndim, (
            "sin and cos must have the same number of dimensions"
        )

        if sin.ndim == 4:
            # RoPE has batch dimension: [batch, heads, patches, embed_dim]
            # Index into the batch dimension
            return sin[indices], cos[indices]
        else:
            # No batch dimension: [heads, patches, embed_dim] or [patches, embed_dim]
            # Return as-is without indexing
            return sin, cos

    def forward(
        self, x: Tensor, rope: tuple[Tensor, Tensor] | None = None
    ) -> Tensor:
        """
        Forward pass for a single tensor.

        Args:
            x: Input tensor with shape [B, N, dim]
            rope: Optional RoPE embeddings as tuple (sin, cos)

        Returns:
            Output tensor with shape [B, N, dim]
        """
        batch_size, _, _ = x.shape

        # ========== Step 1: Compute drop path parameters ==========
        sample_subset_size = max(int(batch_size * (1 - self.sample_drop_ratio)), 1)
        residual_scale_factor = batch_size / sample_subset_size

        if self.training and self.sample_drop_ratio > 0.0:
            # ========== Step 2a: Apply drop path to attention ==========
            indices_1 = (torch.randperm(batch_size, device=x.device))[
                :sample_subset_size
            ]

            x_subset_1 = x[indices_1]
            rope_subset = self._maybe_index_rope(rope, indices_1)
            residual_1 = self.attn(self.norm1(x_subset_1), rope=rope_subset)

            x_attn = torch.index_add(
                x,
                dim=0,
                source=self.ls1(residual_1),
                index=indices_1,
                alpha=residual_scale_factor,
            )

            # ========== Step 2b: Apply drop path to feed-forward network ==========
            indices_2 = (torch.randperm(batch_size, device=x.device))[
                :sample_subset_size
            ]

            x_subset_2 = x_attn[indices_2]
            residual_2 = self.mlp(self.norm2(x_subset_2))

            x_ffn = torch.index_add(
                x_attn,
                dim=0,
                source=self.ls2(residual_2),
                index=indices_2,
                alpha=residual_scale_factor,
            )
        else:
            # ========== Step 3: Standard forward pass without drop path ==========
            x_attn = x + self.ls1(self.attn(self.norm1(x), rope=rope))
            x_ffn = x_attn + self.ls2(self.mlp(self.norm2(x_attn)))

        return x_ffn


# ============================================================================
# Causal Self-Attention Block
# ============================================================================


class CausalSelfAttentionBlock(nn.Module):
    """
    Causal Self-Attention Transformer Block.

    Implements a Transformer block with causal self-attention for autoregressive models.
    Uses causal masking to prevent attention to future positions.

    Args:
        dim: Embedding dimension
        num_heads: Number of attention heads
        ffn_ratio: Ratio of feed-forward hidden dimension to embedding dimension,
                  default is 4.0
        ls_init_value: Initial value for layer scale. If None, no layer scaling is applied
        is_causal: Whether to apply causal masking, default is True
        act_layer: Activation layer constructor, default is GELU
        norm_layer: Normalization layer constructor, default is LayerNorm
        dropout_prob: Dropout probability for attention and feed-forward, default is 0.0
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        ls_init_value: float | None = None,
        is_causal: bool = True,
        act_layer: Callable = nn.GELU,
        norm_layer: Callable = nn.LayerNorm,
        dropout_prob: float = 0.0,
    ) -> None:
        super().__init__()

        self.dim = dim
        self.is_causal = is_causal

        # ========== Step 1: Initialize attention branch ==========
        self.ls1 = (
            LayerScale(dim, init_values=ls_init_value)
            if ls_init_value
            else nn.Identity()
        )
        self.attention_norm = norm_layer(dim)
        self.attention = CausalSelfAttention(
            dim, num_heads, attn_drop=dropout_prob, proj_drop=dropout_prob
        )

        # ========== Step 2: Initialize feed-forward branch ==========
        self.ffn_norm = norm_layer(dim)
        ffn_hidden_dim = int(dim * ffn_ratio)
        self.feed_forward = Mlp(
            in_features=dim,
            hidden_features=ffn_hidden_dim,
            drop=dropout_prob,
            act_layer=act_layer,
        )

        self.ls2 = (
            LayerScale(dim, init_values=ls_init_value)
            if ls_init_value
            else nn.Identity()
        )

    def init_weights(
        self,
        init_attn_std: float | None = None,
        init_proj_std: float | None = None,
        init_fc_std: float | None = None,
        factor: float = 1.0,
    ) -> None:
        """
        Initialize weights using normal distribution.

        Args:
            init_attn_std: Standard deviation for attention weights.
                          If None, uses dim^-0.5
            init_proj_std: Standard deviation for projection weights.
                          If None, uses init_attn_std * factor
            init_fc_std: Standard deviation for feed-forward weights.
                        If None, uses (2 * dim)^-0.5
            factor: Factor to multiply init_attn_std for projection weights,
                   default is 1.0
        """
        init_attn_std_val = init_attn_std or (self.dim**-0.5)
        init_proj_std_val = init_proj_std or (init_attn_std_val * factor)
        init_fc_std_val = init_fc_std or ((2 * self.dim) ** -0.5)

        # Initialize attention weights
        self.attention.init_weights(init_attn_std_val, init_proj_std_val)

        # Initialize normalization layers
        self.attention_norm.reset_parameters()
        self.ffn_norm.reset_parameters()

        # Initialize feed-forward weights
        nn.init.normal_(self.feed_forward.fc1.weight, std=init_fc_std_val)
        nn.init.normal_(self.feed_forward.fc2.weight, std=init_proj_std_val)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through the causal self-attention block.

        Args:
            x: Input tensor with shape [B, N, dim]

        Returns:
            Output tensor with shape [B, N, dim]
        """
        # ========== Step 1: Apply attention with residual connection ==========
        x_attn = x + self.ls1(self.attention(self.attention_norm(x), self.is_causal))

        # ========== Step 2: Apply feed-forward network with residual connection ==========
        x_ffn = x_attn + self.ls2(self.feed_forward(self.ffn_norm(x_attn)))

        return x_ffn
