"""
Attention Mechanism Module.

This module implements self-attention mechanisms for Vision Transformers, including
standard self-attention with RoPE (Rotary Position Embedding) support and causal
self-attention for autoregressive models.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ============================================================================
# RoPE (Rotary Position Embedding) Helper Functions
# ============================================================================


def rope_rotate_half(x: Tensor) -> Tensor:
    """
    Rotate half the hidden dimension of the input tensor.

    This function is used in RoPE (Rotary Position Embedding) to apply rotation.
    It splits the input along the last dimension, negates and swaps the halves.

    Example:
        Input:  [x0, x1, x2, x3, x4, x5]
        Output: [-x3, -x4, -x5, x0, x1, x2]

    Args:
        x: Input tensor with shape [..., D]

    Returns:
        Rotated tensor with shape [..., D]
    """
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    """
    Apply RoPE (Rotary Position Embedding) to the input tensor.

    Args:
        x: Input tensor with shape [..., D]
        sin: Sin values with shape [..., D]
        cos: Cos values with shape [..., D]

    Returns:
        Rotated tensor with shape [..., D]
    """
    return (x * cos) + (rope_rotate_half(x) * sin)


# ============================================================================
# Attention Modules
# ============================================================================


class LinearKMaskedBias(nn.Linear):
    """
    Linear layer with masked K bias for attention mechanisms.

    This layer extends nn.Linear to support masking the bias for the K (key) projection
    in attention mechanisms. The output features must be divisible by 3 (for Q, K, V).

    Args:
        *args: Positional arguments passed to nn.Linear
        **kwargs: Keyword arguments passed to nn.Linear
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        out_features = self.out_features
        assert out_features % 3 == 0, (
            f"out_features ({out_features}) must be divisible by 3"
        )

        # Register bias mask if bias is enabled
        if self.bias is not None:
            self.register_buffer(
                "bias_mask", torch.full_like(self.bias, fill_value=math.nan)
            )

    def forward(self, input: Tensor) -> Tensor:
        """
        Forward pass with masked bias.

        Args:
            input: Input tensor with shape [..., in_features]

        Returns:
            Output tensor with shape [..., out_features]
        """
        # Apply mask to bias if bias exists (masking K bias with NaN)
        if self.bias is not None:
            masked_bias = self.bias * self.bias_mask.to(self.bias.dtype)  # type: ignore[operator]
        else:
            masked_bias = None
        return F.linear(input, self.weight, masked_bias)


class SelfAttention(nn.Module):
    """
    Self-Attention Module with RoPE support.

    Implements multi-head self-attention mechanism with optional RoPE
    (Rotary Position Embedding).

    Args:
        dim: Embedding dimension
        num_heads: Number of attention heads, default is 8
        qkv_bias: Whether to use bias in QKV projection, default is False
        proj_bias: Whether to use bias in output projection, default is True
        attn_drop: Attention dropout probability, default is 0.0
        proj_drop: Output projection dropout probability, default is 0.0
        mask_k_bias: Whether to mask K bias (use LinearKMaskedBias), default is False
        device: Device to place the module on, if None uses default device
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        # Choose linear layer class based on mask_k_bias flag
        linear_class = LinearKMaskedBias if mask_k_bias else nn.Linear
        self.qkv = linear_class(dim, dim * 3, bias=qkv_bias, device=device)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias, device=device)
        self.proj_drop = nn.Dropout(proj_drop)

    def apply_rope(
        self, q: Tensor, k: Tensor, rope: tuple[Tensor, Tensor]
    ) -> tuple[Tensor, Tensor]:
        """
        Apply RoPE (Rotary Position Embedding) to query and key tensors.

        All operations use the dtype of rope, and the output is cast back to the
        original dtype of q and k. Handles cases where the sequence length is longer
        than the RoPE embedding by keeping a prefix without rotation.

        Args:
            q: Query tensor with shape [B, num_heads, N, head_dim]
            k: Key tensor with shape [B, num_heads, N, head_dim]
            rope: Tuple of (sin, cos) tensors with shape
                  [B, num_heads, hw, head_dim] or [num_heads, hw, head_dim]

        Returns:
            Tuple of (rotated_q, rotated_k) with shape [B, num_heads, N, head_dim]
        """
        # ========== Step 1: Save original dtypes and convert to rope dtype ==========
        q_dtype = q.dtype
        k_dtype = k.dtype
        sin, cos = rope
        rope_dtype = sin.dtype

        q = q.to(dtype=rope_dtype)
        k = k.to(dtype=rope_dtype)

        # ========== Step 2: Handle sequence length mismatch ==========
        sequence_length = q.shape[-2]
        rope_length = sin.shape[-2]
        prefix_length = sequence_length - rope_length
        assert prefix_length >= 0, (
            f"Sequence length ({sequence_length}) must be >= RoPE length ({rope_length})"
        )

        # ========== Step 3: Apply RoPE to query ==========
        q_prefix = q[:, :, :prefix_length, :]
        q_rotated = rope_apply(
            q[:, :, prefix_length:, :], sin, cos
        )  # [B, num_heads, hw, head_dim]
        q = torch.cat((q_prefix, q_rotated), dim=-2)  # [B, num_heads, N, head_dim]

        # ========== Step 4: Apply RoPE to key ==========
        k_prefix = k[:, :, :prefix_length, :]
        k_rotated = rope_apply(
            k[:, :, prefix_length:, :], sin, cos
        )  # [B, num_heads, hw, head_dim]
        k = torch.cat((k_prefix, k_rotated), dim=-2)  # [B, num_heads, N, head_dim]

        # ========== Step 5: Cast back to original dtypes ==========
        q = q.to(dtype=q_dtype)
        k = k.to(dtype=k_dtype)

        return q, k

    def forward(
        self,
        x: Tensor,
        attn_bias: Tensor | None = None,
        rope: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """
        Forward pass for a single tensor.

        Args:
            x: Input tensor with shape [B, N, dim]
            attn_bias: Attention bias (currently not supported, must be None)
            rope: Optional RoPE embeddings as tuple (sin, cos)

        Returns:
            Output tensor with shape [B, N, dim]
        """
        qkv = self.qkv(x)
        attn_output = self.compute_attention(qkv=qkv, attn_bias=attn_bias, rope=rope)
        x = self.proj(attn_output)
        x = self.proj_drop(x)
        return x

    def compute_attention(
        self,
        qkv: Tensor,
        attn_bias: Tensor | None = None,
        rope: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """
        Compute attention from QKV tensor.

        Args:
            qkv: QKV tensor with shape [B, N, 3 * dim]
            attn_bias: Attention bias (currently not supported, must be None)
            rope: Optional RoPE embeddings as tuple (sin, cos)

        Returns:
            Attention output tensor with shape [B, N, dim]
        """
        assert attn_bias is None, "attn_bias is not currently supported"

        batch_size, num_tokens, _ = qkv.shape
        embed_dim = self.qkv.in_features

        # ========== Step 1: Reshape QKV and split into Q, K, V ==========
        qkv = qkv.reshape(
            batch_size, num_tokens, 3, self.num_heads, embed_dim // self.num_heads
        )
        q, k, v = torch.unbind(qkv, dim=2)
        q, k, v = [
            t.transpose(1, 2) for t in [q, k, v]
        ]  # [B, num_heads, N, head_dim]

        # ========== Step 2: Apply RoPE if provided ==========
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)

        # ========== Step 3: Compute scaled dot-product attention ==========
        attn_output = F.scaled_dot_product_attention(q, k, v)
        attn_output = attn_output.transpose(1, 2)  # [B, N, num_heads, head_dim]

        # ========== Step 4: Reshape to output format ==========
        return attn_output.reshape([batch_size, num_tokens, embed_dim])


class CausalSelfAttention(nn.Module):
    """
    Causal Self-Attention Module.

    Implements causal (autoregressive) self-attention mechanism for sequential models.
    Uses a causal mask to prevent attention to future positions.

    Args:
        dim: Embedding dimension
        num_heads: Number of attention heads, default is 8
        qkv_bias: Whether to use bias in QKV projection, default is False
        proj_bias: Whether to use bias in output projection, default is True
        attn_drop: Attention dropout probability, default is 0.0
        proj_drop: Output projection dropout probability, default is 0.0
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def init_weights(
        self,
        init_attn_std: float | None = None,
        init_proj_std: float | None = None,
        factor: float = 1.0,
    ) -> None:
        """
        Initialize weights using normal distribution.

        Args:
            init_attn_std: Standard deviation for attention weights.
                          If None, uses dim^-0.5
            init_proj_std: Standard deviation for projection weights.
                          If None, uses init_attn_std * factor
            factor: Factor to multiply init_attn_std for projection weights,
                   default is 1.0
        """
        init_attn_std_val = init_attn_std or (self.dim**-0.5)
        init_proj_std_val = init_proj_std or (init_attn_std_val * factor)

        nn.init.normal_(self.qkv.weight, std=init_attn_std_val)
        nn.init.normal_(self.proj.weight, std=init_proj_std_val)

        if self.qkv.bias is not None:
            nn.init.zeros_(self.qkv.bias)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor, is_causal: bool = True) -> Tensor:
        """
        Forward pass with causal attention.

        Args:
            x: Input tensor with shape [B, N, dim]
            is_causal: Whether to apply causal mask, default is True

        Returns:
            Output tensor with shape [B, N, dim]
        """
        batch_size, num_tokens, embed_dim = x.shape

        # ========== Step 1: Compute QKV and reshape ==========
        qkv = self.qkv(x).reshape(
            batch_size, num_tokens, 3, self.num_heads, embed_dim // self.num_heads
        )
        q, k, v = torch.unbind(qkv, dim=2)
        q, k, v = [
            t.transpose(1, 2) for t in [q, k, v]
        ]  # [B, num_heads, N, head_dim]

        # ========== Step 2: Compute causal scaled dot-product attention ==========
        attn_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=is_causal,
        )

        # ========== Step 3: Reshape and apply output projection ==========
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, num_tokens, embed_dim)
        )
        output = self.proj_drop(self.proj(attn_output))

        return output
