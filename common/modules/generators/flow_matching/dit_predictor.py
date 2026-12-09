"""Conditional DiT velocity-field predictor for Flow Matching.

Conforms to the :class:`VelocityFieldPredictor` interface, accepting **continuous**
time t ∈ [0,1] instead of discrete timestep indices.

Design
------
noisy_data [B, D] -> DataTokenizer -> tokens [B, N, d_model]
time [B] or [B,1] -> FourierTimeEmbedding -> t_embed [B, d_model]
context [B, C] -> ContinuousConditionEncoder -> cond_tokens + cond_global
tokens + cond_tokens + (t_embed + cond_global) -> ConditionalDiTBackbone -> [B, N, d_model]
-> DataDetokenizer -> predicted_velocity [B, D]
"""

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .mlp_predictor import VelocityFieldPredictor

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class DiTVelocityPredictorConfig:
    """Configuration for :class:`ConditionalDiTVelocityPredictor`.

    Attributes
    ----------
    num_data_tokens : int
        Number of tokens the input vector is split into.
    num_condition_tokens : int
        Number of condition tokens for cross-attention.
    d_model : int
        Transformer hidden dimension.
    num_layers : int
        Number of transformer layers.
    num_heads : int
        Number of attention heads.
    mlp_ratio : int
        MLP hidden dim = mlp_ratio * d_model.
    dropout : float
        Dropout rate inside transformer blocks.
    bias : bool
        Whether to use bias in linear layers.
    """

    num_data_tokens: int = 16
    num_condition_tokens: int = 16
    d_model: int = 256
    num_layers: int = 6
    num_heads: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.1
    bias: bool = False


# ---------------------------------------------------------------------------
# Lightweight data container
# ---------------------------------------------------------------------------


@dataclass
class ConditionTokens:
    """Token and global condition vectors produced by the condition encoder.

    Attributes
    ----------
    tokens : Tensor
        Condition tokens for cross-attention, shape=(B, num_condition_tokens, d_model).
    global_vec : Tensor
        Global conditioning vector for adaptive modulation, shape=(B, d_model).
    """

    tokens: Tensor
    global_vec: Tensor


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root mean square layer normalization.

    Attributes
    ----------
    eps : float
        Small constant for numerical stability.
    weight : nn.Parameter
        Learnable scale parameter, shape=(dim,).
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Initialize RMSNorm.

        Parameters
        ----------
        dim : int
            Number of features to normalize. Must be positive.
        eps : float, optional
            Small constant for numerical stability. Default: 1e-6.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        """Apply root mean square normalization with learnable scale.

        Parameters
        ----------
        x : Tensor
            Input tensor. Shape: (..., dim).

        Returns
        -------
        Tensor
            Normalized and scaled tensor. Shape: (..., dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        norm = x.norm(2, dim=-1, keepdim=True) * (x.size(-1) ** -0.5)
        return self.weight * x / (norm + self.eps)


class SwiGLU(nn.Module):
    """SwiGLU activation with gated linear unit.

    Attributes
    ----------
    w12 : nn.Linear
        Projects input to double hidden dim for gate and value.
    w3 : nn.Linear
        Projects gated hidden dim back to input dim.
    """

    def __init__(self, dim: int, hidden_dim: int, bias: bool = False) -> None:
        """Initialize SwiGLU.

        Parameters
        ----------
        dim : int
            Input and output dimension. Must be positive.
        hidden_dim : int
            Hidden dimension after gating. Must be positive.
        bias : bool, optional
            Whether to use bias in linear layers. Default: False.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        """Apply SwiGLU: SiLU-gated linear transformation.

        Parameters
        ----------
        x : Tensor
            Input tensor. Shape: (..., dim).

        Returns
        -------
        Tensor
            Transformed tensor. Shape: (..., dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        x12 = self.w12(x)  # (..., dim) -> (..., hidden_dim * 2)
        x1, x2 = x12.chunk(2, dim=-1)  # each (..., hidden_dim)
        return self.w3(F.silu(x1) * x2)  # (..., hidden_dim) -> (..., dim)


class AdaLNZero(nn.Module):
    """Adaptive Layer Norm with zero-initialized modulation parameters.

    Produces shift, scale, and gate parameters conditioned on a global vector,
    following the DiT design where modulation is zero-initialized at training start.

    Attributes
    ----------
    num_outputs : int
        Number of modulation parameter groups to produce.
    proj : nn.Sequential
        SiLU + Linear projection from cond_dim to num_outputs * dim.
    """

    def __init__(self, dim: int, cond_dim: int, num_outputs: int = 6) -> None:
        """Initialize AdaLNZero.

        Parameters
        ----------
        dim : int
            Feature dimension to modulate. Must be positive.
        cond_dim : int
            Dimension of the conditioning vector. Must be positive.
        num_outputs : int, optional
            Number of (shift, scale, gate) parameter groups. Default: 6.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.num_outputs = num_outputs
        self.proj = nn.Sequential(
            nn.SiLU(), nn.Linear(cond_dim, num_outputs * dim, bias=False)
        )
        last_layer = cast(nn.Linear, self.proj[-1])
        nn.init.zeros_(last_layer.weight)

    def forward(self, cond: Tensor) -> list[Tensor]:
        """Generate modulation parameters from conditioning vector.

        Parameters
        ----------
        cond : Tensor
            Conditioning vector. Shape: (B, cond_dim).

        Returns
        -------
        list of Tensor
            Modulation parameters, each with shape (B, dim).
            Length equals num_outputs (typically shift, scale, gate triplets).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        params = self.proj(cond).chunk(self.num_outputs, dim=-1)
        return list(params)


class SelfAttention(nn.Module):
    """Multi-head self-attention with optional masking.

    Attributes
    ----------
    num_heads : int
        Number of attention heads.
    head_dim : int
        Dimension per head (dim // num_heads).
    scale : float
        Inverse square root of head_dim for scaled dot-product.
    qkv : nn.Linear
        Combined query-key-value projection.
    proj : nn.Linear
        Output projection after attention.
    dropout : nn.Dropout
        Dropout applied to attention weights.
    """

    def __init__(
        self, dim: int, num_heads: int, bias: bool = False, dropout: float = 0.0
    ) -> None:
        """Initialize SelfAttention.

        Parameters
        ----------
        dim : int
            Input feature dimension. Must be divisible by num_heads.
        num_heads : int
            Number of attention heads. Must be positive.
        bias : bool, optional
            Whether to include bias in projections. Default: False.
        dropout : float, optional
            Dropout rate on attention weights. Default: 0.0.

        Raises
        ------
        AssertionError
            If dim is not divisible by num_heads.
        """
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=bias)
        self.proj = nn.Linear(dim, dim, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """Compute scaled dot-product self-attention.

        Parameters
        ----------
        x : Tensor
            Input token sequence. Shape: (B, N, dim).
        mask : Tensor, optional
            Attention mask where 0 = masked positions. Shape: broadcastable to (B, H, N, N).

        Returns
        -------
        Tensor
            Attended output. Shape: (B, N, dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (B, H, N, D)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = (
            (attn @ v).transpose(1, 2).reshape(B, N, C)
        )  # (B, H, N, D) -> (B, N, C)
        return self.proj(out)


class CrossAttention(nn.Module):
    """Multi-head cross-attention between queries and conditioning key-values.

    Attributes
    ----------
    num_heads : int
        Number of attention heads.
    head_dim : int
        Dimension per head (dim // num_heads).
    scale : float
        Inverse square root of head_dim.
    q_proj : nn.Linear
        Query projection from input dim.
    kv_proj : nn.Linear
        Combined key-value projection from conditioning dim.
    proj : nn.Linear
        Output projection.
    dropout : nn.Dropout
        Dropout applied to attention weights.
    """

    def __init__(
        self, dim: int, num_heads: int, bias: bool = False, dropout: float = 0.0
    ) -> None:
        """Initialize CrossAttention.

        Parameters
        ----------
        dim : int
            Input and output feature dimension. Must be divisible by num_heads.
        num_heads : int
            Number of attention heads. Must be positive.
        bias : bool, optional
            Whether to include bias in projections. Default: False.
        dropout : float, optional
            Dropout rate on attention weights. Default: 0.0.

        Raises
        ------
        AssertionError
            If dim is not divisible by num_heads.
        """
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dim, dim, bias=bias)
        self.kv_proj = nn.Linear(dim, dim * 2, bias=bias)
        self.proj = nn.Linear(dim, dim, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, cond: Tensor, mask: Tensor | None = None) -> Tensor:
        """Compute scaled dot-product cross-attention against condition tokens.

        Parameters
        ----------
        x : Tensor
            Query token sequence. Shape: (B, N, dim).
        cond : Tensor
            Conditioning key-value tokens. Shape: (B, M, dim).
        mask : Tensor, optional
            Attention mask where 0 = masked positions. Shape: broadcastable to (B, H, N, M).

        Returns
        -------
        Tensor
            Cross-attended output. Shape: (B, N, dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        B, N, C = x.shape
        _, M, _ = cond.shape
        q = (
            self.q_proj(x)
            .reshape(B, N, self.num_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )  # (B, H, N, D)
        kv = (
            self.kv_proj(cond)
            .reshape(B, M, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        k, v = kv[0], kv[1]  # each (B, H, M, D)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, M)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = (
            (attn @ v).transpose(1, 2).reshape(B, N, C)
        )  # (B, H, N, D) -> (B, N, C)
        return self.proj(out)


class ConditionalDiTBlock(nn.Module):
    """Single DiT block with self-attention, cross-attention, and AdaLN modulation.

    Each sub-layer (self-attention, cross-attention, MLP) is modulated by
    adaptive shift/scale/gate parameters derived from the conditioning vector.

    Attributes
    ----------
    norm1 : RMSNorm
        Pre-norm for self-attention.
    attn : SelfAttention
        Multi-head self-attention.
    norm2 : RMSNorm
        Pre-norm for cross-attention.
    cross_attn : CrossAttention
        Multi-head cross-attention to condition tokens.
    norm3 : RMSNorm
        Pre-norm for MLP.
    mlp : SwiGLU
        Feed-forward network with SwiGLU activation.
    adaLN : AdaLNZero
        Adaptive layer norm producing 9 modulation parameters.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: int = 4,
        cond_dim: int = 1024,
        bias: bool = False,
        dropout: float = 0.0,
    ) -> None:
        """Initialize ConditionalDiTBlock.

        Parameters
        ----------
        dim : int
            Token feature dimension. Must be divisible by num_heads.
        num_heads : int
            Number of attention heads.
        mlp_ratio : int, optional
            MLP hidden dim multiplier (hidden = mlp_ratio * dim). Default: 4.
        cond_dim : int, optional
            Conditioning vector dimension for AdaLN. Default: 1024.
        bias : bool, optional
            Whether to use bias in linear layers. Default: False.
        dropout : float, optional
            Dropout rate for attention weights. Default: 0.0.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = SelfAttention(dim, num_heads, bias=bias, dropout=dropout)
        self.norm2 = RMSNorm(dim)
        self.cross_attn = CrossAttention(dim, num_heads, bias=bias, dropout=dropout)
        self.norm3 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, int(mlp_ratio * dim), bias=bias)
        self.adaLN = AdaLNZero(dim, cond_dim, num_outputs=9)

    def forward(
        self,
        x: Tensor,
        cond_tokens: Tensor,
        cond_vec: Tensor,
        cross_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply one DiT block: modulate, self-attend, cross-attend, and feed-forward.

        Parameters
        ----------
        x : Tensor
            Input token sequence. Shape: (B, N, dim).
        cond_tokens : Tensor
            Conditioning tokens for cross-attention. Shape: (B, M, dim).
        cond_vec : Tensor
            Global conditioning vector for AdaLN modulation. Shape: (B, dim).
        cross_mask : Tensor, optional
            Mask for cross-attention. Shape: broadcastable to (B, H, N, M).

        Returns
        -------
        Tensor
            Updated token sequence. Shape: (B, N, dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        (
            shift_sa,
            scale_sa,
            gate_sa,
            shift_ca,
            scale_ca,
            gate_ca,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN(cond_vec)

        h = self.norm1(x)
        h = h * (1 + scale_sa.unsqueeze(1)) + shift_sa.unsqueeze(1)  # AdaLN modulate
        x = x + gate_sa.unsqueeze(1) * self.attn(h)  # Gated residual

        h = self.norm2(x)
        h = h * (1 + scale_ca.unsqueeze(1)) + shift_ca.unsqueeze(1)  # AdaLN modulate
        x = x + gate_ca.unsqueeze(1) * self.cross_attn(
            h, cond_tokens, mask=cross_mask
        )  # Gated residual

        h = self.norm3(x)
        h = h * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(
            1
        )  # AdaLN modulate
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)  # Gated residual

        return x


class ConditionalDiTBackbone(nn.Module):
    """Stack of ConditionalDiTBlocks with final normalization.

    Attributes
    ----------
    blocks : nn.ModuleList
        Sequential list of ConditionalDiTBlock layers.
    final_norm : RMSNorm
        Final RMS normalization applied after all blocks.
    """

    def __init__(
        self,
        dim: int,
        num_layers: int,
        num_heads: int,
        mlp_ratio: int,
        bias: bool,
        dropout: float,
    ) -> None:
        """Initialize ConditionalDiTBackbone.

        Parameters
        ----------
        dim : int
            Token feature dimension. Must be positive.
        num_layers : int
            Number of DiT blocks. Must be positive.
        num_heads : int
            Number of attention heads per block.
        mlp_ratio : int
            MLP hidden dim multiplier.
        bias : bool
            Whether to use bias in linear layers.
        dropout : float
            Dropout rate for attention weights.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                ConditionalDiTBlock(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    cond_dim=dim,
                    bias=bias,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(dim)

    def forward(
        self,
        x: Tensor,
        cond_tokens: Tensor,
        cond_vec: Tensor,
        cross_mask: Tensor | None = None,
    ) -> Tensor:
        """Pass tokens through all DiT blocks and final normalization.

        Parameters
        ----------
        x : Tensor
            Input token sequence. Shape: (B, N, dim).
        cond_tokens : Tensor
            Conditioning tokens for cross-attention. Shape: (B, M, dim).
        cond_vec : Tensor
            Global conditioning vector for AdaLN. Shape: (B, dim).
        cross_mask : Tensor, optional
            Mask for cross-attention. Shape: broadcastable to (B, H, N, M).

        Returns
        -------
        Tensor
            Transformed token sequence. Shape: (B, N, dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        for block in self.blocks:
            x = block(x, cond_tokens, cond_vec, cross_mask=cross_mask)
        return self.final_norm(x)


# ---------------------------------------------------------------------------
# Time embedding
# ---------------------------------------------------------------------------


class FourierTimeEmbedding(nn.Module):
    """Sinusoidal Fourier feature embedding followed by an MLP for continuous time.

    Maps scalar time values to a high-dimensional embedding using sinusoidal
    basis functions with exponentially spaced frequencies.

    Attributes
    ----------
    num_fourier : int
        Number of Fourier basis functions.
    max_period : float
        Maximum period for frequency computation.
    freqs : Tensor
        Legacy checkpoint buffer, shape=(num_fourier // 2,). Forward derives
        frequencies from ``max_period`` to avoid model-cast quantization.
    mlp : nn.Sequential
        Three-layer MLP projecting Fourier features to dim.
    """

    def __init__(
        self, dim: int, num_fourier: int = 256, max_period: float = 10000.0
    ) -> None:
        """Initialize FourierTimeEmbedding.

        Parameters
        ----------
        dim : int
            Output embedding dimension. Must be even.
        num_fourier : int, optional
            Number of sinusoidal basis functions. Default: 256.
        max_period : float, optional
            Maximum period controlling frequency range. Default: 10000.0.

        Raises
        ------
        AssertionError
            If dim is not even.
        """
        super().__init__()
        assert dim % 2 == 0
        self.num_fourier = num_fourier
        self.max_period = max_period
        half = num_fourier // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half
        )
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(num_fourier, dim, bias=False),
            nn.SiLU(),
            nn.Linear(dim, dim, bias=False),
            nn.SiLU(),
            nn.Linear(dim, dim, bias=False),
        )

    def forward(self, t: Tensor) -> Tensor:
        """Embed continuous time values into high-dimensional features.

        Parameters
        ----------
        t : Tensor
            Continuous time values in [0, 1]. Shape: (B,) or (B, 1).
            Features use at least float32, preserving float64 inputs, then
            convert to the learned MLP weight dtype under the outer AMP mode.

        Returns
        -------
        Tensor
            Time embedding. Shape: (B, dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        with torch.autocast(device_type=t.device.type, enabled=False):
            t = t.to(dtype=torch.promote_types(t.dtype, torch.float32))
            t_val = torch.unsqueeze(t, -1) if t.ndim == 1 else t
            half = self.num_fourier // 2
            freqs = torch.exp(
                -math.log(self.max_period)
                * torch.arange(half, device=t.device, dtype=t.dtype)
                / half
            )
            args = 2 * math.pi * t_val * freqs.unsqueeze(0)
            feat = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(feat.to(dtype=next(self.mlp.parameters()).dtype))


# ---------------------------------------------------------------------------
# Data tokenizer / detokenizer
# ---------------------------------------------------------------------------


class DataTokenizer(nn.Module):
    """Project flat data vectors into token sequences with learned positions.

    Attributes
    ----------
    num_tokens : int
        Number of output tokens.
    d_model : int
        Feature dimension per token.
    proj : nn.Linear
        Linear projection from data_dim to num_tokens * d_model.
    pos_embed : nn.Parameter
        Learned positional embeddings, shape=(1, num_tokens, d_model).
    """

    def __init__(self, data_dim: int, num_tokens: int, d_model: int) -> None:
        """Initialize DataTokenizer.

        Parameters
        ----------
        data_dim : int
            Dimension of the flat input data. Must be positive.
        num_tokens : int
            Number of tokens to produce. Must be positive.
        d_model : int
            Feature dimension per token. Must be positive.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.proj = nn.Linear(data_dim, num_tokens * d_model, bias=False)
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, d_model) * 0.02)

    def forward(self, x: Tensor) -> Tensor:
        """Tokenize flat data vectors into a sequence with positional embeddings.

        Parameters
        ----------
        x : Tensor
            Flat input data. Shape: (B, data_dim).

        Returns
        -------
        Tensor
            Token sequence with positional embeddings. Shape: (B, num_tokens, d_model).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        h = self.proj(x).view(
            x.size(0), self.num_tokens, self.d_model
        )  # (B, data_dim) -> (B, N, d_model)
        return h + self.pos_embed


class DataDetokenizer(nn.Module):
    """Flatten token sequences back into flat data vectors.

    Attributes
    ----------
    proj : nn.Linear
        Linear projection from (num_tokens * d_model) to data_dim.
    """

    def __init__(self, num_tokens: int, d_model: int, data_dim: int) -> None:
        """Initialize DataDetokenizer.

        Parameters
        ----------
        num_tokens : int
            Number of input tokens. Must be positive.
        d_model : int
            Feature dimension per token. Must be positive.
        data_dim : int
            Target output data dimension. Must be positive.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.proj = nn.Linear(num_tokens * d_model, data_dim, bias=False)

    def forward(self, tokens: Tensor) -> Tensor:
        """Flatten and project tokens back to a flat data vector.

        Parameters
        ----------
        tokens : Tensor
            Input token sequence. Shape: (B, num_tokens, d_model).

        Returns
        -------
        Tensor
            Flat output data. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return self.proj(
            tokens.view(tokens.size(0), -1)
        )  # (B, N, d_model) -> (B, N*d_model) -> (B, data_dim)


# ---------------------------------------------------------------------------
# Condition encoder
# ---------------------------------------------------------------------------


class ContinuousConditionEncoder(nn.Module):
    """Encode continuous conditioning vectors into token and global representations.

    Attributes
    ----------
    proj : nn.Linear
        Initial projection from in_dim to d_model.
    to_tokens : nn.Sequential
        Projects d_model to num_condition_tokens * d_model for token output.
    to_global : nn.Sequential
        Two-layer MLP producing a global conditioning vector.
    """

    def __init__(self, in_dim: int, d_model: int, num_condition_tokens: int) -> None:
        """Initialize ContinuousConditionEncoder.

        Parameters
        ----------
        in_dim : int
            Dimension of the raw conditioning input. Must be positive.
        d_model : int
            Internal feature dimension. Must be positive.
        num_condition_tokens : int
            Number of condition tokens to produce. Must be positive.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model, bias=False)
        self.to_tokens = nn.Sequential(
            nn.Linear(d_model, d_model * num_condition_tokens, bias=False), nn.GELU()
        )
        self.to_global = nn.Sequential(
            nn.Linear(d_model, d_model, bias=False),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=False),
        )

    def forward(self, x: Tensor) -> ConditionTokens:
        """Encode conditioning input into tokens and a global vector.

        Parameters
        ----------
        x : Tensor
            Raw conditioning vector. Shape: (B, in_dim).

        Returns
        -------
        ConditionTokens
            Named tuple with tokens, shape=(B, num_condition_tokens, d_model),
            and global_vec, shape=(B, d_model).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        h = self.proj(x)  # (B, in_dim) -> (B, d_model)
        tokens = self.to_tokens(h).view(
            x.size(0), -1, h.size(-1)
        )  # (B, d_model) -> (B, M, d_model)
        global_vec = self.to_global(h)  # (B, d_model) -> (B, d_model)
        return ConditionTokens(tokens=tokens, global_vec=global_vec)


# ---------------------------------------------------------------------------
# DiT Velocity-Field Predictor
# ---------------------------------------------------------------------------


class ConditionalDiTVelocityPredictor(VelocityFieldPredictor):
    """DiT-style Transformer velocity predictor with cross-attention conditioning.

    Implements the :class:`VelocityFieldPredictor` interface using a Diffusion
    Transformer (DiT) backbone. Input data is tokenized, modulated by time and
    condition embeddings, processed through cross-attention DiT blocks, and
    detokenized to produce the predicted velocity field.

    Attributes
    ----------
    data_dimension : int
        Dimension of the data space (input/output).
    context_dimension : int or None
        Dimension of the conditioning context, or None for unconditional.
    time_embed : FourierTimeEmbedding
        Sinusoidal time embedding module.
    tokenizer : DataTokenizer
        Converts flat data vectors to token sequences.
    condition_encoder : ContinuousConditionEncoder
        Encodes context into tokens and global vector (only if has_context).
    backbone : ConditionalDiTBackbone
        Stack of conditional DiT blocks.
    detokenizer : DataDetokenizer
        Converts token sequences back to flat data vectors.
    has_context : bool
        Whether context conditioning is enabled.
    """

    def __init__(
        self,
        data_dimension: int,
        context_dimension: int | None = None,
        num_data_tokens: int = 16,
        num_condition_tokens: int = 16,
        d_model: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        bias: bool = False,
        **kwargs,
    ) -> None:
        """Initialize ConditionalDiTVelocityPredictor.

        Parameters
        ----------
        data_dimension : int
            Dimension of data space (input/output). Must be positive.
        context_dimension : int, optional
            Dimension of context for conditional generation. None = unconditional.
        num_data_tokens : int, optional
            Number of tokens the input vector is split into. Default: 16.
        num_condition_tokens : int, optional
            Number of condition tokens for cross-attention. Default: 16.
        d_model : int, optional
            Transformer hidden dimension. Default: 256.
        num_layers : int, optional
            Number of transformer layers. Default: 6.
        num_heads : int, optional
            Number of attention heads. Default: 8.
        mlp_ratio : int, optional
            MLP hidden dim = mlp_ratio * d_model. Default: 4.
        dropout : float, optional
            Dropout rate inside transformer blocks. Default: 0.1.
        bias : bool, optional
            Whether to use bias in linear layers. Default: False.
        **kwargs
            Additional keyword arguments (ignored).

        Raises
        ------
        AssertionError
            If context_dimension is not None when has_context is True.
        """
        super().__init__()

        self.data_dimension = data_dimension
        self.context_dimension = context_dimension

        self.time_embed = FourierTimeEmbedding(d_model, num_fourier=256)
        self.tokenizer = DataTokenizer(data_dimension, num_data_tokens, d_model)

        self.has_context = context_dimension is not None
        if self.has_context:
            assert context_dimension is not None
            self.condition_encoder = ContinuousConditionEncoder(
                context_dimension, d_model, num_condition_tokens
            )

        self.backbone = ConditionalDiTBackbone(
            dim=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            bias=bias,
            dropout=dropout,
        )

        self.detokenizer = DataDetokenizer(num_data_tokens, d_model, data_dimension)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize linear and embedding weights with Xavier and normal init."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(
        self,
        time: Tensor,
        noisy_data: Tensor,
        context: Tensor | None = None,
        context_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict velocity field at given time and data points.

        Implements the velocity field v(x, t) prediction for flow matching,
        following the interface defined in :class:`VelocityFieldPredictor`.

        Parameters
        ----------
        time : Tensor
            Continuous time in [0, 1]. Shape: (B,) or (B, 1).
        noisy_data : Tensor
            Data points at time t. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning context. Shape: (B, context_dim).
        context_mask : Tensor, optional
            Boolean mask for classifier-free guidance. Shape: (B,).
            True = use context (conditional), False = ignore context (unconditional).
            None = no masking, identical to existing behavior.

        Returns
        -------
        Tensor
            Predicted velocity. Shape: (B, data_dim).

        Raises
        ------
        AssertionError
            If noisy_data last dimension does not match data_dimension.
        """
        assert noisy_data.shape[-1] == self.data_dimension, (
            f"Input data dimension mismatch: {noisy_data.shape[-1]} != {self.data_dimension}"
        )

        B = noisy_data.size(0)

        t_continuous = time.to(dtype=torch.promote_types(time.dtype, torch.float32))
        if t_continuous.ndim == 2:
            t_continuous = t_continuous.squeeze(-1)  # (B, 1) -> (B,)
        t_continuous = t_continuous.clamp(0.0, 1.0)

        tokens = self.tokenizer(
            noisy_data.to(dtype=next(self.tokenizer.parameters()).dtype)
        )  # (B, data_dim) -> (B, N, d_model)
        t_embed = self.time_embed(t_continuous)  # (B,) -> (B, d_model)

        if self.has_context and context is not None:
            cond_out = self.condition_encoder(context)
            cond_tokens = cond_out.tokens  # (B, M, d_model)
            cond_global = cond_out.global_vec  # (B, d_model)

            # Apply context_mask: zero out conditional signals for masked samples
            if context_mask is not None:
                m = context_mask.unsqueeze(-1).to(dtype=cond_tokens.dtype)  # (B, 1)
                cond_tokens = cond_tokens * m.unsqueeze(1)  # (B, M, d_model)
                cond_global = cond_global * m  # (B, d_model)

            modulation = t_embed + cond_global  # (B, d_model)
        else:
            cond_tokens = tokens.new_zeros((B, 1, tokens.size(-1)))
            modulation = t_embed  # (B, d_model)

        h = self.backbone(tokens, cond_tokens, modulation)  # (B, N, d_model)
        predicted_velocity = self.detokenizer(h)  # (B, N, d_model) -> (B, data_dim)

        return predicted_velocity
