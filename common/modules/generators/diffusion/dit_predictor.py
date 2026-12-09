"""Conditional DiT (Diffusion Transformer) noise predictor.

Self-contained implementation: all sub-modules (time embedding, tokenizer,
condition encoder, transformer backbone) are defined here so that this file
has **zero** dependence on the legacy ``conditional_diffusion`` package.

Design
------
noisy_data [B, D] -> DataTokenizer -> tokens [B, N, d_model]
timesteps [B] -> normalize to [0,1] -> FourierTimeEmbedding -> t_embed [B, d_model]
context [B, C] -> ContinuousConditionEncoder -> cond_tokens + cond_global
tokens + cond_tokens + (t_embed + cond_global) -> ConditionalDiTBackbone -> [B, N, d_model]
-> DataDetokenizer -> predicted_noise [B, D]
"""

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .mlp_predictor import NoisePredictor

# ---------------------------------------------------------------------------
# DiT Noise Predictor Config
# ---------------------------------------------------------------------------


@dataclass
class DitNoisePredictorConfig:
    """Configuration for :class:`ConditionalDiTNoisePredictor`.

    Attributes
    ----------
    num_data_tokens : int
        Number of tokens the data vector is split into, default=16
    num_condition_tokens : int
        Number of condition tokens for cross-attention, default=16
    d_model : int
        Transformer hidden dimension, default=256
    num_layers : int
        Number of transformer layers, default=6
    num_heads : int
        Number of attention heads, default=8
    mlp_ratio : int
        MLP hidden dimension multiplier (hidden = mlp_ratio * d_model), default=4
    dropout : float
        Dropout rate inside transformer blocks, default=0.1
    bias : bool
        Whether to use bias in linear layers, default=False
    num_timesteps : int
        Total diffusion timesteps for discrete-to-continuous time mapping, default=1000
    """

    num_data_tokens: int = 16
    num_condition_tokens: int = 16
    d_model: int = 256
    num_layers: int = 6
    num_heads: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.1
    bias: bool = False
    num_timesteps: int = 1000


# ---------------------------------------------------------------------------
# Lightweight data container (replaces conditional_diffusion.types.ConditionTokens)
# ---------------------------------------------------------------------------


@dataclass
class ConditionTokens:
    """Processed condition representation for cross-attention modulation.

    Attributes
    ----------
    tokens : Tensor
        Condition token sequence for cross-attention, shape=(B, N_cond, D)
    global_vec : Tensor
        Global condition vector for adaptive modulation, shape=(B, D)
    """

    tokens: Tensor
    global_vec: Tensor


# ---------------------------------------------------------------------------
# Building blocks (replaces conditional_diffusion.model.blocks)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization for stable training.

    Attributes
    ----------
    eps : float
        Small constant for numerical stability, default=1e-6
    weight : nn.Parameter
        Learnable scale parameter, shape=(dim,)

    Examples
    --------
    >>> norm = RMSNorm(256)
    >>> x = torch.randn(2, 10, 256)
    >>> out = norm(x)
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Initialize RMSNorm.

        Parameters
        ----------
        dim : int
            Normalized dimension. Must be positive.
        eps : float, optional
            Epsilon for numerical stability. Default: 1e-6.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        """Apply root-mean-square normalization along the last dimension.

        Parameters
        ----------
        x : Tensor
            Input tensor. Shape: (..., D).

        Returns
        -------
        Tensor
            Normalized output. Shape: (..., D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        norm = x.norm(2, dim=-1, keepdim=True) * (x.size(-1) ** -0.5)
        return self.weight * x / (norm + self.eps)


class SwiGLU(nn.Module):
    """Swish-gated linear unit activation with residual-style projection.

    Computes ``Swish(x1) * x2`` where ``(x1, x2)`` are halves of a single
    linear projection, followed by a linear projection back to ``dim``.

    Attributes
    ----------
    w12 : nn.Linear
        Combined gate-and-value projection, shape: (dim, hidden_dim * 2)
    w3 : nn.Linear
        Output projection, shape: (hidden_dim, dim)

    Examples
    --------
    >>> glu = SwiGLU(256, 1024)
    >>> x = torch.randn(2, 256)
    >>> out = glu(x)
    """

    def __init__(self, dim: int, hidden_dim: int, bias: bool = False) -> None:
        """Initialize SwiGLU.

        Parameters
        ----------
        dim : int
            Input and output dimension. Must be positive.
        hidden_dim : int
            Intermediate (gate) dimension. Must be positive.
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
        """Apply SwiGLU activation.

        Parameters
        ----------
        x : Tensor
            Input tensor. Shape: (..., dim).

        Returns
        -------
        Tensor
            Output tensor. Shape: (..., dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)  # (..., hidden_dim) each
        return self.w3(F.silu(x1) * x2)  # (..., dim)


class AdaLNZero(nn.Module):
    """Adaptive layer-norm with zero-initialized modulation parameters.

    Produces shift, scale, and gate vectors from a condition embedding,
    all zero-initialized so the transformer starts as an identity at
    training onset.

    Attributes
    ----------
    num_outputs : int
        Number of modulation parameter groups (shift, scale, gate per sub-layer).
    proj : nn.Sequential
        SiLU + linear projection from condition space to modulation parameters.

    Examples
    --------
    >>> ada = AdaLNZero(256, 256, num_outputs=6)
    >>> cond = torch.randn(2, 256)
    >>> params = ada(cond)  # list of 6 tensors, each shape (2, 256)
    """

    def __init__(self, dim: int, cond_dim: int, num_outputs: int = 6) -> None:
        """Initialize AdaLNZero modulation layer.

        Parameters
        ----------
        dim : int
            Model hidden dimension. Must be positive.
        cond_dim : int
            Condition embedding dimension. Must be positive.
        num_outputs : int, optional
            Number of modulation parameter groups. Default: 6.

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
        """Produce modulation parameters from condition embedding.

        Parameters
        ----------
        cond : Tensor
            Condition embedding. Shape: (B, cond_dim).

        Returns
        -------
        list of Tensor
            Modulation parameters (shift, scale, gate groups). Each tensor
            has shape (B, dim). Length equals ``num_outputs``.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        params = self.proj(cond).chunk(self.num_outputs, dim=-1)  # (B, dim) each
        return list(params)


class SelfAttention(nn.Module):
    """Multi-head self-attention with optional dropout.

    Attributes
    ----------
    num_heads : int
        Number of attention heads.
    head_dim : int
        Dimension per head (``dim // num_heads``).
    scale : float
        Inverse sqrt of ``head_dim`` for scaled dot-product.
    qkv : nn.Linear
        Combined query-key-value projection.
    proj : nn.Linear
        Output projection after attention.
    dropout : nn.Dropout
        Dropout layer on attention weights.

    Examples
    --------
    >>> attn = SelfAttention(256, 8)
    >>> x = torch.randn(2, 10, 256)
    >>> out = attn(x)
    """

    def __init__(
        self, dim: int, num_heads: int, bias: bool = False, dropout: float = 0.0
    ) -> None:
        """Initialize multi-head self-attention.

        Parameters
        ----------
        dim : int
            Input and output dimension. Must be divisible by ``num_heads``.
        num_heads : int
            Number of attention heads. Must satisfy ``dim % num_heads == 0``.
        bias : bool, optional
            Whether to use bias in projections. Default: False.
        dropout : float, optional
            Dropout rate on attention weights. Default: 0.0.

        Raises
        ------
        AssertionError
            If ``dim`` is not divisible by ``num_heads``.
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
        """Compute multi-head self-attention.

        Parameters
        ----------
        x : Tensor
            Input sequence. Shape: (B, N, dim).
        mask : Tensor, optional
            Attention mask where 0 = masked. Shape: (B, N, N) or None.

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
        # (B, N, dim) -> (B, N, 3*H*D) -> (3, B, H, N, D_head)
        q, k, v = qkv[0], qkv[1], qkv[2]  # Each (B, H, N, D_head)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = (
            (attn @ v).transpose(1, 2).reshape(B, N, C)
        )  # (B, H, N, D_head) -> (B, N, dim)
        return self.proj(out)


class CrossAttention(nn.Module):
    """Multi-head cross-attention between query and condition sequences.

    Attributes
    ----------
    num_heads : int
        Number of attention heads.
    head_dim : int
        Dimension per head (``dim // num_heads``).
    scale : float
        Inverse sqrt of ``head_dim`` for scaled dot-product.
    q_proj : nn.Linear
        Query projection.
    kv_proj : nn.Linear
        Combined key-value projection from condition.
    proj : nn.Linear
        Output projection after attention.
    dropout : nn.Dropout
        Dropout layer on attention weights.

    Examples
    --------
    >>> cross = CrossAttention(256, 8)
    >>> x = torch.randn(2, 10, 256)
    >>> cond = torch.randn(2, 4, 256)
    >>> out = cross(x, cond)
    """

    def __init__(
        self, dim: int, num_heads: int, bias: bool = False, dropout: float = 0.0
    ) -> None:
        """Initialize multi-head cross-attention.

        Parameters
        ----------
        dim : int
            Input and output dimension. Must be divisible by ``num_heads``.
        num_heads : int
            Number of attention heads. Must satisfy ``dim % num_heads == 0``.
        bias : bool, optional
            Whether to use bias in projections. Default: False.
        dropout : float, optional
            Dropout rate on attention weights. Default: 0.0.

        Raises
        ------
        AssertionError
            If ``dim`` is not divisible by ``num_heads``.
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
        """Compute multi-head cross-attention against condition tokens.

        Parameters
        ----------
        x : Tensor
            Query sequence. Shape: (B, N, dim).
        cond : Tensor
            Condition key-value sequence. Shape: (B, M, dim).
        mask : Tensor, optional
            Attention mask where 0 = masked. Shape: (B, N, M) or None.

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
        _, M, _ = cond.shape
        q = (
            self.q_proj(x)
            .reshape(B, N, self.num_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        # (B, N, dim) -> (B, H, N, D_head)
        kv = (
            self.kv_proj(cond)
            .reshape(B, M, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        # (B, M, dim) -> (2, B, H, M, D_head)
        k, v = kv[0], kv[1]  # Each (B, H, M, D_head)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, M)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = (
            (attn @ v).transpose(1, 2).reshape(B, N, C)
        )  # (B, H, N, D_head) -> (B, N, dim)
        return self.proj(out)


class ConditionalDiTBlock(nn.Module):
    """Transformer block with self-attention, cross-attention, and AdaLN-Zero conditioning.

    Each sub-layer (self-attention, cross-attention, MLP) receives per-sample
    shift/scale/gate modulation from a condition vector, initialized to zero
    so the block behaves as identity at the start of training.

    Attributes
    ----------
    norm1 : RMSNorm
        Pre-norm for self-attention.
    attn : SelfAttention
        Multi-head self-attention layer.
    norm2 : RMSNorm
        Pre-norm for cross-attention.
    cross_attn : CrossAttention
        Multi-head cross-attention layer.
    norm3 : RMSNorm
        Pre-norm for MLP.
    mlp : SwiGLU
        SwiGLU feed-forward network.
    adaLN : AdaLNZero
        Adaptive layer-norm producing 9 modulation parameters.

    Examples
    --------
    >>> block = ConditionalDiTBlock(256, 8, mlp_ratio=4, cond_dim=256)
    >>> x = torch.randn(2, 10, 256)
    >>> cond_tokens = torch.randn(2, 4, 256)
    >>> cond_vec = torch.randn(2, 256)
    >>> out = block(x, cond_tokens, cond_vec)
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
        """Initialize conditional DiT block.

        Parameters
        ----------
        dim : int
            Model hidden dimension. Must be positive and divisible by ``num_heads``.
        num_heads : int
            Number of attention heads.
        mlp_ratio : int, optional
            MLP hidden dim multiplier. Default: 4.
        cond_dim : int, optional
            Condition embedding dimension. Default: 1024.
        bias : bool, optional
            Whether to use bias in projections. Default: False.
        dropout : float, optional
            Dropout rate. Default: 0.0.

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
        """Apply self-attention, cross-attention, and MLP with AdaLN-Zero modulation.

        Parameters
        ----------
        x : Tensor
            Input token sequence. Shape: (B, N, dim).
        cond_tokens : Tensor
            Condition tokens for cross-attention. Shape: (B, M, dim).
        cond_vec : Tensor
            Global condition vector for AdaLN modulation. Shape: (B, dim).
        cross_mask : Tensor, optional
            Attention mask for cross-attention. Shape: (B, N, M) or None.

        Returns
        -------
        Tensor
            Transformed token sequence. Shape: (B, N, dim).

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
        # Each modulation parameter: (B, dim), unsqueezed to (B, 1, dim) for broadcast

        h = self.norm1(x)
        h = h * (1 + scale_sa.unsqueeze(1)) + shift_sa.unsqueeze(1)  # (B, N, dim)
        x = x + gate_sa.unsqueeze(1) * self.attn(h)

        h = self.norm2(x)
        h = h * (1 + scale_ca.unsqueeze(1)) + shift_ca.unsqueeze(1)  # (B, N, dim)
        x = x + gate_ca.unsqueeze(1) * self.cross_attn(
            h, cond_tokens, mask=cross_mask
        )

        h = self.norm3(x)
        h = h * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)  # (B, N, dim)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)

        return x


class ConditionalDiTBackbone(nn.Module):
    """Stack of :class:`ConditionalDiTBlock` layers with final normalization.

    Attributes
    ----------
    blocks : nn.ModuleList
        Sequence of conditional DiT blocks.
    final_norm : RMSNorm
        Final RMS normalization layer.

    Examples
    --------
    >>> backbone = ConditionalDiTBackbone(256, 6, 8, 4, False, 0.1)
    >>> x = torch.randn(2, 10, 256)
    >>> cond_tokens = torch.randn(2, 4, 256)
    >>> cond_vec = torch.randn(2, 256)
    >>> out = backbone(x, cond_tokens, cond_vec)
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
        """Initialize conditional DiT backbone.

        Parameters
        ----------
        dim : int
            Model hidden dimension. Must be positive.
        num_layers : int
            Number of transformer blocks. Must be positive.
        num_heads : int
            Number of attention heads per block.
        mlp_ratio : int
            MLP hidden dimension multiplier.
        bias : bool
            Whether to use bias in projections.
        dropout : float
            Dropout rate inside each block.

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
        """Pass tokens through all transformer blocks with final normalization.

        Parameters
        ----------
        x : Tensor
            Input token sequence. Shape: (B, N, dim).
        cond_tokens : Tensor
            Condition tokens for cross-attention. Shape: (B, M, dim).
        cond_vec : Tensor
            Global condition vector for AdaLN modulation. Shape: (B, dim).
        cross_mask : Tensor, optional
            Attention mask for cross-attention. Shape: (B, N, M) or None.

        Returns
        -------
        Tensor
            Normalized output tokens. Shape: (B, N, dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        for block in self.blocks:
            x = block(x, cond_tokens, cond_vec, cross_mask=cross_mask)
        return self.final_norm(x)


# ---------------------------------------------------------------------------
# Time embedding (replaces conditional_diffusions.model.time_embedding)
# ---------------------------------------------------------------------------


class FourierTimeEmbedding(nn.Module):
    """Sinusoidal Fourier feature embedding followed by an MLP projection.

    Maps continuous timestep values in [0, 1] to a learned embedding vector
    via sinusoidal basis functions and a multi-layer perceptron.

    Attributes
    ----------
    num_fourier : int
        Number of Fourier basis frequencies.
    max_period : float
        Maximum period for frequency computation.
    freqs : Tensor
        Precomputed logarithmically-spaced frequencies, shape=(num_fourier // 2,).
    mlp : nn.Sequential
        SiLU-activated MLP projecting Fourier features to ``dim``.

    Examples
    --------
    >>> embed = FourierTimeEmbedding(256, num_fourier=256)
    >>> t = torch.rand(4)
    >>> out = embed(t)  # Shape: (4, 256)
    """

    def __init__(
        self, dim: int, num_fourier: int = 256, max_period: float = 10000.0
    ) -> None:
        """Initialize Fourier time embedding.

        Parameters
        ----------
        dim : int
            Output embedding dimension. Must be even.
        num_fourier : int, optional
            Number of Fourier basis features (sin + cos). Default: 256.
        max_period : float, optional
            Maximum period for frequency spectrum. Default: 10000.0.

        Raises
        ------
        AssertionError
            If ``dim`` is not even.
        """
        super().__init__()
        assert dim % 2 == 0
        self.num_fourier = num_fourier
        self.max_period = max_period
        half = num_fourier // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half
        )
        self.register_buffer("freqs", freqs)  # (num_fourier // 2,)
        self.mlp = nn.Sequential(
            nn.Linear(num_fourier, dim, bias=False),
            nn.SiLU(),
            nn.Linear(dim, dim, bias=False),
            nn.SiLU(),
            nn.Linear(dim, dim, bias=False),
        )

    def forward(self, t: Tensor) -> Tensor:
        """Compute Fourier time embedding for continuous timestep values.

        Parameters
        ----------
        t : Tensor
            Continuous timestep values in [0, 1]. Shape: (B,) or (B, 1).

        Returns
        -------
        Tensor
            Time embedding vectors. Shape: (B, dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        t_val = torch.unsqueeze(t, -1) if t.ndim == 1 else t  # (B,) -> (B, 1)
        freqs = cast(Tensor, self.freqs)  # (num_fourier // 2,)
        args = (
            2 * math.pi * t_val.to(dtype=torch.float32) * torch.unsqueeze(freqs, 0)
        )  # (B, half)
        feat = torch.cat(
            [torch.sin(args), torch.cos(args)], dim=-1
        )  # (B, num_fourier)
        return self.mlp(feat)  # (B, dim)


# ---------------------------------------------------------------------------
# Data tokenizer / detokenizer (replaces conditional_diffusion.model.tokenizer)
# ---------------------------------------------------------------------------


class DataTokenizer(nn.Module):
    """Project a flat data vector into a sequence of tokens with learned positions.

    Attributes
    ----------
    num_tokens : int
        Number of output tokens.
    d_model : int
        Hidden dimension per token.
    proj : nn.Linear
        Linear projection from data dimension to ``num_tokens * d_model``.
    pos_embed : nn.Parameter
        Learnable positional embedding, shape=(1, num_tokens, d_model).

    Examples
    --------
    >>> tok = DataTokenizer(128, num_tokens=16, d_model=256)
    >>> x = torch.randn(2, 128)
    >>> tokens = tok(x)  # Shape: (2, 16, 256)
    """

    def __init__(self, data_dim: int, num_tokens: int, d_model: int) -> None:
        """Initialize data tokenizer.

        Parameters
        ----------
        data_dim : int
            Dimension of the input data vector. Must be positive.
        num_tokens : int
            Number of output tokens. Must be positive.
        d_model : int
            Hidden dimension per token. Must be positive.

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
        """Tokenize input data vector into a token sequence.

        Parameters
        ----------
        x : Tensor
            Input data vector. Shape: (B, data_dim).

        Returns
        -------
        Tensor
            Token sequence with positional embedding. Shape: (B, num_tokens, d_model).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        h = self.proj(x).view(
            x.size(0), self.num_tokens, self.d_model
        )  # (B, data_dim) -> (B, N, d_model)
        return h + self.pos_embed  # (B, N, d_model)


class DataDetokenizer(nn.Module):
    """Flatten a token sequence and project back to a flat data vector.

    Attributes
    ----------
    proj : nn.Linear
        Linear projection from ``num_tokens * d_model`` to data dimension.

    Examples
    --------
    >>> detok = DataDetokenizer(num_tokens=16, d_model=256, data_dim=128)
    >>> tokens = torch.randn(2, 16, 256)
    >>> out = detok(tokens)  # Shape: (2, 128)
    """

    def __init__(self, num_tokens: int, d_model: int, data_dim: int) -> None:
        """Initialize data detokenizer.

        Parameters
        ----------
        num_tokens : int
            Number of input tokens. Must be positive.
        d_model : int
            Hidden dimension per token. Must be positive.
        data_dim : int
            Output data dimension. Must be positive.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.proj = nn.Linear(num_tokens * d_model, data_dim, bias=False)

    def forward(self, tokens: Tensor) -> Tensor:
        """Detokenize a token sequence back to a flat data vector.

        Parameters
        ----------
        tokens : Tensor
            Input token sequence. Shape: (B, num_tokens, d_model).

        Returns
        -------
        Tensor
            Output data vector. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return self.proj(
            tokens.view(tokens.size(0), -1)
        )  # (B, N, d_model) -> (B, N*d_model) -> (B, data_dim)


# ---------------------------------------------------------------------------
# Condition encoder (replaces conditional_diffusion.condition.encoders)
# ---------------------------------------------------------------------------


class ContinuousConditionEncoder(nn.Module):
    """Encode a continuous context vector into cross-attention tokens and a global vector.

    Projects the context into ``d_model`` space, then splits into a token
    sequence for cross-attention and a global vector for AdaLN modulation.

    Attributes
    ----------
    proj : nn.Linear
        Initial projection from context dimension to ``d_model``.
    to_tokens : nn.Sequential
        Projects and reshapes to condition token sequence.
    to_global : nn.Sequential
        Projects to a single global condition vector.

    Examples
    --------
    >>> enc = ContinuousConditionEncoder(64, 256, num_condition_tokens=16)
    >>> ctx = torch.randn(2, 64)
    >>> out = enc(ctx)
    >>> out.tokens.shape   # (2, 16, 256)
    >>> out.global_vec.shape  # (2, 256)
    """

    def __init__(self, in_dim: int, d_model: int, num_condition_tokens: int) -> None:
        """Initialize continuous condition encoder.

        Parameters
        ----------
        in_dim : int
            Input context dimension. Must be positive.
        d_model : int
            Output embedding dimension. Must be positive.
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
        """Encode context into cross-attention tokens and global vector.

        Parameters
        ----------
        x : Tensor
            Input context vector. Shape: (B, in_dim).

        Returns
        -------
        ConditionTokens
            Named tuple with ``tokens`` of shape (B, num_condition_tokens, d_model)
            and ``global_vec`` of shape (B, d_model).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        h = self.proj(x)  # (B, in_dim) -> (B, d_model)
        tokens = self.to_tokens(h).view(
            x.size(0), -1, h.size(-1)
        )  # (B, d_model) -> (B, N_cond, d_model)
        global_vec = self.to_global(h)  # (B, d_model) -> (B, d_model)
        return ConditionTokens(tokens=tokens, global_vec=global_vec)


# ---------------------------------------------------------------------------
# Main predictor
# ---------------------------------------------------------------------------


class ConditionalDiTNoisePredictor(NoisePredictor):
    """DiT-style Transformer noise predictor with cross-attention conditioning.

    Converts noisy data into a token sequence, injects timestep and context
    information via Fourier embeddings and adaptive layer-norm modulation,
    processes tokens through a stack of conditional transformer blocks, and
    projects back to predict the noise component.

    Extended from :class:`NoisePredictor` to provide a concrete DiT
    implementation for diffusion denoising.

    Attributes
    ----------
    data_dimension : int
        Dimension of data space (input/output).
    context_dimension : int or None
        Dimension of context for conditional generation. None = unconditional.
    num_timesteps : int
        Total diffusion timesteps for discrete-to-continuous time mapping.
    has_context : bool
        Whether context conditioning is enabled.
    time_embed : FourierTimeEmbedding
        Fourier time embedding module.
    tokenizer : DataTokenizer
        Data-to-token projection module.
    condition_encoder : ContinuousConditionEncoder
        Context encoder (only present when ``context_dimension`` is not None).
    backbone : ConditionalDiTBackbone
        Transformer backbone stack.
    detokenizer : DataDetokenizer
        Token-to-data projection module.

    Examples
    --------
    >>> predictor = ConditionalDiTNoisePredictor(128, context_dimension=64)
    >>> t = torch.randint(0, 1000, (4,))
    >>> noisy = torch.randn(4, 128)
    >>> ctx = torch.randn(4, 64)
    >>> noise_pred = predictor(t, noisy, ctx)  # Shape: (4, 128)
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
        num_timesteps: int = 1000,
        **kwargs,
    ) -> None:
        """Initialize ConditionalDiTNoisePredictor.

        Parameters
        ----------
        data_dimension : int
            Dimension of data space. Must be positive.
        context_dimension : int, optional
            Dimension of context for conditional generation. Default: None.
        num_data_tokens : int, optional
            Number of tokens to split input data into. Default: 16.
        num_condition_tokens : int, optional
            Number of condition tokens for cross-attention. Default: 16.
        d_model : int, optional
            Transformer hidden dimension. Default: 256.
        num_layers : int, optional
            Number of transformer layers. Default: 6.
        num_heads : int, optional
            Number of attention heads. Default: 8.
        mlp_ratio : int, optional
            MLP hidden dim multiplier. Default: 4.
        dropout : float, optional
            Dropout rate inside transformer blocks. Default: 0.1.
        bias : bool, optional
            Whether to use bias in linear layers. Default: False.
        num_timesteps : int, optional
            Total diffusion timesteps. Default: 1000.
        **kwargs : dict
            Additional keyword arguments (ignored, for compatibility).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.data_dimension = data_dimension
        self.context_dimension = context_dimension
        self.num_timesteps = num_timesteps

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
        """Initialize linear weights with Xavier uniform and zero biases."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(
        self,
        timesteps: Tensor,
        noisy_data: Tensor,
        context: Tensor | None = None,
        context_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict noise given timesteps, noisy data, and optional context.

        Parameters
        ----------
        timesteps : Tensor
            Timestep indices. Shape: (B,).
        noisy_data : Tensor
            Noisy input data. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning context. Shape: (B, context_dim).
        context_mask : Tensor, optional
            Boolean mask for classifier-free guidance. Shape: (B,).
            True = use context (conditional), False = ignore context (unconditional).
            None = no masking, identical to existing behavior.

        Returns
        -------
        Tensor
            Predicted noise. Shape: (B, data_dim).

        Raises
        ------
        AssertionError
            If ``noisy_data`` last dimension does not match ``data_dimension``.
        """
        assert noisy_data.shape[-1] == self.data_dimension, (
            f"Input data dimension mismatch: {noisy_data.shape[-1]} != {self.data_dimension}"
        )

        B = noisy_data.size(0)
        device = noisy_data.device
        dtype = noisy_data.dtype

        # Map discrete timestep indices to continuous [0, 1] range
        t_continuous = timesteps.float() / max(self.num_timesteps - 1, 1)  # (B,)
        t_continuous = t_continuous.clamp(0.0, 1.0)  # (B,)

        tokens = self.tokenizer(noisy_data)  # (B, data_dim) -> (B, N, d_model)
        t_embed = self.time_embed(t_continuous)  # (B,) -> (B, d_model)

        if self.has_context and context is not None:
            cond_out = self.condition_encoder(context)  # (B, C) -> ConditionTokens
            cond_tokens = cond_out.tokens  # (B, N_cond, d_model)
            cond_global = cond_out.global_vec  # (B, d_model)

            # Apply context_mask: zero out conditional signals for masked samples
            if context_mask is not None:
                m = context_mask.unsqueeze(-1).to(dtype=cond_tokens.dtype)  # (B, 1)
                cond_tokens = cond_tokens * m.unsqueeze(1)  # (B, N_cond, d_model)
                cond_global = cond_global * m  # (B, d_model)

            modulation = t_embed + cond_global  # (B, d_model)
        else:
            cond_tokens = torch.zeros(
                B, 1, tokens.size(-1), device=device, dtype=dtype
            )  # (B, 1, d_model)
            modulation = t_embed  # (B, d_model)

        h = self.backbone(tokens, cond_tokens, modulation)  # (B, N, d_model)
        predicted_noise = self.detokenizer(h)  # (B, N, d_model) -> (B, data_dim)

        return predicted_noise
