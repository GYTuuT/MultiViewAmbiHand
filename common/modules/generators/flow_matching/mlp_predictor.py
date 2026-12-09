"""Residual MLP velocity field predictor for Flow Matching.

Also contains the ``VelocityFieldPredictor`` abstract base class, shared type
aliases, and a convenience config dataclass.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

# =============================================================================
# Type Aliases
# =============================================================================

ActivationFunc = type[nn.Module]
NormalizationFunc = type[nn.Module]


# =============================================================================
# Velocity Field Predictor Base Class
# =============================================================================


class VelocityFieldPredictor(nn.Module, ABC):
    """Abstract base class for velocity field prediction models.

    The velocity field v(x, t) defines the instantaneous direction and magnitude
    of the flow at each point x and time t. This is the core learnable component
    of flow matching.

    Subclasses must implement :meth:`forward` to produce a velocity prediction
    given time, noisy data, and optional context.
    """

    @abstractmethod
    def forward(
        self,
        time: Tensor,
        noisy_data: Tensor,
        context: Tensor | None = None,
        context_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict the velocity field at given time and data points.

        Parameters
        ----------
        time : Tensor
            Continuous time values in [0, 1]. Shape: (B) or (B, 1).
        noisy_data : Tensor
            Data points sampled at time *t*. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning information (e.g., image features). Shape: (B, context_dim).
        context_mask : Tensor, optional
            Boolean mask for classifier-free guidance. Shape: (B,).
            True = use context (conditional), False = ignore context (unconditional).
            None = no masking, identical to existing behavior.

        Returns
        -------
        Tensor
            Predicted velocity field. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions (abstract).
        """
        ...


# =============================================================================
# MLP Predictor Config
# =============================================================================


@dataclass
class MLPVelocityPredictorConfig:
    """Configuration for :class:`ResidualMLPVelocityPredictor`.

    Attributes
    ----------
    hidden_dimension : int
        Hidden layer dimension in residual blocks.
    embedding_dimension : int
        Dimension of time/context embeddings.
    num_layers : int
        Number of residual MLP blocks.
    time_embed_dim : int
        Dimension of sinusoidal time embedding (before MLP projection).
    sinusoidal_time_scale : float
        Scale factor applied to continuous time before computing sinusoidal embeddings.
    sinusoidal_freq_base : float
        Base frequency for sinusoidal positional embeddings.
    activation : Type[nn.Module]
        Activation function class.
    norm_layer : Type[nn.Module]
        Normalization layer class.
    dropout : float
        Dropout rate.
    """

    hidden_dimension: int = 384
    embedding_dimension: int = 256
    num_layers: int = 4
    time_embed_dim: int = 192
    sinusoidal_time_scale: float = 1000.0
    sinusoidal_freq_base: float = 10000.0
    activation: ActivationFunc = nn.SiLU
    norm_layer: NormalizationFunc = nn.LayerNorm
    dropout: float = 0.0


class ResidualMLPBlock(nn.Module):
    """Residual MLP block with adaptive time and context modulation.

    Applies three linear projections with normalisation, activation, and
    element-wise scale modulation from time/context embeddings before adding
    the residual connection.

    Attributes
    ----------
    hidden_dimension : int
        Hidden layer dimension shared across all projections.
    has_context : bool
        Whether context conditioning is enabled.

    Notes
    -----
    Architecture::

        Input -> Linear -> Norm -> Act(×time_scale) ->
             -> Linear -> Norm -> Act(×context_scale) ->
             -> Linear -> Norm -> (+Residual) -> Act -> Output
    """

    def __init__(
        self,
        hidden_dimension: int,
        time_embedding_dimension: int,
        context_embedding_dimension: int | None = None,
        activation: ActivationFunc = nn.SiLU,
        norm_layer: NormalizationFunc = nn.LayerNorm,
        dropout: float = 0.0,
    ) -> None:
        """Initialize ResidualMLPBlock.

        Parameters
        ----------
        hidden_dimension : int
            Hidden layer dimension shared across projections.
        time_embedding_dimension : int
            Dimension of the time embedding vector used for adaptive scaling.
        context_embedding_dimension : int, optional
            Dimension of the context embedding vector. When ``None``, context
            modulation is disabled. Default: None.
        activation : Type[nn.Module], optional
            Activation function class. Default: nn.SiLU.
        norm_layer : Type[nn.Module], optional
            Normalisation layer class. Default: nn.LayerNorm.
        dropout : float, optional
            Dropout rate applied after each activation. Default: 0.0.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.hidden_dimension = hidden_dimension
        self.has_context = context_embedding_dimension is not None

        # ─── Main Transformation Layers ───
        self.input_layer = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.hidden_layer = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.output_layer = nn.Linear(hidden_dimension, hidden_dimension, bias=False)

        # ─── Normalization Layers ───
        self.input_norm = norm_layer(hidden_dimension)
        self.hidden_norm = norm_layer(hidden_dimension)
        self.output_norm = norm_layer(hidden_dimension)

        # ─── Activation & Dropout ───
        self.activation = activation()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # ─── Time Modulation ───
        self.time_projection = nn.Linear(
            time_embedding_dimension, hidden_dimension, bias=True
        )

        # ─── Context Modulation (optional) ───
        self.context_projection: nn.Linear | None = None
        if self.has_context:
            self.context_projection = nn.Linear(
                context_embedding_dimension,  # type: ignore[arg-type]
                hidden_dimension,
                bias=True,
            )

        # ─── Residual Connection ───
        self.residual_projection = nn.Linear(
            hidden_dimension, hidden_dimension, bias=False
        )

    def forward(
        self,
        hidden_states: Tensor,
        time_embedding: Tensor,
        context_embedding: Tensor | None = None,
        context_mask: Tensor | None = None,
    ) -> Tensor:
        """Forward pass with adaptive time and context modulation.

        Parameters
        ----------
        hidden_states : Tensor
            Input feature tensor. Shape: (B, hidden_dim).
        time_embedding : Tensor
            Time embedding vector. Shape: (B, time_embed_dim).
        context_embedding : Tensor, optional
            Context embedding vector. Shape: (B, context_embed_dim).
            Ignored when context conditioning is disabled.
        context_mask : Tensor, optional
            Boolean mask for classifier-free guidance. Shape: (B,).
            True = use context, False = ignore context (zeros out context_scale).
            None = no masking.

        Returns
        -------
        Tensor
            Output feature tensor. Shape: (B, hidden_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        # ─── Compute Modulation Scales ───
        time_scale: Tensor = self.time_projection(time_embedding)

        context_scale: Tensor | float = 0.0
        if (
            self.has_context
            and context_embedding is not None
            and self.context_projection is not None
        ):
            context_scale = self.context_projection(context_embedding)
            if context_mask is not None:
                context_scale = context_scale * context_mask.unsqueeze(-1).to(
                    dtype=time_scale.dtype
                )

        # ─── Residual Path ───
        residual = self.residual_projection(hidden_states)

        # ─── Main Path with Adaptive Modulation ───
        x = self.input_layer(hidden_states)
        x = self.input_norm(x)
        x = x * (1 + time_scale)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.hidden_layer(x)
        x = self.hidden_norm(x)
        x = x * (1 + context_scale)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.output_layer(x)
        x = self.output_norm(x)
        x = x + residual
        x = self.activation(x)

        return x


class ResidualMLPVelocityPredictor(VelocityFieldPredictor):
    """Residual MLP network for predicting velocity fields in flow matching.

    Takes continuous time values (unlike diffusion models that use discrete
    timesteps) and predicts the velocity field v(x, t) that transports samples
    from noise to data.

    Attributes
    ----------
    data_dimension : int
        Dimensionality of the target data space.
    context_dimension : int or None
        Dimensionality of optional context features. ``None`` disables context.
    embedding_dimension : int
        Dimension of time/context embeddings after projection.
    hidden_dimension : int
        Hidden layer dimension inside residual blocks.
    time_embed_dim : int
        Dimension of the raw sinusoidal time embedding.
    sinusoidal_time_scale : float
        Scale factor applied to time before sinusoidal encoding.
    sinusoidal_freq_base : float
        Base frequency for sinusoidal positional embeddings.
    """

    # Time embedding lookup table
    time_embeddings: Tensor

    def __init__(
        self,
        data_dimension: int,
        context_dimension: int | None = None,
        hidden_dimension: int = 384,
        embedding_dimension: int = 256,
        num_layers: int = 4,
        time_embed_dim: int = 192,
        sinusoidal_time_scale: float = 1000.0,
        sinusoidal_freq_base: float = 10000.0,
        activation: ActivationFunc = nn.SiLU,
        norm_layer: NormalizationFunc = nn.LayerNorm,
        dropout: float = 0.0,
        **kwargs,
    ) -> None:
        """Initialize ResidualMLPVelocityPredictor.

        Parameters
        ----------
        data_dimension : int
            Dimensionality of the data space (e.g., number of hand pose
            parameters). Must be positive.
        context_dimension : int, optional
            Dimensionality of conditioning context. When ``None``, context
            pathway is disabled entirely. Default: None.
        hidden_dimension : int, optional
            Hidden layer dimension used inside each residual block.
            Default: 384.
        embedding_dimension : int, optional
            Dimension of projected time/context embeddings fed into blocks.
            Default: 256.
        num_layers : int, optional
            Number of residual MLP blocks. Default: 4.
        time_embed_dim : int, optional
            Dimension of the raw sinusoidal time embedding before MLP
            projection. Default: 192.
        sinusoidal_time_scale : float, optional
            Multiplicative scale applied to time before sinusoidal encoding.
            Default: 1000.0.
        sinusoidal_freq_base : float, optional
            Base frequency for sinusoidal positional embeddings.
            Default: 10000.0.
        activation : Type[nn.Module], optional
            Activation function class instantiated inside each block.
            Default: nn.SiLU.
        norm_layer : Type[nn.Module], optional
            Normalisation layer class instantiated inside each block.
            Default: nn.LayerNorm.
        dropout : float, optional
            Dropout rate applied after each activation. Default: 0.0.
        **kwargs
            Ignored. Accepted for forward-compatibility with future config
            fields.

        Raises
        ------
        AssertionError
            If internal shape assertions fail during construction (unlikely).
        """
        super().__init__()

        # ─── Store Dimensions ───
        self.data_dimension = data_dimension
        self.context_dimension = context_dimension
        self.embedding_dimension = embedding_dimension
        self.hidden_dimension = hidden_dimension
        self.time_embed_dim = time_embed_dim
        self.sinusoidal_time_scale = sinusoidal_time_scale
        self.sinusoidal_freq_base = sinusoidal_freq_base

        # ─── Time Embedding MLP ───
        self.time_embedding_mlp = nn.Sequential(
            nn.Linear(self.time_embed_dim, embedding_dimension, bias=False),
            norm_layer(embedding_dimension),
            activation(),
        )

        # ─── Context Embedding MLP (optional) ───
        self.context_embedding_mlp: nn.Sequential | None = None
        if context_dimension is not None:
            self.context_embedding_mlp = nn.Sequential(
                nn.Linear(context_dimension, embedding_dimension, bias=False),
                norm_layer(embedding_dimension),
                activation(),
            )

        # ─── Input Projection ───
        self.input_projection = nn.Linear(
            data_dimension, hidden_dimension, bias=True
        )

        # ─── Residual Blocks ───
        context_embed_dim = (
            embedding_dimension if context_dimension is not None else None
        )
        self.residual_blocks = nn.ModuleList(
            [
                ResidualMLPBlock(
                    hidden_dimension=hidden_dimension,
                    time_embedding_dimension=embedding_dimension,
                    context_embedding_dimension=context_embed_dim,
                    activation=activation,
                    norm_layer=norm_layer,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # ─── Output Projection ───
        self.output_projection = nn.Linear(
            hidden_dimension, data_dimension, bias=False
        )

        # ─── Initialize Weights ───
        self._initialize_network_weights()

    def forward(
        self,
        time: Tensor,
        noisy_data: Tensor,
        context: Tensor | None = None,
        context_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict velocity field v(x, t) at given points and times.

        Extended from :class:`VelocityFieldPredictor` with a concrete
        residual-MLP implementation.

        Parameters
        ----------
        time : Tensor
            Continuous time in [0, 1]. Shape: (B) or (B, 1).
        noisy_data : Tensor
            Data points sampled at time *t*. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning information (e.g., image features). Shape: (B, context_dim).
        context_mask : Tensor, optional
            Boolean mask for classifier-free guidance. Shape: (B,).
            True = use context, False = ignore context. None = no masking.

        Returns
        -------
        Tensor
            Predicted velocity field. Shape: (B, data_dim).

        Raises
        ------
        AssertionError
            If ``noisy_data`` last dimension does not match
            ``data_dimension``.
        """
        assert noisy_data.shape[-1] == self.data_dimension, (
            f"Input data dimension mismatch: {noisy_data.shape[-1]} != {self.data_dimension}"
        )

        # ─── Ensure Time Has Correct Shape ───
        if time.dim() == 1:
            time = time.unsqueeze(-1)  # [B, 1]

        # ─── Time Embedding ───
        time_embedding = self._get_sinusoidal_time_embedding(
            time
        )  # [B, time_embed_dim]
        time_embedding = self.time_embedding_mlp(
            time_embedding.to(dtype=next(self.time_embedding_mlp.parameters()).dtype)
        )  # [B, embedding_dim]

        # ─── Context Embedding ───
        context_embedding: Tensor | None = None
        if self.context_dimension is not None and context is not None:
            assert self.context_embedding_mlp is not None
            context_embedding = self.context_embedding_mlp(context)

        # ─── Forward Through Network ───
        hidden_states = self.input_projection(
            noisy_data.to(dtype=self.input_projection.weight.dtype)
        )
        for block in self.residual_blocks:
            hidden_states = block(
                hidden_states, time_embedding, context_embedding, context_mask
            )
        velocity = self.output_projection(hidden_states)

        return velocity

    def _get_sinusoidal_time_embedding(self, time: Tensor) -> Tensor:
        """Encode (B, 1) times in at least float32 before learned projection.

        Float64 inputs retain float64. Promotion precedes scaling and frequency
        construction; promoting an already quantized input cannot restore it.
        """
        with torch.autocast(device_type=time.device.type, enabled=False):
            time = time.to(dtype=torch.promote_types(time.dtype, torch.float32))
            half_dim = self.time_embed_dim // 2
            scaled_time = time * self.sinusoidal_time_scale
            frequencies = torch.exp(
                -math.log(self.sinusoidal_freq_base)
                * torch.arange(half_dim, device=time.device, dtype=time.dtype)
                / half_dim
            )
            args = scaled_time * frequencies.unsqueeze(0)
            return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def _initialize_network_weights(self) -> None:
        """Initialize weights while retaining the input Linear's random bias.

        A zero bias makes the zero-start trajectory identically zero at
        initialization, compounding zero-variance LayerNorm Jacobians during
        differentiable generation. The constructor's channel-varying bias
        breaks that trajectory without drawing additional random numbers.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None and module is not self.input_projection:
                    nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)):
                if hasattr(module, "weight") and module.weight is not None:
                    nn.init.constant_(module.weight, 1.0)
                if hasattr(module, "bias") and module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
