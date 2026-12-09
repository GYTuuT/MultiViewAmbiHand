import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor


class NoisePredictor(nn.Module, ABC):
    """Interface for diffusion noise prediction models.

    Attributes
    ----------
    None

    Examples
    --------
    >>> class MyPredictor(NoisePredictor):
    ...     def forward(self, timesteps, noisy_data, context=None):
    ...         return self.model(noisy_data)
    """

    @abstractmethod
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
            Timestep indices indicating noise level. Shape: (B,).
        noisy_data : Tensor
            Noisy input data at given timesteps. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning information for conditional generation. Shape: (B, context_dim).
        context_mask : Tensor, optional
            Boolean mask for classifier-free guidance. Shape: (B,).
            True = use context (conditional), False = ignore context (unconditional).
            None = no masking, identical to existing behavior.

        Returns
        -------
        Tensor
            Predicted noise to be removed. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        pass


# =============================================================================
# Type Aliases
# =============================================================================

ActivationFunc = type[
    nn.Module
]  # Activation function class (e.g., nn.SiLU, nn.GELU)
NormalizationFunc = type[nn.Module]  # Normalization layer class (e.g., nn.LayerNorm)


# =============================================================================
# MLP Noise Predictor Config
# =============================================================================


@dataclass
class MLPNoisePredictorConfig:
    """Configuration for :class:`ResidualMLPNoisePredictor`.

    Attributes
    ----------
    hidden_dimension : int
        Hidden layer dimension in residual blocks, default=384
    embedding_dimension : int
        Dimension of time/context embeddings after projection, default=256
    num_layers : int
        Number of residual MLP blocks, default=4
    num_timesteps : int
        Maximum timestep index for sinusoidal positional embeddings, default=1000
    time_embed_dim : int
        Dimension of sinusoidal time embedding before MLP projection, default=192
    sinusoidal_freq_base : float
        Base frequency for sinusoidal positional embeddings, default=10000.0
    activation : Type[nn.Module]
        Activation function class, default=nn.SiLU
    norm_layer : Type[nn.Module]
        Normalization layer class, default=nn.LayerNorm
    dropout : float
        Dropout rate, default=0.0
    """

    hidden_dimension: int = 384
    embedding_dimension: int = 256
    num_layers: int = 4
    num_timesteps: int = 1000
    time_embed_dim: int = 192
    sinusoidal_freq_base: float = 10000.0
    activation: ActivationFunc = nn.SiLU
    norm_layer: NormalizationFunc = nn.LayerNorm
    dropout: float = 0.0


class ResidualMLPBlock(nn.Module):
    """Residual MLP block with adaptive time and context modulation.

    Applies time and context embeddings as multiplicative scaling factors
    to intermediate activations, enabling conditional feature modulation
    within a residual connection.

    Attributes
    ----------
    hidden_dimension : int
        Dimension of hidden states and residual connection.
    has_context : bool
        Whether context conditioning is enabled.
    input_layer : nn.Linear
        First linear transformation (hidden_dimension -> hidden_dimension).
    hidden_layer : nn.Linear
        Second linear transformation (hidden_dimension -> hidden_dimension).
    output_layer : nn.Linear
        Output linear transformation (hidden_dimension -> hidden_dimension).
    input_norm : nn.Module
        Normalization after first linear layer.
    hidden_norm : nn.Module
        Normalization after second linear layer.
    output_norm : nn.Module
        Normalization after output linear layer.
    activation : nn.Module
        Activation function instance.
    dropout : nn.Dropout or nn.Identity
        Dropout layer for regularization.
    time_projection : nn.Linear
        Projects time embedding to adaptive scaling factors.
    context_projection : nn.Linear or None
        Projects context embedding to adaptive scaling factors, if context is enabled.
    residual_projection : nn.Linear
        Projects input for residual connection.

    Examples
    --------
    >>> block = ResidualMLPBlock(384, 256, context_embedding_dimension=128)
    >>> hidden = torch.randn(2, 384)
    >>> t_emb = torch.randn(2, 256)
    >>> ctx_emb = torch.randn(2, 128)
    >>> out = block(hidden, t_emb, ctx_emb)  # Shape: (2, 384)
    """

    def __init__(
        self,
        hidden_dimension: int,
        time_embedding_dimension: int,
        context_embedding_dimension: int | None = None,
        activation: type[nn.Module] = nn.SiLU,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        dropout: float = 0.0,
        **kwargs,
    ) -> None:
        """Initialize ResidualMLPBlock with conditioning projections.

        Parameters
        ----------
        hidden_dimension : int
            Dimension of hidden states. Must be positive.
        time_embedding_dimension : int
            Dimension of time embedding for adaptive scaling. Must be positive.
        context_embedding_dimension : int, optional
            Dimension of context embedding. Default: None (no context conditioning).
        activation : Type[nn.Module], optional
            Activation function class. Default: nn.SiLU.
        norm_layer : Type[nn.Module], optional
            Normalization layer class. Default: nn.LayerNorm.
        dropout : float, optional
            Dropout probability. Default: 0.0.
        **kwargs : dict
            Additional keyword arguments (ignored, for compatibility).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.hidden_dimension = hidden_dimension
        self.has_context = context_embedding_dimension is not None

        # Main transformation layers
        self.input_layer = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.hidden_layer = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.output_layer = nn.Linear(hidden_dimension, hidden_dimension, bias=False)

        # Normalization layers
        self.input_norm = norm_layer(hidden_dimension)
        self.hidden_norm = norm_layer(hidden_dimension)
        self.output_norm = norm_layer(hidden_dimension)

        # Activation & Dropout
        self.activation = activation()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Time modulation
        self.time_projection = nn.Linear(
            time_embedding_dimension, hidden_dimension, bias=True
        )

        # Context modulation (optional)
        self.context_projection: nn.Linear | None = None
        if context_embedding_dimension is not None:
            self.context_projection = nn.Linear(
                context_embedding_dimension, hidden_dimension, bias=True
            )

        # Residual connection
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
        """Apply residual MLP transformation with time and context conditioning.

        Parameters
        ----------
        hidden_states : Tensor
            Input hidden states. Shape: (B, hidden_dimension).
        time_embedding : Tensor
            Time embedding for conditioning. Shape: (B, time_embedding_dimension).
        context_embedding : Tensor, optional
            Context embedding for conditioning. Shape: (B, context_embedding_dimension).
        context_mask : Tensor, optional
            Boolean mask for classifier-free guidance. Shape: (B,).
            True = use context, False = ignore context (zeros out context_scale).
            None = no masking.

        Returns
        -------
        Tensor
            Transformed hidden states. Shape: (B, hidden_dimension).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        # Compute modulation scales
        time_scale: Tensor = self.time_projection(time_embedding)  # (B, hidden_dim)

        context_scale: Tensor | float = 0.0
        if (
            self.has_context
            and context_embedding is not None
            and self.context_projection is not None
        ):
            context_scale = self.context_projection(
                context_embedding
            )  # (B, hidden_dim)
            if context_mask is not None:
                context_scale = context_scale * context_mask.unsqueeze(-1).to(
                    dtype=time_scale.dtype
                )

        # Residual path
        residual = self.residual_projection(hidden_states)  # (B, hidden_dim)

        # Main path with adaptive modulation
        x = self.input_layer(hidden_states)  # (B, hidden_dim)
        x = self.input_norm(x)
        x = x * (
            1 + time_scale
        )  # (B, hidden_dim) * (B, hidden_dim) -> (B, hidden_dim)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.hidden_layer(x)  # (B, hidden_dim)
        x = self.hidden_norm(x)
        x = x * (
            1 + context_scale
        )  # (B, hidden_dim) * (B, hidden_dim) -> (B, hidden_dim)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.output_layer(x)  # (B, hidden_dim)
        x = self.output_norm(x)
        x = x + residual  # (B, hidden_dim)
        x = self.activation(x)

        return x


class ResidualMLPNoisePredictor(NoisePredictor):
    """Residual MLP network for predicting noise in diffusion models.

    Uses sinusoidal time embeddings and optional context embeddings
    to condition a stack of residual MLP blocks for noise prediction.

    Extended from :class:`NoisePredictor` to provide a concrete MLP
    implementation for diffusion denoising.

    Attributes
    ----------
    data_dimension : int
        Dimension of input/output data space.
    context_dimension : int or None
        Dimension of context conditioning. None if unconditional.
    embedding_dimension : int
        Dimension of time and context embeddings after projection.
    hidden_dimension : int
        Dimension of hidden states in residual blocks.
    num_timesteps : int
        Total diffusion timesteps for sinusoidal embedding lookup.
    time_embed_dim : int
        Dimension of sinusoidal time embedding before projection.
    sinusoidal_freq_base : float
        Base frequency for sinusoidal positional embeddings.
    activation : Type[nn.Module]
        Activation function class used in residual blocks.
    norm_layer : Type[nn.Module]
        Normalization layer class used in residual blocks.
    time_embeddings : Tensor
        Sinusoidal positional embeddings, shape=(num_timesteps, time_embed_dim).
    time_embedding_mlp : nn.Sequential
        Projects sinusoidal embeddings to embedding_dimension.
    context_embedding_mlp : nn.Sequential or None
        Projects context to embedding_dimension, if context is enabled.
    residual_blocks : nn.ModuleList
        Stack of ResidualMLPBlock modules.
    input_projection : nn.Linear
        Projects input data to hidden_dimension.
    output_projection : nn.Linear
        Projects hidden states to data_dimension.

    Examples
    --------
    >>> predictor = ResidualMLPNoisePredictor(96, context_dimension=64, num_timesteps=100)
    >>> t = torch.randint(0, 100, (4,))
    >>> noisy = torch.randn(4, 96)
    >>> ctx = torch.randn(4, 64)
    >>> noise_pred = predictor(t, noisy, ctx)  # Shape: (4, 96)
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
        num_timesteps: int = 1000,
        time_embed_dim: int = 192,
        sinusoidal_freq_base: float = 10000.0,
        activation: type[nn.Module] = nn.SiLU,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        dropout: float = 0.0,
        **kwargs,
    ) -> None:
        """Initialize ResidualMLPNoisePredictor with embedding and residual layers.

        Parameters
        ----------
        data_dimension : int
            Dimension of data space (input/output). Must be positive.
        context_dimension : int, optional
            Dimension of context for conditional generation. Default: None.
        hidden_dimension : int, optional
            Hidden state dimension in residual blocks. Default: 384.
        embedding_dimension : int, optional
            Embedding dimension for time and context. Default: 256.
        num_layers : int, optional
            Number of residual MLP blocks. Default: 4.
        num_timesteps : int, optional
            Maximum timestep for positional embeddings. Default: 1000.
        time_embed_dim : int, optional
            Dimension of sinusoidal time embedding. Default: 192.
        sinusoidal_freq_base : float, optional
            Base frequency for sinusoidal embeddings. Default: 10000.0.
        activation : Type[nn.Module], optional
            Activation function class. Default: nn.SiLU.
        norm_layer : Type[nn.Module], optional
            Normalization layer class. Default: nn.LayerNorm.
        dropout : float, optional
            Dropout probability. Default: 0.0.
        **kwargs : dict
            Additional keyword arguments passed to ResidualMLPBlock.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.data_dimension = data_dimension
        self.context_dimension = context_dimension
        self.embedding_dimension = embedding_dimension
        self.hidden_dimension = hidden_dimension
        self.num_timesteps = num_timesteps
        self.time_embed_dim = time_embed_dim
        self.sinusoidal_freq_base = sinusoidal_freq_base
        self.activation = activation
        self.norm_layer = norm_layer

        # Initialize time embeddings
        self._create_sinusoidal_time_embeddings(num_timesteps, time_embed_dim)

        # Time embedding MLP
        self.time_embedding_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, embedding_dimension, bias=False),
            self.norm_layer(embedding_dimension),
            self.activation(),
        )

        # Context embedding MLP (if context is provided)
        if context_dimension is not None:
            self.context_embedding_mlp = nn.Sequential(
                nn.Linear(context_dimension, embedding_dimension, bias=False),
                self.norm_layer(embedding_dimension),
                self.activation(),
            )

        # Main network architecture
        self.input_projection = nn.Linear(
            data_dimension, hidden_dimension, bias=True
        )

        context_embed_dim = (
            embedding_dimension if self.context_dimension is not None else None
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

        self.output_projection = nn.Linear(
            hidden_dimension, data_dimension, bias=False
        )

        # Initialize weights
        self._initialize_network_weights()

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
            True = use context, False = ignore context. None = no masking.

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

        # Generate embeddings
        time_embedding = self.time_embedding_mlp(
            self.time_embeddings[timesteps.to(torch.long)]
        )  # (B, embed_dim)
        context_embedding = None
        if self.context_dimension is not None and context is not None:
            context_embedding = self.context_embedding_mlp(context)  # (B, embed_dim)

        # Forward through network
        hidden_states = self.input_projection(
            noisy_data
        )  # (B, data_dim) -> (B, hidden_dim)
        for block in self.residual_blocks:
            hidden_states = block(
                hidden_states, time_embedding, context_embedding, context_mask
            )  # (B, hidden_dim)
        predicted_noise = self.output_projection(
            hidden_states
        )  # (B, hidden_dim) -> (B, data_dim)

        return predicted_noise

    def _create_sinusoidal_time_embeddings(
        self, num_timesteps: int, embedding_dim: int
    ) -> None:
        """Create sinusoidal positional embeddings for timesteps."""
        position = torch.arange(0, num_timesteps, dtype=torch.float32).unsqueeze(
            1
        )  # (T, 1)
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2, dtype=torch.float32)
            * -(math.log(self.sinusoidal_freq_base) / embedding_dim)
        )  # (embed_dim // 2,)

        embeddings = torch.zeros(num_timesteps, embedding_dim)  # (T, embed_dim)
        embeddings[:, 0::2] = torch.sin(position * div_term)  # (T, embed_dim // 2)
        embeddings[:, 1::2] = torch.cos(position * div_term)  # (T, embed_dim // 2)

        self.register_buffer("time_embeddings", embeddings)  # (T, embed_dim)

    def _initialize_network_weights(self) -> None:
        """Initialize linear weights with Kaiming normal and norms with constants."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)):
                if hasattr(module, "weight") and module.weight is not None:
                    nn.init.constant_(module.weight, 1)
                if hasattr(module, "bias") and module.bias is not None:
                    nn.init.constant_(module.bias, 0)
