import torch
import torch.nn as nn
from torch import Tensor


def _build_activation(activation: type[nn.Module]) -> nn.Module:
    """Build activation function with optional inplace support.

    Parameters
    ----------
    activation : Type[nn.Module]
        Activation class to instantiate (e.g., nn.SiLU, nn.ReLU).

    Returns
    -------
    nn.Module
        Instantiated activation module.

    Raises
    ------
    None
        This function does not raise any exceptions.
    """
    try:
        return activation(inplace=True)
    except TypeError:
        return activation()


class AdaptiveLayerNorm(nn.Module):
    """Adaptive Layer Normalization with learnable scale and shift.

    Applies modulation via external conditioning: output = LayerNorm(x) * (1 + γ) + β,
    where γ and β are derived from conditioning context.

    Attributes
    ----------
    norm : nn.LayerNorm
        Base layer normalization, shape=[N/A].

    Examples
    --------
    >>> adaln = AdaptiveLayerNorm(hidden_dim=256)
    >>> output = adaln(x, gamma, beta)
    """

    def __init__(self, hidden_dim: int) -> None:
        """Initialize AdaptiveLayerNorm.

        Parameters
        ----------
        hidden_dim : int
            Feature dimension for normalization. Must be positive.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
        """Apply adaptive layer normalization with modulation.

        Parameters
        ----------
        x : Tensor
            Input tensor. Shape: (B, D).
        gamma : Tensor
            Scale modulation parameter. Shape: (B, D).
        beta : Tensor
            Shift modulation parameter. Shape: (B, D).

        Returns
        -------
        Tensor
            Modulated normalized output. Shape: (B, D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return self.norm(x) * (1.0 + gamma) + beta


class ConditionalResidualBlock(nn.Module):
    """Residual MLP block with adaptive layer normalization conditioning.

    Processes input through AdaLN-modulated two-layer MLP with residual connection,
    allowing external context to control feature transformation.

    Attributes
    ----------
    adaln : AdaptiveLayerNorm
        Adaptive normalization layer, shape=[N/A].
    fc1 : nn.Linear
        First linear transformation, shape=[hidden_dim, hidden_dim].
    act : nn.Module
        Activation function module.
    drop : nn.Module
        Dropout or identity layer.
    fc2 : nn.Linear
        Second linear transformation, shape=[hidden_dim, hidden_dim].

    Examples
    --------
    >>> block = ConditionalResidualBlock(hidden_dim=384)
    >>> output = block(x, gamma, beta)
    """

    def __init__(
        self,
        hidden_dim: int,
        activation: type[nn.Module] = nn.SiLU,
        dropout_rate: float = 0.1,
        bias: bool = True,
    ) -> None:
        """Initialize ConditionalResidualBlock.

        Parameters
        ----------
        hidden_dim : int
            Feature dimension for all layers. Must be positive.
        activation : Type[nn.Module], optional
            Activation class to use. Default: nn.SiLU.
        dropout_rate : float, optional
            Dropout probability, set to 0 for no dropout. Default: 0.1.
        bias : bool, optional
            Whether to include bias in linear layers. Default: True.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.adaln = AdaptiveLayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.act = _build_activation(activation)
        self.drop = nn.Dropout(dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=bias)

    def forward(self, x: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
        """Process input through conditioned residual block.

        Parameters
        ----------
        x : Tensor
            Input tensor. Shape: (B, D).
        gamma : Tensor
            Scale modulation for AdaLN. Shape: (B, D).
        beta : Tensor
            Shift modulation for AdaLN. Shape: (B, D).

        Returns
        -------
        Tensor
            Output with residual connection. Shape: (B, D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        residual = x
        y = self.adaln(x, gamma, beta)
        y = self.fc1(y)
        y = self.act(y)
        y = self.drop(y)
        y = self.fc2(y)
        y = self.drop(y)
        return residual + y


class QueryEmbeddingLinearRegressor(nn.Module):
    """Regressor using learnable query embedding with AdaLN conditioning.

    Transforms a learnable query vector through multiple AdaLN-modulated stages,
    where conditioning context controls the transformation at each stage.

    Architecture:
        Context → MLP → (γ, β) pairs for each stage
        Query Embedding → Entry AdaLN → Residual Blocks → Output Linear → Prediction

    Attributes
    ----------
    hidden_dim : int
        Internal feature dimension.
    num_blocks : int
        Number of conditional residual blocks.
    query_embedding : nn.Parameter
        Learnable query vector, shape=(1, hidden_dim).
    query_proj : nn.Linear
        Query projection layer, shape=[hidden_dim, hidden_dim].
    ctx_to_adaln_params : nn.Sequential
        MLP generating AdaLN parameters from context.
    entry_adaln : AdaptiveLayerNorm
        Entry stage adaptive normalization.
    residual_blocks : nn.ModuleList
        List of conditional residual blocks.
    output_norm : nn.LayerNorm
        Output normalization layer.
    output_linear : nn.Linear
        Final output projection, shape=[hidden_dim, output_dim].

    Examples
    --------
    >>> regressor = QueryEmbeddingLinearRegressor(context_dim=512, output_dim=21)
    >>> prediction = regressor(context_features)
    """

    # Number of AdaLN-conditioned stages (entry + residual blocks)
    NUM_ADALN_STAGES: int = 3

    def __init__(
        self,
        context_dim: int,
        output_dim: int,
        hidden_dim: int = 384,
        num_blocks: int = 2,
        dropout_rate: float = 0.1,
        activation: type[nn.Module] = nn.SiLU,
        bias: bool = True,
    ) -> None:
        """Initialize QueryEmbeddingLinearRegressor.

        Parameters
        ----------
        context_dim : int
            Input context feature dimension. Must be positive.
        output_dim : int
            Output prediction dimension. Must be positive.
        hidden_dim : int, optional
            Internal feature dimension. Default: 384.
        num_blocks : int, optional
            Number of residual blocks. Default: 2.
        dropout_rate : float, optional
            Dropout probability in residual blocks. Default: 0.1.
        activation : Type[nn.Module], optional
            Activation class for all layers. Default: nn.SiLU.
        bias : bool, optional
            Whether to include bias in linear layers. Default: True.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks

        # Query Embedding
        self.query_embedding = nn.Parameter(
            torch.randn(1, hidden_dim) / (hidden_dim**0.5)
        )
        self.query_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Context → AdaLN Params
        # Generate (γ, β) pairs for: entry layer + each residual block
        num_adaln_stages = 1 + num_blocks
        self.ctx_to_adaln_params = nn.Sequential(
            nn.Linear(context_dim, hidden_dim, bias=True),
            _build_activation(activation),
            nn.Linear(hidden_dim, num_adaln_stages * 2 * hidden_dim, bias=True),
        )

        # Entry AdaLN
        self.entry_adaln = AdaptiveLayerNorm(hidden_dim)

        # Residual Blocks
        self.residual_blocks = nn.ModuleList(
            [
                ConditionalResidualBlock(
                    hidden_dim=hidden_dim,
                    activation=activation,
                    dropout_rate=dropout_rate,
                    bias=bias,
                )
                for _ in range(num_blocks)
            ]
        )

        # Output Head
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_linear = nn.Linear(hidden_dim, output_dim, bias=bias)

        self._init_weights()

    def forward(self, context: Tensor) -> Tensor:
        """Generate regression prediction from conditioning context.

        Parameters
        ----------
        context : Tensor
            Conditioning features. Shape: (B, context_dim).

        Returns
        -------
        Tensor
            Regression output. Shape: (B, output_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        batch_size = context.shape[0]

        # Generate AdaLN Parameters
        adaln_params = self.ctx_to_adaln_params(context)  # (B, num_stages * 2 * D)
        adaln_params = adaln_params.view(
            batch_size, 1 + self.num_blocks, 2, self.hidden_dim
        )  # (B, num_stages, 2, D)

        # Query → Entry AdaLN
        x = self.query_proj(self.query_embedding.expand(batch_size, -1))
        gamma_0, beta_0 = adaln_params[:, 0, 0], adaln_params[:, 0, 1]
        x = self.entry_adaln(x, gamma_0, beta_0)

        # Residual Blocks with AdaLN
        for i, block in enumerate(self.residual_blocks):
            gamma_i = adaln_params[:, 1 + i, 0]
            beta_i = adaln_params[:, 1 + i, 1]
            x = block(x, gamma_i, beta_i)

        # Output Projection
        x = self.output_norm(x)
        x = self.output_linear(x)

        return x

    def _init_weights(self) -> None:
        """Initialize linear layers with Xavier uniform."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
