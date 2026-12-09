"""
Invertible transform components and neural blocks for Glow.
"""

from collections.abc import Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .base import Transform, sum_except_batch


class ResidualBlock(nn.Module):
    """Residual block with linear layers, optional batch norm, and GLU context gating.

    Attributes
    ----------
    activation : Callable[[Tensor], Tensor]
        Non-linearity applied after each linear layer, default=F.relu
    use_batch_norm : bool
        Whether to apply batch normalization before activations, default=False
    batch_norm_layers : Optional[nn.ModuleList]
        List of two BatchNorm1d modules if enabled, shape=N/A, default=None
    linear_layers : nn.ModuleList
        Two linear projection layers mapping features to features, shape=N/A
    context_layer : Optional[nn.Linear]
        Linear projection from context to features for gating if provided, shape=N/A, default=None
    dropout : nn.Dropout
        Dropout applied before the final linear projection, shape=N/A

    Examples
    --------
    >>> block = ResidualBlock(features=64, context_features=32)
    >>> x = torch.randn(4, 64)
    >>> ctx = torch.randn(4, 32)
    >>> out = block(x, context=ctx)
    """

    def __init__(
        self,
        features: int,
        context_features: int | None = None,
        activation: Callable[[Tensor], Tensor] = F.relu,
        dropout_probability: float = 0.0,
        use_batch_norm: bool = False,
        zero_initialization: bool = True,
    ) -> None:
        """Initialize ResidualBlock.

        Parameters
        ----------
        features : int
            Number of input and hidden features. Must be positive.
        context_features : int, optional
            Dimensionality of context vector for GLU gating. Default: None.
        activation : Callable[[Tensor], Tensor], optional
            Element-wise activation function. Default: F.relu.
        dropout_probability : float, optional
            Dropout probability before the final linear layer. Default: 0.0.
        use_batch_norm : bool, optional
            Whether to insert batch normalization before activations. Default: False.
        zero_initialization : bool, optional
            Whether to initialize the final layer near zero for identity-like start. Default: True.

        Raises
        ------
        None
            This constructor does not raise any exceptions.
        """
        super().__init__()
        self.activation = activation
        self.use_batch_norm = use_batch_norm

        if use_batch_norm:
            self.batch_norm_layers: nn.ModuleList | None = nn.ModuleList(
                [nn.BatchNorm1d(features, affine=True) for _ in range(2)]
            )
        else:
            self.batch_norm_layers = None

        self.linear_layers = nn.ModuleList(
            [nn.Linear(features, features) for _ in range(2)]
        )

        if context_features is not None:
            self.context_layer: nn.Linear | None = nn.Linear(
                context_features, features
            )
        else:
            self.context_layer = None

        self.dropout = nn.Dropout(p=dropout_probability)

        if zero_initialization:
            torch.nn.init.uniform_(self.linear_layers[-1].weight, -1e-3, 1e-3)  # type: ignore[assignment]
            torch.nn.init.uniform_(self.linear_layers[-1].bias, -1e-3, 1e-3)  # type: ignore[assignment]

    def forward(self, inputs: Tensor, context: Tensor | None = None) -> Tensor:
        """Apply residual transformation with optional context gating.

        Parameters
        ----------
        inputs : Tensor
            Input feature tensor. Shape: (batch, features).
        context : Tensor, optional
            Context tensor for GLU gating. Shape: (batch, context_features). Default: None.

        Returns
        -------
        Tensor
            Output after residual update. Shape: (batch, features).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        temps = inputs
        if self.use_batch_norm and self.batch_norm_layers:
            temps = self.batch_norm_layers[0](temps)
        temps = self.activation(temps)
        temps = self.linear_layers[0](temps)

        if self.use_batch_norm and self.batch_norm_layers:
            temps = self.batch_norm_layers[1](temps)
        temps = self.activation(temps)
        temps = self.dropout(temps)
        temps = self.linear_layers[1](temps)

        if self.context_layer is not None and context is not None:
            context_embedding = self.context_layer(context)
            # (batch, context_features) -> (batch, features)
            gated_input = torch.cat((temps, context_embedding), dim=1)
            # (batch, features) and (batch, features) -> (batch, 2*features)
            temps = F.glu(gated_input, dim=1)
            # (batch, 2*features) -> (batch, features)

        return inputs + temps


class ResidualNet(nn.Module):
    """Network composed of an initial linear layer, residual blocks, and a final linear layer.

    Attributes
    ----------
    hidden_features : int
        Width of the hidden residual layers.
    context_features : Optional[int]
        Dimensionality of optional context, default=None
    initial_layer : nn.Linear
        First linear projection from input to hidden size, shape=N/A
    blocks : nn.ModuleList
        Sequence of ResidualBlock modules, shape=N/A
    final_layer : nn.Linear
        Final linear projection from hidden to output size, shape=N/A

    Examples
    --------
    >>> net = ResidualNet(in_features=10, out_features=5, hidden_features=64, num_blocks=3)
    >>> x = torch.randn(8, 10)
    >>> out = net(x)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: int,
        context_features: int | None = None,
        num_blocks: int = 2,
        activation: Callable[[Tensor], Tensor] = F.relu,
        dropout_probability: float = 0.0,
        use_batch_norm: bool = False,
    ) -> None:
        """Initialize ResidualNet.

        Parameters
        ----------
        in_features : int
            Dimensionality of input vectors. Must be positive.
        out_features : int
            Dimensionality of output vectors. Must be positive.
        hidden_features : int
            Width of intermediate residual blocks. Must be positive.
        context_features : int, optional
            Dimensionality of context concatenated to inputs. Default: None.
        num_blocks : int, optional
            Number of ResidualBlock layers. Default: 2.
        activation : Callable[[Tensor], Tensor], optional
            Activation function used in each block. Default: F.relu.
        dropout_probability : float, optional
            Dropout probability inside residual blocks. Default: 0.0.
        use_batch_norm : bool, optional
            Whether to use batch normalization in blocks. Default: False.

        Raises
        ------
        None
            This constructor does not raise any exceptions.
        """
        super().__init__()
        self.hidden_features = hidden_features
        self.context_features = context_features

        initial_input_features = in_features
        if context_features is not None:
            initial_input_features += context_features
        self.initial_layer = nn.Linear(initial_input_features, hidden_features)

        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            block_context_features_for_rb: int | None = None
            self.blocks.append(
                ResidualBlock(
                    features=hidden_features,
                    context_features=block_context_features_for_rb,
                    activation=activation,
                    dropout_probability=dropout_probability,
                    use_batch_norm=use_batch_norm,
                    zero_initialization=True,
                )
            )

        self.final_layer = nn.Linear(hidden_features, out_features)
        torch.nn.init.zeros_(self.final_layer.weight)
        torch.nn.init.zeros_(self.final_layer.bias)

    def forward(self, inputs: Tensor, context: Tensor | None = None) -> Tensor:
        """Map inputs through the residual network to produce outputs.

        Parameters
        ----------
        inputs : Tensor
            Input tensor. Shape: (batch, in_features).
        context : Tensor, optional
            Context tensor concatenated to inputs if configured. Shape: (batch, context_features). Default: None.

        Returns
        -------
        Tensor
            Network output. Shape: (batch, out_features).

        Raises
        ------
        ValueError
            If `context_features` is configured but `context` is not provided.
        """
        temps: Tensor
        if self.context_features is not None:
            if context is None:
                raise ValueError(
                    "ResidualNet configured with context_features, but no context provided."
                )
            temps = self.initial_layer(torch.cat((inputs, context), dim=1))
            # (batch, in_features + context_features) -> (batch, hidden_features)
        else:
            temps = self.initial_layer(inputs)
            # (batch, in_features) -> (batch, hidden_features)

        for block in self.blocks:
            temps = block(temps, context=None)

        outputs = self.final_layer(temps)
        # (batch, hidden_features) -> (batch, out_features)
        return outputs


class Linear(Transform):
    """Abstract base class for linear invertible transforms y = xW^T + b.

    Attributes
    ----------
    features : int
        Dimensionality of the input and output space.
    bias : nn.Parameter
        Learnable translation vector. Shape: (features,).

    Examples
    --------
    >>> linear = LULinear(features=16)
    >>> x = torch.randn(4, 16)
    >>> y, logdet = linear(x)
    """

    features: int
    bias: nn.Parameter

    def __init__(self, features: int) -> None:
        """Initialize Linear.

        Parameters
        ----------
        features : int
            Number of input and output features. Must be positive.

        Raises
        ------
        TypeError
            If `features` is not a positive integer.
        """
        super().__init__()
        if not (isinstance(features, int) and features > 0):
            raise TypeError("Number of features must be a positive integer.")

        self.features = features
        self.bias = nn.Parameter(torch.zeros(features))

    def forward(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Compute linear transform and log-abs-det-Jacobian.

        Parameters
        ----------
        inputs : Tensor
            Input tensor. Shape: (batch, features).
        context : Tensor, optional
            Unused context placeholder for API compatibility. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Transformed tensor. Shape: (batch, features).
            Log-absolute-determinant per batch item. Shape: (batch,).

        Raises
        ------
        None
            This method does not raise any exceptions directly.
        """
        return self.forward_no_cache(inputs, context=context)

    def inverse(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Compute inverse linear transform and inverse log-abs-det-Jacobian.

        Parameters
        ----------
        inputs : Tensor
            Output tensor to invert. Shape: (batch, features).
        context : Tensor, optional
            Unused context placeholder for API compatibility. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Inverse transformed tensor. Shape: (batch, features).
            Inverse log-absolute-determinant per batch item. Shape: (batch,).

        Raises
        ------
        None
            This method does not raise any exceptions directly.
        """
        return self.inverse_no_cache(inputs, context=context)

    def weight_and_logabsdet(self) -> tuple[Tensor, Tensor]:
        """Return weight matrix and log-abs-det.

        Parameters
        ----------
        None

        Returns
        -------
        Tuple[Tensor, Tensor]
            Weight matrix. Shape: (features, features).
            Scalar log-absolute-determinant. Shape: ().

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return self.weight(), self.logabsdet()

    def weight_inverse_and_logabsdet(self) -> tuple[Tensor, Tensor]:
        """Return inverse weight matrix and log-abs-det.

        Parameters
        ----------
        None

        Returns
        -------
        Tuple[Tensor, Tensor]
            Inverse weight matrix. Shape: (features, features).
            Scalar log-absolute-determinant. Shape: ().

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return self.weight_inverse(), self.logabsdet()

    def forward_no_cache(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Compute forward transform without caching intermediate results.

        Parameters
        ----------
        inputs : Tensor
            Input tensor. Shape: (batch, features).
        context : Tensor, optional
            Unused context placeholder. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Transformed tensor. Shape: (batch, features).
            Log-absolute-determinant per batch item. Shape: (batch,).

        Raises
        ------
        NotImplementedError
            Always, because this is an abstract method.
        """
        raise NotImplementedError()

    def inverse_no_cache(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Compute inverse transform without caching intermediate results.

        Parameters
        ----------
        inputs : Tensor
            Output tensor to invert. Shape: (batch, features).
        context : Tensor, optional
            Unused context placeholder. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Inverse transformed tensor. Shape: (batch, features).
            Inverse log-absolute-determinant per batch item. Shape: (batch,).

        Raises
        ------
        NotImplementedError
            Always, because this is an abstract method.
        """
        raise NotImplementedError()

    def weight(self) -> Tensor:
        """Return the weight matrix.

        Parameters
        ----------
        None

        Returns
        -------
        Tensor
            Weight matrix. Shape: (features, features).

        Raises
        ------
        NotImplementedError
            Always, because this is an abstract method.
        """
        raise NotImplementedError()

    def weight_inverse(self) -> Tensor:
        """Return the inverse weight matrix.

        Parameters
        ----------
        None

        Returns
        -------
        Tensor
            Inverse weight matrix. Shape: (features, features).

        Raises
        ------
        NotImplementedError
            Always, because this is an abstract method.
        """
        raise NotImplementedError()

    def logabsdet(self) -> Tensor:
        """Return the log-absolute-determinant of the weight matrix.

        Parameters
        ----------
        None

        Returns
        -------
        Tensor
            Scalar log-absolute-determinant. Shape: ().

        Raises
        ------
        NotImplementedError
            Always, because this is an abstract method.
        """
        raise NotImplementedError()


class LULinear(Linear):
    """Invertible linear transform parameterized by LU decomposition.

    Attributes
    ----------
    eps : float
        Small constant added to diagonal entries for numerical stability, default=1e-3
    lower_indices : Tuple[np.ndarray, np.ndarray]
        Tril indices for constructing the lower-triangular matrix, shape=N/A
    upper_indices : Tuple[np.ndarray, np.ndarray]
        Triu indices for constructing the upper-triangular matrix, shape=N/A
    diag_indices : Tuple[np.ndarray, np.ndarray]
        Diagonal indices for matrix assembly, shape=N/A
    lower_entries : nn.Parameter
        Learnable off-diagonal entries of the lower-triangular factor. Shape: (num_triangular_entries,).
    upper_entries : nn.Parameter
        Learnable off-diagonal entries of the upper-triangular factor. Shape: (num_triangular_entries,).
    unconstrained_upper_diag : nn.Parameter
        Unconstrained parameters mapped to positive upper diagonal via softplus. Shape: (features,).

    Examples
    --------
    >>> layer = LULinear(features=8)
    >>> x = torch.randn(2, 8)
    >>> y, logdet = layer(x)
    """

    eps: float
    lower_indices: tuple[np.ndarray, np.ndarray]
    upper_indices: tuple[np.ndarray, np.ndarray]
    diag_indices: tuple[np.ndarray, np.ndarray]
    lower_entries: nn.Parameter
    upper_entries: nn.Parameter
    unconstrained_upper_diag: nn.Parameter

    def __init__(
        self, features: int, identity_init: bool = True, eps: float = 1e-3
    ) -> None:
        """Initialize LULinear.

        Parameters
        ----------
        features : int
            Number of input and output features. Must be positive.
        identity_init : bool, optional
            Whether to initialize near the identity matrix. Default: True.
        eps : float, optional
            Small offset for positive diagonal entries. Default: 1e-3.

        Raises
        ------
        None
            This constructor does not raise any exceptions.
        """
        super().__init__(features)
        self.eps = eps

        self.lower_indices = np.tril_indices(features, k=-1)
        self.upper_indices = np.triu_indices(features, k=1)
        self.diag_indices = np.diag_indices(features)  # type: ignore[assignment]

        num_triangular_entries = ((features - 1) * features) // 2
        self.lower_entries = nn.Parameter(torch.zeros(num_triangular_entries))
        self.upper_entries = nn.Parameter(torch.zeros(num_triangular_entries))
        self.unconstrained_upper_diag = nn.Parameter(torch.zeros(features))

        self._initialize(identity_init)

    def _initialize(self, identity_init: bool) -> None:
        """Initialize parameters near identity or uniform random."""
        torch.nn.init.zeros_(self.bias)
        if identity_init:
            torch.nn.init.zeros_(self.lower_entries)
            torch.nn.init.zeros_(self.upper_entries)
            if (1.0 - self.eps) > 1e-9:
                constant = np.log(np.exp(1.0 - self.eps) - 1.0)
            else:
                constant = -10.0
            torch.nn.init.constant_(self.unconstrained_upper_diag, constant)
        else:
            stdv = 1.0 / np.sqrt(self.features)
            torch.nn.init.uniform_(self.lower_entries, -stdv, stdv)
            torch.nn.init.uniform_(self.upper_entries, -stdv, stdv)
            torch.nn.init.uniform_(self.unconstrained_upper_diag, -stdv, stdv)

    def _create_lower_upper(self) -> tuple[Tensor, Tensor]:
        """Assemble lower and upper triangular matrices from learned parameters."""
        lower = torch.zeros(
            self.features,
            self.features,
            device=self.lower_entries.device,
            dtype=self.lower_entries.dtype,
        )
        lower[self.lower_indices[0], self.lower_indices[1]] = self.lower_entries
        lower[self.diag_indices[0], self.diag_indices[1]] = 1.0

        upper = torch.zeros(
            self.features,
            self.features,
            device=self.upper_entries.device,
            dtype=self.upper_entries.dtype,
        )
        upper[self.upper_indices[0], self.upper_indices[1]] = self.upper_entries
        upper[self.diag_indices[0], self.diag_indices[1]] = self.upper_diag
        return lower, upper

    @property
    def upper_diag(self) -> Tensor:
        """Return positive upper-triangular diagonal entries.

        Parameters
        ----------
        None

        Returns
        -------
        Tensor
            Positive diagonal values. Shape: (features,).

        Raises
        ------
        None
            This property does not raise any exceptions.
        """
        return F.softplus(self.unconstrained_upper_diag) + self.eps

    def forward_no_cache(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Apply LU linear transform and return log-abs-det-Jacobian.

        Parameters
        ----------
        inputs : Tensor
            Input tensor. Shape: (batch, features).
        context : Tensor, optional
            Unused context placeholder. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Transformed tensor. Shape: (batch, features).
            Log-absolute-determinant per batch item. Shape: (batch,).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        lower, upper = self._create_lower_upper()
        outputs = F.linear(inputs, upper)
        outputs = F.linear(outputs, lower, self.bias)

        logabsdet_val = self.logabsdet() * torch.ones(
            outputs.shape[0], device=outputs.device
        )
        return outputs, logabsdet_val

    def inverse_no_cache(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Apply inverse LU linear transform using triangular solves.

        Parameters
        ----------
        inputs : Tensor
            Output tensor to invert. Shape: (batch, features).
        context : Tensor, optional
            Unused context placeholder. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Inverse transformed tensor. Shape: (batch, features).
            Negative log-absolute-determinant per batch item. Shape: (batch,).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        lower, upper = self._create_lower_upper()
        outputs_nobias = inputs - self.bias

        outputs_t = outputs_nobias.t()
        # (batch, features) -> (features, batch)
        y_t = torch.linalg.solve_triangular(
            lower, outputs_t, upper=False, unitriangular=True
        )
        x_t = torch.linalg.solve_triangular(
            upper, y_t, upper=True, unitriangular=False
        )
        outputs = x_t.t()
        # (features, batch) -> (batch, features)

        logabsdet_val = -self.logabsdet() * torch.ones(
            inputs.shape[0], device=inputs.device
        )
        return outputs, logabsdet_val

    def weight(self) -> Tensor:
        """Compute the full weight matrix from LU factors.

        Parameters
        ----------
        None

        Returns
        -------
        Tensor
            Dense weight matrix. Shape: (features, features).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        lower, upper = self._create_lower_upper()
        return lower @ upper

    def weight_inverse(self) -> Tensor:
        """Compute the inverse weight matrix from LU factors.

        Parameters
        ----------
        None

        Returns
        -------
        Tensor
            Inverse weight matrix. Shape: (features, features).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        lower, upper = self._create_lower_upper()
        identity = torch.eye(self.features, device=lower.device, dtype=lower.dtype)

        lower_inv = torch.linalg.solve_triangular(
            lower, identity, upper=False, unitriangular=True
        )
        weight_inv = torch.linalg.solve_triangular(
            upper, lower_inv, upper=True, unitriangular=False
        )
        return weight_inv

    def logabsdet(self) -> Tensor:
        """Compute the log-absolute-determinant of the weight matrix.

        Parameters
        ----------
        None

        Returns
        -------
        Tensor
            Scalar log-absolute-determinant. Shape: ().

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return torch.sum(torch.log(self.upper_diag))


class ActNorm(Transform):
    """Activation normalization layer with data-dependent initialization.

    Attributes
    ----------
    initialized : Tensor
        Boolean flag indicating whether initialization has occurred. Shape: ().
    log_scale : nn.Parameter
        Learnable log-scale per feature or channel. Shape: (features,).
    shift : nn.Parameter
        Learnable shift per feature or channel. Shape: (features,).

    Examples
    --------
    >>> actnorm = ActNorm(features=16)
    >>> x = torch.randn(4, 16)
    >>> y, logdet = actnorm(x)
    """

    initialized: Tensor
    log_scale: nn.Parameter
    shift: nn.Parameter

    def __init__(self, features: int) -> None:
        """Initialize ActNorm.

        Parameters
        ----------
        features : int
            Number of features or channels to normalize. Must be positive.

        Raises
        ------
        TypeError
            If `features` is not a positive integer.
        """
        super().__init__()
        if not (isinstance(features, int) and features > 0):
            raise TypeError("Number of features must be a positive integer.")

        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))
        self.log_scale = nn.Parameter(torch.zeros(features))
        self.shift = nn.Parameter(torch.zeros(features))

    @property
    def scale(self) -> Tensor:
        """Return the exponentiated scale vector.

        Parameters
        ----------
        None

        Returns
        -------
        Tensor
            Positive scale values. Shape: (features,).

        Raises
        ------
        None
            This property does not raise any exceptions.
        """
        return torch.exp(self.log_scale)

    def _broadcastable_scale_shift(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        """Reshape scale and shift to broadcast against inputs."""
        if inputs.dim() == 4:
            return self.scale.view(1, -1, 1, 1), self.shift.view(1, -1, 1, 1)
        return self.scale.view(1, -1), self.shift.view(1, -1)

    def forward(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Apply activation normalization and compute log-abs-det-Jacobian.

        Parameters
        ----------
        inputs : Tensor
            Input tensor. Shape: (batch, features) or (batch, channels, height, width).
        context : Tensor, optional
            Unused context placeholder. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Normalized tensor with same shape as inputs.
            Log-absolute-determinant per batch item. Shape: (batch,).

        Raises
        ------
        ValueError
            If `inputs` is not 2D or 4D.
        """
        if inputs.dim() not in [2, 4]:
            raise ValueError(
                "Expecting inputs to be a 2D (batch, features) or "
                "a 4D (batch, channels, height, width) tensor."
            )

        if self.training and not self.initialized.item():
            self._initialize(inputs)

        scale, shift = self._broadcastable_scale_shift(inputs)
        outputs = scale * inputs + shift

        logabsdet_per_dim = self.log_scale
        batch_size = inputs.shape[0]

        if inputs.dim() == 4:
            _, _, h, w = inputs.shape
            logabsdet_val = h * w * torch.sum(logabsdet_per_dim)
        else:
            logabsdet_val = torch.sum(logabsdet_per_dim)

        return outputs, logabsdet_val * torch.ones(batch_size, device=inputs.device)

    def inverse(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Invert activation normalization and compute inverse log-abs-det-Jacobian.

        Parameters
        ----------
        inputs : Tensor
            Normalized tensor to invert. Shape: (batch, features) or (batch, channels, height, width).
        context : Tensor, optional
            Unused context placeholder. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Denormalized tensor with same shape as inputs.
            Negative log-absolute-determinant per batch item. Shape: (batch,).

        Raises
        ------
        ValueError
            If `inputs` is not 2D or 4D.
        """
        if inputs.dim() not in [2, 4]:
            raise ValueError("Expecting inputs to be a 2D or a 4D tensor.")

        scale, shift = self._broadcastable_scale_shift(inputs)
        outputs = (inputs - shift) / scale

        logabsdet_per_dim = self.log_scale
        batch_size = inputs.shape[0]

        if inputs.dim() == 4:
            _, _, h, w = inputs.shape
            logabsdet_val = -h * w * torch.sum(logabsdet_per_dim)
        else:
            logabsdet_val = -torch.sum(logabsdet_per_dim)

        return outputs, logabsdet_val * torch.ones(batch_size, device=inputs.device)

    @torch.no_grad()
    def _initialize(self, inputs: Tensor) -> None:
        """Initialize scale and shift from input batch statistics."""
        if self.initialized.item():
            return

        if inputs.dim() == 4:
            num_channels = inputs.shape[1]
            reshaped_inputs = inputs.permute(0, 2, 3, 1).reshape(-1, num_channels)
            # (batch, channels, h, w) -> (batch*h*w, channels)
        else:
            reshaped_inputs = inputs

        mean = torch.mean(reshaped_inputs, dim=0)
        std_dev = torch.std(reshaped_inputs, dim=0)
        std_dev_clamped = torch.clamp(std_dev, min=1e-6)

        self.log_scale.data = -torch.log(std_dev_clamped)
        self.shift.data = -mean / std_dev_clamped

        self.initialized.data = torch.tensor(
            True, dtype=torch.bool, device=self.initialized.device
        )
        if inputs.is_cuda:
            self.log_scale.data = self.log_scale.data.to(inputs.device)
            self.shift.data = self.shift.data.to(inputs.device)


class CouplingTransform(Transform):
    """Base class for coupling-based invertible transforms.

    Attributes
    ----------
    features : int
        Total number of features in the input tensor.
    identity_features : Tensor
        Indices of features passed through unchanged. Shape: (num_identity_features,).
    transform_features : Tensor
        Indices of features modified by the coupling network. Shape: (num_transform_features,).
    transform_net : nn.Module
        Neural network predicting transformation parameters from identity features, shape=N/A
    unconditional_transform : Optional[Transform]
        Optional transform applied to identity features before coupling, shape=N/A, default=None

    Examples
    --------
    >>> mask = torch.tensor([1, 0, 1, 0])
    >>> def make_net(in_f, out_f):
    ...     return ResidualNet(in_f, out_f, hidden_features=32)
    >>> transform = AffineCouplingTransform(mask, make_net)
    >>> x = torch.randn(4, 4)
    >>> y, logdet = transform(x)
    """

    features: int
    identity_features: Tensor
    transform_features: Tensor
    transform_net: nn.Module
    unconditional_transform: Transform | None

    def __init__(
        self,
        mask: Tensor,
        transform_net_create_fn: Callable[[int, int], nn.Module],
        unconditional_transform: Transform | None = None,
    ) -> None:
        """Initialize CouplingTransform.

        Parameters
        ----------
        mask : Tensor
            1-D binary mask selecting identity vs transform features. Shape: (features,).
        transform_net_create_fn : Callable[[int, int], nn.Module]
            Factory function accepting (num_identity, num_transform_params) and returning a network.
        unconditional_transform : Transform, optional
            Transform applied to identity features before coupling. Default: None.

        Raises
        ------
        ValueError
            If `mask` is not 1-D, is empty, or yields only identity or only transform features.
        """
        super().__init__()
        mask = torch.as_tensor(mask, dtype=torch.long)
        if mask.dim() != 1:
            raise ValueError("Mask must be a 1-dim tensor.")
        if mask.numel() <= 0:
            raise ValueError("Mask can't be empty.")

        self.features = len(mask)
        features_vector = torch.arange(self.features, device=mask.device)

        self.register_buffer("identity_features", features_vector[mask <= 0])
        self.register_buffer("transform_features", features_vector[mask > 0])

        if not (self.num_identity_features > 0 and self.num_transform_features > 0):
            raise ValueError(
                "Mask must result in a mix of identity and transform features. "
                "One part is empty."
            )
        assert (
            self.num_identity_features + self.num_transform_features == self.features
        )

        self.transform_net = transform_net_create_fn(
            self.num_identity_features,
            self.num_transform_features * self._transform_dim_multiplier(),
        )
        self.unconditional_transform = unconditional_transform

    @property
    def num_identity_features(self) -> int:
        """Return the number of identity features.

        Parameters
        ----------
        None

        Returns
        -------
        int
            Count of features left unchanged by the coupling mask.

        Raises
        ------
        None
            This property does not raise any exceptions.
        """
        return len(self.identity_features)

    @property
    def num_transform_features(self) -> int:
        """Return the number of transform features.

        Parameters
        ----------
        None

        Returns
        -------
        int
            Count of features modified by the coupling network.

        Raises
        ------
        None
            This property does not raise any exceptions.
        """
        return len(self.transform_features)

    def forward(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Apply coupling transform and accumulate log-abs-det-Jacobian.

        Parameters
        ----------
        inputs : Tensor
            Input tensor. Shape: (batch, features) or (batch, features, height, width).
        context : Tensor, optional
            Context passed to the transform network. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Transformed tensor with same shape as inputs.
            Total log-absolute-determinant per batch item. Shape: (batch,).

        Raises
        ------
        ValueError
            If `inputs` is not 2D or 4D, or if feature dimension mismatches `self.features`.
        """
        if inputs.dim() not in [2, 4]:
            raise ValueError("Inputs must be a 2D or a 4D tensor.")
        if inputs.shape[1] != self.features:
            raise ValueError(
                f"Input feature dimension {inputs.shape[1]} "
                f"does not match layer's feature dimension {self.features}."
            )

        identity_split = inputs[:, self.identity_features, ...]
        # (batch, features, ...) -> (batch, num_identity_features, ...)
        transform_split = inputs[:, self.transform_features, ...]
        # (batch, features, ...) -> (batch, num_transform_features, ...)
        transform_params = self.transform_net(identity_split, context=context)
        # (batch, num_identity_features) -> (batch, num_transform_features * multiplier)

        current_logabsdet = torch.zeros(
            inputs.shape[0], device=inputs.device, dtype=inputs.dtype
        )

        if self.unconditional_transform is not None:
            identity_split, logabsdet_identity = self.unconditional_transform(
                identity_split, context
            )
            current_logabsdet += logabsdet_identity

        transformed_split, logabsdet_split = self._coupling_transform_forward(
            inputs=transform_split, transform_params=transform_params
        )
        current_logabsdet += logabsdet_split

        outputs = torch.empty_like(inputs)
        outputs[:, self.identity_features, ...] = identity_split
        outputs[:, self.transform_features, ...] = transformed_split
        return outputs, current_logabsdet

    def inverse(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Invert coupling transform and accumulate inverse log-abs-det-Jacobian.

        Parameters
        ----------
        inputs : Tensor
            Transformed tensor to invert. Shape: (batch, features) or (batch, features, height, width).
        context : Tensor, optional
            Context passed to the transform network. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Inverse transformed tensor with same shape as inputs.
            Total inverse log-absolute-determinant per batch item. Shape: (batch,).

        Raises
        ------
        ValueError
            If `inputs` is not 2D or 4D, or if feature dimension mismatches `self.features`.
        """
        if inputs.dim() not in [2, 4]:
            raise ValueError("Inputs must be a 2D or a 4D tensor.")
        if inputs.shape[1] != self.features:
            raise ValueError(
                f"Input feature dimension {inputs.shape[1]} "
                f"does not match layer's feature dimension {self.features}."
            )

        identity_split_y = inputs[:, self.identity_features, ...]
        # (batch, features, ...) -> (batch, num_identity_features, ...)
        transform_split_y = inputs[:, self.transform_features, ...]
        # (batch, features, ...) -> (batch, num_transform_features, ...)

        current_logabsdet = torch.zeros(
            inputs.shape[0], device=inputs.device, dtype=inputs.dtype
        )

        x_id = identity_split_y
        if self.unconditional_transform is not None:
            x_id, logabsdet_identity = self.unconditional_transform.inverse(
                identity_split_y, context
            )
            current_logabsdet += logabsdet_identity

        transform_params = self.transform_net(x_id, context=context)
        # (batch, num_identity_features) -> (batch, num_transform_features * multiplier)

        x_tr, logabsdet_split = self._coupling_transform_inverse(
            inputs=transform_split_y, transform_params=transform_params
        )
        current_logabsdet += logabsdet_split

        outputs = torch.empty_like(inputs)
        outputs[:, self.identity_features, ...] = x_id
        outputs[:, self.transform_features, ...] = x_tr
        return outputs, current_logabsdet

    def _transform_dim_multiplier(self) -> int:
        """Return the parameter count multiplier per transform feature."""
        raise NotImplementedError()

    def _coupling_transform_forward(
        self, inputs: Tensor, transform_params: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Apply parameterized forward transform to the split features."""
        raise NotImplementedError()

    def _coupling_transform_inverse(
        self, inputs: Tensor, transform_params: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Apply parameterized inverse transform to the split features."""
        raise NotImplementedError()


class AffineCouplingTransform(CouplingTransform):
    """Affine coupling transform with scale and shift predicted by a neural network.

    Attributes
    ----------
    shift_clamp_val : Optional[float]
        Optional absolute clamp bound for shift predictions, default=None
    unconstrained_scale_clamp_val : Optional[float]
        Optional absolute clamp bound for unconstrained scale logits, default=None

    Examples
    --------
    >>> mask = torch.tensor([1, 0, 1, 0])
    >>> def make_net(in_f, out_f):
    ...     return ResidualNet(in_f, out_f, hidden_features=32)
    >>> transform = AffineCouplingTransform(mask, make_net)
    >>> x = torch.randn(4, 4)
    >>> y, logdet = transform(x)
    """

    def __init__(
        self,
        mask: Tensor,
        transform_net_create_fn: Callable[[int, int], nn.Module],
        unconditional_transform: Transform | None = None,
        shift_clamp_val: float | None = None,
        unconstrained_scale_clamp_val: float | None = None,
    ) -> None:
        """Initialize AffineCouplingTransform.

        Parameters
        ----------
        mask : Tensor
            1-D binary mask selecting identity vs transform features. Shape: (features,).
        transform_net_create_fn : Callable[[int, int], nn.Module]
            Factory function accepting (num_identity, num_transform_features * 2) and returning a network.
        unconditional_transform : Transform, optional
            Transform applied to identity features before coupling. Default: None.
        shift_clamp_val : float, optional
            Absolute bound for clamping shift predictions. Default: None.
        unconstrained_scale_clamp_val : float, optional
            Absolute bound for clamping unconstrained scale predictions. Default: None.

        Raises
        ------
        None
            This constructor does not raise any exceptions.
        """
        super().__init__(mask, transform_net_create_fn, unconditional_transform)
        self.shift_clamp_val = shift_clamp_val
        self.unconstrained_scale_clamp_val = unconstrained_scale_clamp_val

    def _transform_dim_multiplier(self) -> int:
        """Return parameter multiplier of 2 for scale and shift."""
        return 2

    def _scale_and_shift(self, transform_params: Tensor) -> tuple[Tensor, Tensor]:
        """Parse and constrain scale and shift from network outputs."""
        unconstrained_scale_params = transform_params[
            :, self.num_transform_features :, ...
        ]
        shift_params = transform_params[:, : self.num_transform_features, ...]

        if self.unconstrained_scale_clamp_val is not None:
            unconstrained_scale_params = torch.clamp(
                unconstrained_scale_params,
                -self.unconstrained_scale_clamp_val,
                self.unconstrained_scale_clamp_val,
            )

        if self.shift_clamp_val is not None:
            shift = torch.clamp(
                shift_params, -self.shift_clamp_val, self.shift_clamp_val
            )
        else:
            shift = shift_params

        scale = torch.sigmoid(unconstrained_scale_params + 2.0) + 1e-3
        return scale, shift

    def _coupling_transform_forward(
        self, inputs: Tensor, transform_params: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Apply parameterized affine forward transform to split features."""
        scale, shift = self._scale_and_shift(transform_params)

        if inputs.dim() == 4 and scale.dim() == 2:
            scale = scale.unsqueeze(-1).unsqueeze(-1)
            # (batch, num_transform_features) -> (batch, num_transform_features, 1, 1)
            shift = shift.unsqueeze(-1).unsqueeze(-1)
            # (batch, num_transform_features) -> (batch, num_transform_features, 1, 1)

        log_scale = torch.log(scale)
        outputs = inputs * scale + shift
        logabsdet = sum_except_batch(log_scale, num_batch_dims=1)
        # (batch, num_transform_features, ...) -> (batch,)
        return outputs, logabsdet

    def _coupling_transform_inverse(
        self, inputs: Tensor, transform_params: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Apply parameterized affine inverse transform to split features."""
        scale, shift = self._scale_and_shift(transform_params)

        if inputs.dim() == 4 and scale.dim() == 2:
            scale = scale.unsqueeze(-1).unsqueeze(-1)
            # (batch, num_transform_features) -> (batch, num_transform_features, 1, 1)
            shift = shift.unsqueeze(-1).unsqueeze(-1)
            # (batch, num_transform_features) -> (batch, num_transform_features, 1, 1)

        log_scale = torch.log(scale)
        outputs = (inputs - shift) / scale
        logabsdet = -sum_except_batch(log_scale, num_batch_dims=1)
        # (batch, num_transform_features, ...) -> (batch,)
        return outputs, logabsdet


class AdditiveCouplingTransform(AffineCouplingTransform):
    """Additive coupling transform with unit scale and learned shift.

    Examples
    --------
    >>> mask = torch.tensor([1, 0, 1, 0])
    >>> def make_net(in_f, out_f):
    ...     return ResidualNet(in_f, out_f, hidden_features=32)
    >>> transform = AdditiveCouplingTransform(mask, make_net)
    >>> x = torch.randn(4, 4)
    >>> y, logdet = transform(x)
    """

    def _transform_dim_multiplier(self) -> int:
        """Return parameter multiplier of 1 for shift only."""
        return 1

    def _scale_and_shift(self, transform_params: Tensor) -> tuple[Tensor, Tensor]:
        """Return unit scale and shift from network outputs."""
        shift = transform_params
        scale = torch.ones_like(shift)
        return scale, shift


class CompositeTransform(Transform):
    """Chain multiple invertible transforms sequentially.

    Attributes
    ----------
    _transforms : nn.ModuleList
        Ordered list of Transform modules applied in sequence, shape=N/A

    Examples
    --------
    >>> t1 = ActNorm(features=4)
    >>> t2 = LULinear(features=4)
    >>> composite = CompositeTransform([t1, t2])
    >>> x = torch.randn(2, 4)
    >>> y, logdet = composite(x)
    """

    _transforms: nn.ModuleList

    def __init__(self, transforms: list[Transform]) -> None:
        """Initialize CompositeTransform.

        Parameters
        ----------
        transforms : List[Transform]
            Ordered list of Transform instances to compose. All items must be Transform subclasses.

        Raises
        ------
        TypeError
            If any element in `transforms` is not a Transform instance.
        """
        super().__init__()
        if not all(isinstance(t, Transform) for t in transforms):
            raise TypeError(
                "All elements in transforms list must be of type Transform."
            )
        self._transforms = nn.ModuleList(transforms)

    def _cascade(
        self,
        inputs: Tensor,
        transform_functions: Iterable[
            Callable[[Tensor, Tensor | None], tuple[Tensor, Tensor]]
        ],
        context: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Sequentially apply transform functions and accumulate log-abs-det."""
        batch_size = inputs.shape[0]
        outputs = inputs
        total_logabsdet = torch.zeros(
            batch_size, device=outputs.device, dtype=outputs.dtype
        )

        for func in transform_functions:
            outputs, logabsdet = func(outputs, context)
            total_logabsdet += logabsdet
        return outputs, total_logabsdet

    def forward(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Apply composed transforms in forward order.

        Parameters
        ----------
        inputs : Tensor
            Input tensor. Shape: (batch, features).
        context : Tensor, optional
            Context passed to each sub-transform. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Output after applying all transforms. Shape matches final transform output.
            Summed log-absolute-determinant across all transforms. Shape: (batch,).

        Raises
        ------
        None
            This method does not raise any exceptions directly.
        """
        return self._cascade(inputs, self._transforms, context)

    def inverse(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Apply composed transforms in reverse order.

        Parameters
        ----------
        inputs : Tensor
            Output tensor to invert. Shape: (batch, features).
        context : Tensor, optional
            Context passed to each sub-transform. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Reconstructed input after applying inverse transforms. Shape matches initial input.
            Summed inverse log-absolute-determinant across all transforms. Shape: (batch,).

        Raises
        ------
        None
            This method does not raise any exceptions directly.
        """
        inv_funcs: Iterable[
            Callable[[Tensor, Tensor | None], tuple[Tensor, Tensor]]
        ] = (transform.inverse for transform in reversed(self._transforms))  # type: ignore[misc]
        return self._cascade(inputs, inv_funcs, context)


__all__ = [
    "ActNorm",
    "AdditiveCouplingTransform",
    "AffineCouplingTransform",
    "CompositeTransform",
    "CouplingTransform",
    "LULinear",
    "Linear",
    "ResidualBlock",
    "ResidualNet",
]
