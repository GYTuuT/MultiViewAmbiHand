import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ResidualConvBlock(nn.Module):
    """Bottleneck residual block with optional pre-activation design.

    Supports post-activation (conv-norm-act) and pre-activation (norm-act-conv)
    patterns with a 1x1-3x3-1x1 bottleneck. Channel and spatial dimensions are
    aligned via projection shortcut when stride or channel count changes.

    Attributes
    ----------
    in_channels : int
        Number of input feature channels. shape=N/A.
    out_channels : int
        Number of output feature channels. shape=N/A.
    stride : int
        Stride of the 3x3 middle convolution. shape=N/A, default=1.
    norm_groups : int
        Target group count for GroupNorm. shape=N/A, default=32.
    use_pre_activation : bool
        Whether pre-activation pattern is enabled. shape=N/A, default=False.
    bottleneck_channels : int
        Intermediate channel width of the bottleneck. shape=N/A, default=max(out_channels // bottleneck_ratio, 32).
    needs_projection : bool
        Whether the skip connection uses a learned 1x1 projection. shape=N/A.
    activation_fn : nn.Module
        Instantiated activation function. shape=N/A.

    Examples
    --------
    >>> block = ResidualConvBlock(64, 128, stride=2)
    >>> x = torch.randn(2, 64, 32, 32)
    >>> out = block(x)
    >>> out.shape
    torch.Size([2, 128, 16, 16])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        activation: type[nn.Module] = nn.LeakyReLU,
        norm_layer: type[nn.Module] = nn.GroupNorm,
        bottleneck_ratio: int = 2,
        norm_groups: int = 32,
        use_pre_activation: bool = False,
    ) -> None:
        """Initialize ResidualConvBlock.

        Parameters
        ----------
        in_channels : int
            Number of input feature channels. Must be positive.
        out_channels : int
            Number of output feature channels. Must be positive.
        stride : int, optional
            Stride for the 3x3 convolution. Must be 1 or 2. Default: 1.
        activation : Type[nn.Module], optional
            Activation function class to instantiate. Default: nn.LeakyReLU.
        norm_layer : Type[nn.Module], optional
            Normalization layer class, must be nn.BatchNorm2d or nn.GroupNorm. Default: nn.GroupNorm.
        bottleneck_ratio : int, optional
            Ratio determining bottleneck channel width. Must be positive. Default: 2.
        norm_groups : int, optional
            Target number of groups for GroupNorm. Default: 32.
        use_pre_activation : bool, optional
            Whether to use pre-activation design (norm-act-conv). Default: False.

        Raises
        ------
        ValueError
            If channel numbers are non-positive, stride is not 1 or 2, or
            bottleneck_ratio is non-positive.
        """
        super().__init__()

        # Validate parameters
        self._validate_parameters(
            in_channels, out_channels, stride, bottleneck_ratio
        )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.norm_groups = norm_groups
        self.use_pre_activation = use_pre_activation

        # Calculate bottleneck width
        self.bottleneck_channels = max(out_channels // bottleneck_ratio, 32)

        # Build main layers
        self._build_conv_layers(norm_layer)

        # Build skip connection
        self._build_skip_connection()

        # Store activation function
        self.activation_fn = activation()

        # Initialize weights
        self._init_weights()

    def _validate_parameters(
        self, in_channels: int, out_channels: int, stride: int, bottleneck_ratio: int
    ) -> None:
        """Validate constructor parameters."""
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError(
                f"Channel numbers must be positive, got in_channels={in_channels}, out_channels={out_channels}"
            )
        if stride not in [1, 2]:
            raise ValueError(f"Stride must be 1 or 2, got {stride}")
        if bottleneck_ratio <= 0:
            raise ValueError(
                f"Bottleneck ratio must be positive, got {bottleneck_ratio}"
            )

    def _build_conv_layers(self, norm_layer: type[nn.Module]) -> None:
        """Dispatch to pre/post activation layer builders."""
        if self.use_pre_activation:
            self._build_pre_activation_layers(norm_layer)
        else:
            self._build_post_activation_layers(norm_layer)

    def _build_pre_activation_layers(self, norm_layer: type[nn.Module]) -> None:
        """Build norm-act-conv layers for pre-activation design."""
        # First block: norm(in_channels) -> act -> conv(in_channels -> bottleneck_channels)
        self.norm_1 = self._create_norm_layer(norm_layer, self.in_channels)
        self.conv_1 = nn.Conv2d(
            self.in_channels,
            self.bottleneck_channels,
            kernel_size=1,
            stride=1,
            bias=False,
        )

        # Second block: norm(bottleneck_channels) -> act -> conv(bottleneck_channels -> bottleneck_channels)
        self.norm_2 = self._create_norm_layer(norm_layer, self.bottleneck_channels)
        self.conv_2 = nn.Conv2d(
            self.bottleneck_channels,
            self.bottleneck_channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            bias=False,
        )

        # Third block: norm(bottleneck_channels) -> act -> conv(bottleneck_channels -> out_channels)
        self.norm_3 = self._create_norm_layer(norm_layer, self.bottleneck_channels)
        self.conv_3 = nn.Conv2d(
            self.bottleneck_channels,
            self.out_channels,
            kernel_size=1,
            stride=1,
            bias=False,
        )

    def _build_post_activation_layers(self, norm_layer: type[nn.Module]) -> None:
        """Build conv-norm-act layers for post-activation design."""
        # First block: conv(in_channels -> bottleneck_channels) -> norm(bottleneck_channels) -> act
        self.conv_1 = nn.Conv2d(
            self.in_channels,
            self.bottleneck_channels,
            kernel_size=1,
            stride=1,
            bias=False,
        )
        self.norm_1 = self._create_norm_layer(norm_layer, self.bottleneck_channels)

        # Second block: conv(bottleneck_channels -> bottleneck_channels) -> norm(bottleneck_channels) -> act
        self.conv_2 = nn.Conv2d(
            self.bottleneck_channels,
            self.bottleneck_channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            bias=False,
        )
        self.norm_2 = self._create_norm_layer(norm_layer, self.bottleneck_channels)

        # Third block: conv(bottleneck_channels -> out_channels) -> norm(out_channels) -> act
        self.conv_3 = nn.Conv2d(
            self.bottleneck_channels,
            self.out_channels,
            kernel_size=1,
            stride=1,
            bias=False,
        )
        self.norm_3 = self._create_norm_layer(norm_layer, self.out_channels)

    def _build_skip_connection(self) -> None:
        """Build projection shortcut when dimensions change."""
        self.needs_projection = (self.stride != 1) or (
            self.in_channels != self.out_channels
        )
        if self.needs_projection:
            self.skip_projection = nn.Conv2d(
                self.in_channels,
                self.out_channels,
                kernel_size=1,
                stride=self.stride,
                bias=False,
            )
        else:
            self.skip_projection = nn.Identity()

    def _create_norm_layer(
        self, norm_layer: type[nn.Module], num_channels: int
    ) -> nn.Module:
        """Create normalization layer with adaptive group count."""
        if norm_layer not in [nn.BatchNorm2d, nn.GroupNorm]:
            raise ValueError(
                f"Unsupported norm_layer: {norm_layer}. Use BatchNorm2d or GroupNorm."
            )

        if norm_layer == nn.GroupNorm:
            groups = min(self.norm_groups, num_channels)
            # Find largest divisor of channels not exceeding target groups
            while num_channels % groups != 0 and groups > 1:
                groups -= 1
            return norm_layer(groups, num_channels)
        else:
            return norm_layer(num_channels)

    def _init_weights(self) -> None:
        """Initialize conv and norm layer weights."""
        # Initialize convolution layers with Kaiming normal
        conv_layers = [self.conv_1, self.conv_2, self.conv_3]
        if self.needs_projection and isinstance(self.skip_projection, nn.Conv2d):
            conv_layers.append(self.skip_projection)

        for conv_layer in conv_layers:
            nn.init.kaiming_normal_(
                conv_layer.weight, mode="fan_out", nonlinearity="relu"
            )

        # Initialize normalization layers
        norm_layers = [self.norm_1, self.norm_2, self.norm_3]
        for norm_layer in norm_layers:
            if hasattr(norm_layer, "weight") and isinstance(
                norm_layer.weight, Tensor
            ):
                nn.init.constant_(norm_layer.weight, 1.0)
            if hasattr(norm_layer, "bias") and isinstance(norm_layer.bias, Tensor):
                nn.init.constant_(norm_layer.bias, 0.0)

    def forward(self, x: Tensor) -> Tensor:
        """Pass input through the residual block with skip connection.

        Parameters
        ----------
        x : Tensor
            Input feature tensor. Shape: (N, C_in, H, W).

        Returns
        -------
        Tensor
            Output feature tensor. Shape: (N, C_out, H', W').

        Raises
        ------
        RuntimeError
            If input is not 4D or channel count does not match in_channels.
        """
        self._validate_input(x)

        skip_output = self.skip_projection(x)

        if self.use_pre_activation:
            main_output = self._forward_pre_activation(x)
        else:
            main_output = self._forward_post_activation(x)

        output = main_output + skip_output

        # Apply final activation only for post-activation design
        if not self.use_pre_activation:
            output = self.activation_fn(output)

        return output

    def _validate_input(self, x: Tensor) -> None:
        """Check input tensor dimensionality and channel count."""
        if x.dim() != 4:
            raise RuntimeError(f"Expected 4D input tensor, got {x.dim()}D")
        if x.size(1) != self.in_channels:
            raise RuntimeError(
                f"Input has {x.size(1)} channels, expected {self.in_channels}"
            )

    def _forward_pre_activation(self, x: Tensor) -> Tensor:
        """Execute pre-activation forward: norm-act-conv."""
        out = self.activation_fn(self.norm_1(x))
        out = self.conv_1(out)  # (N, C_in, H, W) -> (N, bottleneck, H, W)

        out = self.activation_fn(self.norm_2(out))
        out = self.conv_2(out)  # (N, bottleneck, H, W) -> (N, bottleneck, H', W')

        out = self.activation_fn(self.norm_3(out))
        out = self.conv_3(out)  # (N, bottleneck, H', W') -> (N, C_out, H', W')

        return out

    def _forward_post_activation(self, x: Tensor) -> Tensor:
        """Execute post-activation forward: conv-norm-act."""
        out = self.activation_fn(
            self.norm_1(self.conv_1(x))
        )  # (N, C_in, H, W) -> (N, bottleneck, H, W)
        out = self.activation_fn(
            self.norm_2(self.conv_2(out))
        )  # (N, bottleneck, H, W) -> (N, bottleneck, H', W')
        out = self.norm_3(
            self.conv_3(out)
        )  # (N, bottleneck, H', W') -> (N, C_out, H', W')
        return out

    def extra_repr(self) -> str:
        """Return a formatted string summarizing block configuration.

        Parameters
        ----------
        None

        Returns
        -------
        str
            Configuration summary with channel counts, stride, and flags.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"stride={self.stride}, needs_projection={self.needs_projection}, "
            f"norm_groups={self.norm_groups}, use_pre_activation={self.use_pre_activation}"
        )


class StochasticDepth(nn.Module):
    """Stochastic depth regularization that randomly drops residual branches during training.

    Per-sample dropout over the entire spatial-channel volume preserves expectation
    via inverted scaling, similar to standard dropout but applied along the batch
    dimension only.

    Attributes
    ----------
    drop_prob : float
        Probability of dropping a sample's residual output. shape=N/A.
    drop_mode : str
        Dropout granularity, 'row' drops per-sample. shape=N/A, default='row'.

    Examples
    --------
    >>> sd = StochasticDepth(0.1)
    >>> sd.train()
    >>> x = torch.randn(4, 64, 8, 8)
    >>> out = sd(x)
    >>> out.shape
    torch.Size([4, 64, 8, 8])
    """

    def __init__(self, drop_prob: float, drop_mode: str = "row"):
        """Initialize StochasticDepth.

        Parameters
        ----------
        drop_prob : float
            Probability of dropping the layer during training. Must be in [0.0, 1.0].
        drop_mode : str, optional
            Dropout granularity. 'row' for per-sample dropout. Default: 'row'.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.drop_prob = drop_prob
        self.drop_mode = drop_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stochastic depth with inverted scaling during training.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor. Shape: (B, C, H, W) or any shape.

        Returns
        -------
        torch.Tensor
            Scaled output tensor with same shape as input. Shape: same as `x`.

        Raises
        ------
        None
            This method does not raise any exceptions.

        Notes
        -----
        No-op during evaluation or when drop_prob is 0.0.
        """
        # Skip dropout during evaluation or when probability is 0
        if not self.training or self.drop_prob == 0.0:
            return x

        survival_prob = 1.0 - self.drop_prob

        # Determine tensor shape for random sampling
        if self.drop_mode == "row":
            random_shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        else:
            random_shape = (1,)

        # Generate random tensor for dropout decision
        random_tensor = torch.rand(random_shape, dtype=x.dtype, device=x.device)

        # Apply stochastic depth with proper scaling
        return x.div(survival_prob) * (random_tensor < survival_prob).float()


class ChannelAttention(nn.Module):
    """CBAM channel attention via shared MLP on pooled spatial statistics.

    Computes per-channel weights by passing average-pooled and max-pooled
    descriptors through a shared two-layer MLP and combining with element-wise
    summation followed by sigmoid.

    Attributes
    ----------
    num_channels : int
        Number of input feature channels. shape=N/A.
    reduction_ratio : int
        Channel reduction ratio for the MLP bottleneck. shape=N/A, default=adaptive.
    avg_pool : nn.AdaptiveAvgPool2d
        Global average pooling to (B, C, 1, 1). shape=N/A.
    max_pool : nn.AdaptiveMaxPool2d
        Global max pooling to (B, C, 1, 1). shape=N/A.
    shared_mlp : nn.Sequential
        Shared 1x1 conv MLP for channel descriptor processing. shape=N/A.

    Examples
    --------
    >>> ca = ChannelAttention(128)
    >>> x = torch.randn(2, 128, 32, 32)
    >>> out = ca(x)
    >>> out.shape
    torch.Size([2, 128, 32, 32])
    """

    def __init__(self, num_channels: int, reduction_ratio: int | None = None):
        """Initialize ChannelAttention.

        Parameters
        ----------
        num_channels : int
            Number of input channels. Must be positive.
        reduction_ratio : int, optional
            Channel reduction ratio for the MLP bottleneck. If None, adaptive
            values are used (4 for <=64 channels, 8 for <=256, 16 otherwise). Default: None.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.num_channels = num_channels
        self.reduction_ratio = self._get_reduction_ratio(
            num_channels, reduction_ratio
        )

        # Global pooling operations for channel statistics
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Shared MLP for processing pooled features
        self.shared_mlp = self._build_shared_mlp()
        self.sigmoid = nn.Sigmoid()

    def _get_reduction_ratio(
        self, num_channels: int, reduction_ratio: int | None
    ) -> int:
        """Select adaptive reduction ratio based on channel count."""
        if reduction_ratio is None:
            if num_channels <= 64:
                return 4
            elif num_channels <= 256:
                return 8
            else:
                return 16
        return reduction_ratio

    def _build_shared_mlp(self) -> nn.Sequential:
        """Build shared two-layer MLP using 1x1 convolutions."""
        reduced_channels = max(self.num_channels // self.reduction_ratio, 8)
        return nn.Sequential(
            nn.Conv2d(self.num_channels, reduced_channels, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(reduced_channels, self.num_channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute channel attention weights and apply to input features.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor. Shape: (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Channel-attended features with same shape as input. Shape: (B, C, H, W).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        # Process average-pooled and max-pooled features
        avg_out = self.shared_mlp(self.avg_pool(x))  # (B, C, 1, 1) -> (B, C, 1, 1)
        max_out = self.shared_mlp(self.max_pool(x))  # (B, C, 1, 1) -> (B, C, 1, 1)

        # Combine and generate attention weights
        attention_weights = self.sigmoid(avg_out + max_out)

        return x * attention_weights


class SpatialAttention(nn.Module):
    """CBAM spatial attention via convolution on concatenated channel statistics.

    Reduces channel dimension by average and max pooling, concatenates along
    the channel axis, and applies a 2D convolution followed by sigmoid to
    produce a spatial attention map.

    Attributes
    ----------
    kernel_size : int
        Kernel size for the spatial convolution. shape=N/A, default=adaptive.
    conv : nn.Conv2d
        2-input-channel convolution producing the attention map. shape=N/A.
    sigmoid : nn.Sigmoid
        Sigmoid activation for attention weight normalization. shape=N/A.

    Examples
    --------
    >>> sa = SpatialAttention(feature_resolution=32)
    >>> x = torch.randn(2, 128, 32, 32)
    >>> out = sa(x)
    >>> out.shape
    torch.Size([2, 128, 32, 32])
    """

    def __init__(self, kernel_size: int | None = None, feature_resolution: int = 32):
        """Initialize SpatialAttention.

        Parameters
        ----------
        kernel_size : int, optional
            Kernel size for the spatial convolution. If None, adaptive values
            are used (3 for <=16 resolution, 5 for <=64, 7 otherwise). Default: None.
        feature_resolution : int, optional
            Expected feature map resolution for adaptive kernel sizing. Default: 32.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.kernel_size = self._get_kernel_size(kernel_size, feature_resolution)

        # Convolution for processing concatenated spatial statistics
        self.conv = nn.Conv2d(
            in_channels=2,
            out_channels=1,
            kernel_size=self.kernel_size,
            padding=self.kernel_size // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def _get_kernel_size(
        self, kernel_size: int | None, feature_resolution: int
    ) -> int:
        """Select adaptive kernel size based on feature resolution."""
        if kernel_size is None:
            if feature_resolution <= 16:
                return 3
            elif feature_resolution <= 64:
                return 5
            else:
                return 7
        return kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute spatial attention map and apply to input features.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor. Shape: (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Spatially-attended features with same shape as input. Shape: (B, C, H, W).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        # Compute channel-wise spatial statistics
        avg_spatial = torch.mean(
            x, dim=1, keepdim=True
        )  # (B, C, H, W) -> (B, 1, H, W)
        max_spatial = torch.max(x, dim=1, keepdim=True)[
            0
        ]  # (B, C, H, W) -> (B, 1, H, W)

        # Concatenate statistics and process through convolution
        spatial_concat = torch.cat(
            [avg_spatial, max_spatial], dim=1
        )  # (B, 1, H, W) -> (B, 2, H, W)
        attention_map = self.sigmoid(
            self.conv(spatial_concat)
        )  # (B, 2, H, W) -> (B, 1, H, W)

        return x * attention_map


class CBAM(nn.Module):
    """Convolutional Block Attention Module combining channel and spatial attention.

    Applies channel attention first to refine feature channels, then spatial
    attention to localize important regions on the channel-refined features.

    Attributes
    ----------
    channel_attention : ChannelAttention
        Channel attention sub-module. shape=N/A.
    spatial_attention : SpatialAttention
        Spatial attention sub-module. shape=N/A.

    Examples
    --------
    >>> cbam = CBAM(128, feature_resolution=32)
    >>> x = torch.randn(2, 128, 32, 32)
    >>> out = cbam(x)
    >>> out.shape
    torch.Size([2, 128, 32, 32])
    """

    def __init__(
        self,
        num_channels: int,
        channel_reduction: int | None = None,
        spatial_kernel_size: int | None = None,
        feature_resolution: int = 32,
    ):
        """Initialize CBAM.

        Parameters
        ----------
        num_channels : int
            Number of input feature channels. Must be positive.
        channel_reduction : int, optional
            Channel reduction ratio for channel attention. Passed to ChannelAttention. Default: None.
        spatial_kernel_size : int, optional
            Kernel size for spatial attention convolution. Passed to SpatialAttention. Default: None.
        feature_resolution : int, optional
            Expected feature map resolution for adaptive sizing. Default: 32.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.channel_attention = ChannelAttention(num_channels, channel_reduction)
        self.spatial_attention = SpatialAttention(
            spatial_kernel_size, feature_resolution
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply sequential channel then spatial attention to input features.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor. Shape: (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Attention-refined features with same shape as input. Shape: (B, C, H, W).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        # Apply channel attention first
        x = self.channel_attention(x)

        # Apply spatial attention to channel-refined features
        x = self.spatial_attention(x)

        return x


class CBAMResidualConvBlock(nn.Module):
    """Pre-activation bottleneck residual block with CBAM attention and stochastic depth.

    Combines pre-activation bottleneck (norm-act-conv), CBAM dual attention,
    and stochastic depth regularization in a single residual block.

    Attributes
    ----------
    in_channels : int
        Number of input feature channels. shape=N/A.
    out_channels : int
        Number of output feature channels. shape=N/A.
    stride : int
        Stride of the 3x3 middle convolution. shape=N/A, default=1.
    bottleneck_channels : int
        Intermediate bottleneck channel width. shape=N/A, default=max(out_channels // bottleneck_ratio, 16).
    norm_groups : int
        Effective number of groups for GroupNorm. shape=N/A, default=adaptive.
    activation_fn : nn.Module
        Instantiated activation function. shape=N/A.
    cbam_attention : CBAM
        Convolutional Block Attention Module. shape=N/A.
    stochastic_depth : StochasticDepth
        Stochastic depth regularization layer. shape=N/A.

    Examples
    --------
    >>> block = CBAMResidualConvBlock(64, 128, stride=2, feature_resolution=16)
    >>> x = torch.randn(2, 64, 32, 32)
    >>> out = block(x)
    >>> out.shape
    torch.Size([2, 128, 16, 16])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        feature_resolution: int = 32,
        stride: int = 1,
        activation: type[nn.Module] = nn.LeakyReLU,
        norm_layer: type[nn.Module] = nn.GroupNorm,
        bottleneck_ratio: int = 4,
        stochastic_drop_rate: float = 0.05,
        norm_groups: int | None = None,
    ) -> None:
        """Initialize CBAMResidualConvBlock.

        Parameters
        ----------
        in_channels : int
            Number of input feature channels. Must be positive.
        out_channels : int
            Number of output feature channels. Must be positive.
        feature_resolution : int, optional
            Expected feature resolution for adaptive CBAM kernel sizing. Default: 32.
        stride : int, optional
            Stride for the 3x3 middle convolution. Must be 1 or 2. Default: 1.
        activation : Type[nn.Module], optional
            Activation function class to instantiate. Default: nn.LeakyReLU.
        norm_layer : Type[nn.Module], optional
            Normalization layer class. Default: nn.GroupNorm.
        bottleneck_ratio : int, optional
            Channel expansion ratio for bottleneck width. Must be positive. Default: 4.
        stochastic_drop_rate : float, optional
            Drop probability for stochastic depth. Must be in [0.0, 1.0). Default: 0.05.
        norm_groups : int, optional
            Number of groups for GroupNorm. If None, adaptive value is used. Default: None.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride

        # Calculate bottleneck channels and norm groups
        self.bottleneck_channels = max(out_channels // bottleneck_ratio, 16)
        self.norm_groups = self._get_norm_groups(norm_groups, out_channels)

        # Build layers
        self._build_skip_connection()
        self._build_bottleneck_layers(norm_layer)

        # Store activation function
        self.activation_fn = activation()

        # Attention and regularization modules
        self.cbam_attention = CBAM(
            out_channels, feature_resolution=feature_resolution
        )
        self.stochastic_depth = StochasticDepth(
            stochastic_drop_rate, drop_mode="row"
        )

        # Initialize weights
        self._init_weights()

    def _get_norm_groups(self, norm_groups: int | None, out_channels: int) -> int:
        """Compute adaptive norm groups from output channel count."""
        if norm_groups is None:
            return min(8, max(1, out_channels // 16))
        return norm_groups

    def _build_skip_connection(self) -> None:
        """Build shortcut connection for residual path."""
        needs_projection = self.stride != 1 or self.in_channels != self.out_channels
        if needs_projection:
            self.skip_connection = nn.Conv2d(
                self.in_channels,
                self.out_channels,
                kernel_size=1,
                stride=self.stride,
                bias=False,
            )
        else:
            self.skip_connection = nn.Identity()

    def _build_bottleneck_layers(self, norm_layer: type[nn.Module]) -> None:
        """Build pre-activation bottleneck layers: norm-act-conv."""
        # First block: norm -> act -> 1x1 conv (downsample channels)
        self.norm_1 = self._create_norm_layer(norm_layer, self.in_channels)
        self.conv_1 = nn.Conv2d(
            self.in_channels, self.bottleneck_channels, kernel_size=1, bias=False
        )

        # Second block: norm -> act -> 3x3 conv (spatial processing)
        self.norm_2 = self._create_norm_layer(norm_layer, self.bottleneck_channels)
        self.conv_2 = nn.Conv2d(
            self.bottleneck_channels,
            self.bottleneck_channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            bias=False,
        )

        # Third block: norm -> act -> 1x1 conv (upsample channels)
        self.norm_3 = self._create_norm_layer(norm_layer, self.bottleneck_channels)
        self.conv_3 = nn.Conv2d(
            self.bottleneck_channels, self.out_channels, kernel_size=1, bias=False
        )

    def _create_norm_layer(
        self, norm_layer_type: type[nn.Module], num_channels: int
    ) -> nn.Module:
        """Create normalization layer with adaptive group count."""
        if norm_layer_type == nn.GroupNorm:
            effective_groups = min(self.norm_groups, num_channels)
            while num_channels % effective_groups != 0 and effective_groups > 1:
                effective_groups -= 1
            return norm_layer_type(effective_groups, num_channels)
        else:
            return norm_layer_type(num_channels)

    def _init_weights(self) -> None:
        """Initialize all conv layers with Kaiming normal."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pass input through CBAM residual block with attention and stochastic depth.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor. Shape: (B, C_in, H, W).

        Returns
        -------
        torch.Tensor
            Output features after residual connection. Shape: (B, C_out, H', W').

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        # Store identity for residual connection
        skip_output = self.skip_connection(x)

        # Pre-activation bottleneck path
        out = self.conv_1(
            self.activation_fn(self.norm_1(x))
        )  # (B, C_in, H, W) -> (B, bottleneck, H, W)
        out = self.conv_2(
            self.activation_fn(self.norm_2(out))
        )  # (B, bottleneck, H, W) -> (B, bottleneck, H', W')
        out = self.conv_3(
            self.activation_fn(self.norm_3(out))
        )  # (B, bottleneck, H', W') -> (B, C_out, H', W')

        # Apply CBAM attention
        out = self.cbam_attention(out)

        # Apply stochastic depth regularization
        out = self.stochastic_depth(out)

        # Residual connection
        return skip_output + out
