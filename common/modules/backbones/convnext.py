# Copy and Modified (delete the head) from https://github.com/facebookresearch/ConvNeXt-V2/tree/main

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.drop import DropPath
from timm.layers.weight_init import trunc_normal_

from .checkpoint_paths import convnext_checkpoint_paths


class LayerNorm(nn.Module):
    """Layer normalization supporting both channels_last and channels_first formats.

    Standard PyTorch LayerNorm only supports channels_last format (BHWC).
    This module extends support to channels_first format (BCHW) for convolutional
    feature maps without requiring permute operations.

    Attributes
    ----------
    weight : nn.Parameter
        Learnable scale parameter. Shape=(normalized_shape,).
    bias : nn.Parameter
        Learnable shift parameter. Shape=(normalized_shape,).
    eps : float
        Small constant for numerical stability.
    data_format : str
        Either "channels_last" or "channels_first".
    normalized_shape : tuple
        Shape of the normalized dimensions.

    Examples
    --------
    >>> norm = LayerNorm(96, data_format="channels_first")
    >>> x = torch.randn(2, 96, 56, 56)
    >>> out = norm(x)  # Works directly on BCHW tensors
    """

    def __init__(
        self,
        normalized_shape: int,
        eps: float = 1e-6,
        data_format: str = "channels_last",
    ) -> None:
        """Initialize LayerNorm module.

        Parameters
        ----------
        normalized_shape : int
            Number of channels to normalize over.
        eps : float, optional
            Epsilon for numerical stability in division. Default: 1e-6.
        data_format : str, optional
            Input tensor format, either "channels_last" (BHWC) or "channels_first" (BCHW).
            Default: "channels_last".

        Raises
        ------
        NotImplementedError
            If `data_format` is not "channels_last" or "channels_first".
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply layer normalization to input tensor.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor. Shape: (B, H, W, C) if channels_last,
            or (B, C, H, W) if channels_first.

        Returns
        -------
        torch.Tensor
            Normalized tensor with same shape as input.

        Raises
        ------
        RuntimeError
            If `data_format` is invalid (should not happen after constructor validation).
        """
        if self.data_format == "channels_last":
            return F.layer_norm(
                x, self.normalized_shape, self.weight, self.bias, self.eps
            )
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x
        else:
            raise RuntimeError(f"Invalid data_format: {self.data_format}")


class GRN(nn.Module):
    """Global Response Normalization layer from ConvNeXt V2.

    GRN normalizes features by their global L2 norm across spatial dimensions,
    then applies learned scale (gamma) and shift (beta) parameters. This helps
    the network focus on informative features while suppressing noise.

    Attributes
    ----------
    gamma : nn.Parameter
        Learnable scale parameter initialized to zeros. Shape=(1, dim).
    beta : nn.Parameter
        Learnable shift parameter initialized to zeros. Shape=(1, dim).

    Examples
    --------
    >>> grn = GRN(dim=384)
    >>> x = torch.randn(2, 14, 14, 384)  # channels_last format
    >>> out = grn(x)
    """

    def __init__(self, dim: int) -> None:
        """Initialize GRN layer.

        Parameters
        ----------
        dim : int
            Number of feature channels. Must be positive.
        """
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim))
        self.beta = nn.Parameter(torch.zeros(1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply global response normalization.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor in channels_last format. Shape: (B, H, W, C).

        Returns
        -------
        torch.Tensor
            Normalized tensor. Shape: (B, H, W, C).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        Gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x


class Block(nn.Module):
    """ConvNeXt V2 residual block with depthwise separable convolution.

    Implements the core building block of ConvNeXt V2 architecture:
    - 7x7 depthwise convolution for spatial mixing
    - LayerNorm for normalization
    - Two linear layers (1x1 conv equivalent) for channel mixing with 4x expansion
    - GELU activation
    - GRN (Global Response Normalization) for feature recalibration
    - Stochastic depth (drop path) for regularization

    Attributes
    ----------
    dwconv : nn.Conv2d
        Depthwise 7x7 convolution with groups=dim.
    norm : LayerNorm
        Layer normalization in channels_last format.
    pwconv1 : nn.Linear
        Pointwise convolution for channel expansion (dim -> 4*dim).
    act : nn.GELU
        Gaussian Error Linear Unit activation.
    grn : GRN
        Global Response Normalization layer.
    pwconv2 : nn.Linear
        Pointwise convolution for channel reduction (4*dim -> dim).
    drop_path : nn.Module
        DropPath for stochastic depth, or Identity if drop_path=0.

    Examples
    --------
    >>> block = Block(dim=96, drop_path=0.1)
    >>> x = torch.randn(2, 96, 56, 56)
    >>> out = block(x)  # Shape preserved: (2, 96, 56, 56)
    """

    def __init__(self, dim: int, drop_path: float = 0.0) -> None:
        """Initialize ConvNeXt V2 block.

        Parameters
        ----------
        dim : int
            Number of input and output channels. Must be positive.
        drop_path : float, optional
            Stochastic depth rate for regularization. Default: 0.0.
        """
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the residual block.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor. Shape: (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Output feature tensor with residual connection. Shape: (B, C, H, W).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x


class ConvNeXtV2(nn.Module):
    """ConvNeXt V2 backbone for hierarchical feature extraction.

    A pure convolutional architecture that modernizes ResNet with design choices
    from Vision Transformers. Produces multi-scale feature pyramids suitable for
    downstream tasks like detection, segmentation, and pose estimation.

    Architecture:
        - Stem: 4x4 conv with stride 4 (1/4 resolution)
        - Stage 1-3: LayerNorm + 2x2 conv with stride 2, followed by residual blocks
        - Each stage outputs features at progressively lower resolution

    Attributes
    ----------
    depths : list[int]
        Number of residual blocks in each of the 4 stages.
    downsample_layers : nn.ModuleList
        Stem and 3 downsampling layers between stages.
    stages : nn.ModuleList
        Four feature resolution stages, each containing multiple residual blocks.

    Examples
    --------
    >>> model = convnextv2_tiny(pretrained=True)
    >>> x = torch.randn(1, 3, 224, 224)
    >>> features = model.forward_features(x)
    >>> [f.shape for f in features]
    [(1, 96, 56, 56), (1, 192, 28, 28), (1, 384, 14, 14), (1, 768, 7, 7)]
    """

    def __init__(
        self,
        in_chans: int = 3,
        depths: list = [3, 3, 9, 3],
        dims: list = [96, 192, 384, 768],
        drop_path_rate: float = 0.0,
    ) -> None:
        """Initialize ConvNeXt V2 backbone.

        Parameters
        ----------
        in_chans : int, optional
            Number of input image channels. Default: 3 (RGB).
        depths : list[int], optional
            Number of blocks at each stage. Default: [3, 3, 9, 3] (tiny variant).
        dims : list[int], optional
            Feature dimension at each stage. Default: [96, 192, 384, 768].
        drop_path_rate : float, optional
            Maximum stochastic depth rate, linearly scaled across blocks.
            Default: 0.0.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.depths = depths
        self.downsample_layers = nn.ModuleList()
        # Stem: 4x4 conv for initial downsampling
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.downsample_layers.append(stem)

        # Intermediate downsampling layers
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        # Feature resolution stages with stochastic depth
        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[
                    Block(dim=dims[i], drop_path=dp_rates[cur + j])
                    for j in range(depths[i])
                ]
            )
            self.stages.append(stage)
            cur += depths[i]

    def _init_weights(self, m: nn.Module) -> None:
        """Initialize weights using truncated normal distribution."""
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=0.02)
            if hasattr(m, "bias") and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward_features(self, x: torch.Tensor) -> list:
        """Extract multi-scale hierarchical features from input image.

        Parameters
        ----------
        x : torch.Tensor
            Input image tensor. Shape: (B, C, H, W).

        Returns
        -------
        list[torch.Tensor]
            List of 4 feature maps at different scales:
            - features[0]: Shape (B, dims[0], H/4, W/4)
            - features[1]: Shape (B, dims[1], H/8, W/8)
            - features[2]: Shape (B, dims[2], H/16, W/16)
            - features[3]: Shape (B, dims[3], H/32, W/32)

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        features = []

        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            features.append(x.clone())

        return features


def convnextv2_tiny(pretrained: bool = True, **kwargs) -> ConvNeXtV2:
    """Build ConvNeXt V2 Tiny model with optional pretrained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, load pretrained weights from checkpoint. Default: True.
    **kwargs : dict
        Additional arguments passed to ConvNeXtV2 constructor.

    Returns
    -------
    ConvNeXtV2
        ConvNeXt V2 Tiny model with depths=[3,3,9,3] and dims=[96,192,384,768].

    Raises
    ------
    FileNotFoundError
        If pretrained=True and checkpoint file does not exist.
    """
    model = ConvNeXtV2(depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], **kwargs)
    if pretrained:
        state_dict = torch.load(convnext_checkpoint_paths["convnextv2_tiny"])
        model.load_state_dict(state_dict["model"], strict=True)
    return model


def convnextv2_base(pretrained: bool = True, **kwargs) -> ConvNeXtV2:
    """Build ConvNeXt V2 Base model with optional pretrained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, load pretrained weights from checkpoint. Default: True.
    **kwargs : dict
        Additional arguments passed to ConvNeXtV2 constructor.

    Returns
    -------
    ConvNeXtV2
        ConvNeXt V2 Base model with depths=[3,3,27,3] and dims=[128,256,512,1024].

    Raises
    ------
    FileNotFoundError
        If pretrained=True and checkpoint file does not exist.
    """
    model = ConvNeXtV2(depths=[3, 3, 27, 3], dims=[128, 256, 512, 1024], **kwargs)
    if pretrained:
        state_dict = torch.load(convnext_checkpoint_paths["convnextv2_base"])
        model.load_state_dict(state_dict["model"], strict=True)
    return model


if __name__ == "__main__":
    model = convnextv2_tiny(pretrained=True)
    x = torch.randn(1, 3, 256, 256)
    out = model.forward_features(x)
    for i, feature in enumerate(out):
        print(f"Feature {i}: {feature.shape}")
