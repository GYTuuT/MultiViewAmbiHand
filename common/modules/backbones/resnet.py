"""ResNet backbone implementations for feature extraction in vision tasks."""

from collections.abc import Callable
from typing import Any, List, Optional, Type, Union

import torch
import torch.nn as nn
from torch import Tensor

from .checkpoint_paths import resnet_checkpoint_paths


def conv3x3(
    in_planes: int,
    out_planes: int,
    stride: int = 1,
    groups: int = 1,
    dilation: int = 1,
) -> nn.Conv2d:
    """Create a 3x3 convolution with padding for spatial feature extraction.

    Parameters
    ----------
    in_planes : int
        Number of input channels.
    out_planes : int
        Number of output channels.
    stride : int, optional
        Convolution stride. Default: 1.
    groups : int, optional
        Number of groups for grouped convolution. Default: 1.
    dilation : int, optional
        Dilation rate for atrous convolution. Default: 1.

    Returns
    -------
    nn.Conv2d
        3x3 convolution layer without bias.

    Raises
    ------
    None
        This function does not raise any exceptions.
    """
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """Create a 1x1 pointwise convolution for channel dimension transformation.

    Parameters
    ----------
    in_planes : int
        Number of input channels.
    out_planes : int
        Number of output channels.
    stride : int, optional
        Convolution stride. Default: 1.

    Returns
    -------
    nn.Conv2d
        1x1 convolution layer without bias.

    Raises
    ------
    None
        This function does not raise any exceptions.
    """
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    """Basic residual block for shallow ResNets (ResNet-18, ResNet-34).

    Uses two 3x3 convolutions with batch normalization and ReLU activations.
    The residual connection adds the input directly to the output when dimensions match.

    Attributes
    ----------
    expansion : int
        Channel expansion factor. Always 1 for BasicBlock. Shape: N/A. Default: 1.
    conv1 : nn.Conv2d
        First 3x3 convolution layer.
    bn1 : nn.Module
        Batch normalization after first convolution.
    relu : nn.ReLU
        ReLU activation function.
    conv2 : nn.Conv2d
        Second 3x3 convolution layer.
    bn2 : nn.Module
        Batch normalization after second convolution.
    downsample : nn.Module, optional
        Downsampling layer for residual connection when dimensions change.
    stride : int
        Stride value for spatial downsampling.

    Examples
    --------
    >>> block = BasicBlock(64, 64)
    >>> x = torch.randn(1, 64, 56, 56)
    >>> out = block(x)  # Output shape: (1, 64, 56, 56)
    """

    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Callable[..., nn.Module] | None = None,
    ) -> None:
        """Initialize BasicBlock with two convolutional layers.

        Parameters
        ----------
        inplanes : int
            Number of input channels.
        planes : int
            Number of output channels for both convolutions.
        stride : int, optional
            Stride for the first convolution. Default: 1.
        downsample : nn.Module, optional
            Module to downsample identity when stride > 1 or channels differ. Default: None.
        groups : int, optional
            Number of groups for grouped convolution. Must be 1 for BasicBlock. Default: 1.
        base_width : int, optional
            Base width for channel calculation. Must be 64 for BasicBlock. Default: 64.
        dilation : int, optional
            Dilation rate. Must not exceed 1 for BasicBlock. Default: 1.
        norm_layer : callable, optional
            Normalization layer constructor. Default: nn.BatchNorm2d.

        Raises
        ------
        ValueError
            If `groups` is not 1 or `base_width` is not 64.
        NotImplementedError
            If `dilation` is greater than 1.
        """
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")

        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        """Apply residual connection through two 3x3 convolutions.

        Parameters
        ----------
        x : Tensor
            Input feature map. Shape: (B, inplanes, H, W).

        Returns
        -------
        Tensor
            Output feature map. Shape: (B, planes * expansion, H', W').
            H' = H // stride, W' = W // stride.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    """Bottleneck residual block for deep ResNets (ResNet-50, 101, 152).

    Uses 1x1-3x3-1x1 convolution stack to reduce computation while maintaining representational capacity.
    Channel expansion occurs in the final 1x1 convolution (expansion=4).

    Attributes
    ----------
    expansion : int
        Channel expansion factor. Always 4 for Bottleneck. Shape: N/A. Default: 4.
    conv1 : nn.Conv2d
        1x1 convolution for channel reduction.
    bn1 : nn.Module
        Batch normalization after first convolution.
    conv2 : nn.Conv2d
        3x3 convolution for spatial feature extraction.
    bn2 : nn.Module
        Batch normalization after second convolution.
    conv3 : nn.Conv2d
        1x1 convolution for channel expansion.
    bn3 : nn.Module
        Batch normalization after third convolution.
    relu : nn.ReLU
        ReLU activation function.
    downsample : nn.Module, optional
        Downsampling layer for residual connection.
    stride : int
        Stride value for spatial downsampling.

    Examples
    --------
    >>> block = Bottleneck(64, 64)
    >>> x = torch.randn(1, 64, 56, 56)
    >>> out = block(x)  # Output shape: (1, 256, 56, 56) due to expansion=4
    """

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Callable[..., nn.Module] | None = None,
    ) -> None:
        """Initialize Bottleneck block with 1x1-3x3-1x1 convolution stack.

        Parameters
        ----------
        inplanes : int
            Number of input channels.
        planes : int
            Base number of intermediate channels. Final output is planes * expansion.
        stride : int, optional
            Stride for the 3x3 convolution. Default: 1.
        downsample : nn.Module, optional
            Module to downsample identity when needed. Default: None.
        groups : int, optional
            Number of groups for grouped convolution. Default: 1.
        base_width : int, optional
            Base width for wide ResNet variants. Default: 64.
        dilation : int, optional
            Dilation rate for atrous convolution. Default: 1.
        norm_layer : callable, optional
            Normalization layer constructor. Default: nn.BatchNorm2d.

        Raises
        ------
        None
            This constructor does not raise any exceptions.
        """
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups

        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        """Apply residual connection through bottleneck transformation.

        Parameters
        ----------
        x : Tensor
            Input feature map. Shape: (B, inplanes, H, W).

        Returns
        -------
        Tensor
            Output feature map. Shape: (B, planes * expansion, H', W').
            H' = H // stride, W' = W // stride.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    """ResNet backbone for multi-scale feature extraction in vision tasks.

    Supports configurable depth (1-4 layers) and variable block types (BasicBlock/Bottleneck).
    Provides both single-output and multi-scale feature extraction interfaces.

    Attributes
    ----------
    inplanes : int
        Current number of feature channels during layer construction. Shape: N/A.
    dilation : int
        Current dilation rate for atrous convolution. Shape: N/A.
    groups : int
        Number of groups for grouped convolution. Shape: N/A.
    base_width : int
        Base width for wide ResNet variants. Shape: N/A.
    conv1 : nn.Conv2d
        Initial 7x7 convolution with stride 2.
    bn1 : nn.Module
        Batch normalization after initial convolution.
    relu : nn.ReLU
        ReLU activation function.
    maxpool : nn.MaxPool2d
        Initial max pooling layer with stride 2.
    layer1 : nn.Sequential
        First residual layer (256 channels).
    layer2 : nn.Sequential, optional
        Second residual layer (512 channels).
    layer3 : nn.Sequential, optional
        Third residual layer (1024 channels).
    layer4 : nn.Sequential, optional
        Fourth residual layer (2048 channels).
    out_channels : int
        Number of output channels from the final layer.
    layer_depth : int
        Number of residual layers in the network.

    Examples
    --------
    >>> model = resnet50(pretrained=True, depth=4)
    >>> x = torch.randn(1, 3, 224, 224)
    >>> features = model(x)  # Shape: (1, 2048, 7, 7)
    >>> multiscale = model.forward_features(x)  # List of 4 feature maps
    """

    def __init__(
        self,
        block: type[BasicBlock | Bottleneck],
        layers: list[int],
        zero_init_residual: bool = False,
        groups: int = 1,
        width_per_group: int = 64,
        norm_layer: Callable[..., nn.Module] | None = None,
    ) -> None:
        """Initialize ResNet with configurable architecture parameters.

        Parameters
        ----------
        block : type
            Type of residual block to use (BasicBlock or Bottleneck).
        layers : List[int]
            Number of blocks in each layer. Length determines network depth (1-4).
            Common configurations: [3, 4, 6, 3] for ResNet-50.
        zero_init_residual : bool, optional
            If True, zero-initialize last BN in each residual branch for better initial behavior. Default: False.
        groups : int, optional
            Number of groups for grouped convolution. Default: 1.
        width_per_group : int, optional
            Width per group for ResNeXt-style architectures. Default: 64.
        norm_layer : callable, optional
            Normalization layer constructor. Default: nn.BatchNorm2d.

        Raises
        ------
        None
            This constructor does not raise any exceptions.
        """
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        self.groups = groups
        self.base_width = width_per_group

        self.conv1 = nn.Conv2d(
            3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        if len(layers) >= 1:
            self.layer1 = self._make_layer(block, 64, layers[0])
            self.out_channels = 256
        if len(layers) >= 2:
            self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
            self.out_channels = 512
        if len(layers) >= 3:
            self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
            self.out_channels = 1024
        if len(layers) >= 4:
            self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
            self.out_channels = 2048

        self.layer_depth = len(layers)

        self._initialize_weights()

        if zero_init_residual:
            self._zero_init_residual()

    def _initialize_weights(self) -> None:
        """Initialize convolution weights with Kaiming normal and BN with constants."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _zero_init_residual(self) -> None:
        """Zero-initialize last BN in residual branches for identity initialization."""
        for m in self.modules():
            if isinstance(m, Bottleneck):
                nn.init.constant_(m.bn3.weight, 0)  # type: ignore[arg-type]
            elif isinstance(m, BasicBlock):
                nn.init.constant_(m.bn2.weight, 0)  # type: ignore[arg-type]

    def _make_layer(
        self,
        block: type[BasicBlock | Bottleneck],
        planes: int,
        blocks: int,
        stride: int = 1,
        dilate: bool = False,
    ) -> nn.Sequential:
        """Construct a residual layer from multiple sequential blocks."""
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation

        if dilate:
            self.dilation *= stride
            stride = 1

        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(
            block(
                self.inplanes,
                planes,
                stride,
                downsample,
                self.groups,
                self.base_width,
                previous_dilation,
                norm_layer,
            )
        )
        self.inplanes = planes * block.expansion

        for _ in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    groups=self.groups,
                    base_width=self.base_width,
                    dilation=self.dilation,
                    norm_layer=norm_layer,
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Extract features from input images through all residual layers.

        Parameters
        ----------
        x : Tensor
            Input image tensor. Shape: (B, 3, H, W). Typically H=W=224 or 256.

        Returns
        -------
        Tensor
            Output feature map from the final residual layer. Shape: (B, C, H', W').
            For depth=4 with Bottleneck: C=2048, H'=H/32, W'=W/32.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        for idx in range(1, self.layer_depth + 1):
            layer = getattr(self, f"layer{idx}")
            x = layer(x)

        return x

    def forward_features(self, x: Tensor) -> list[Tensor]:
        """Extract multi-scale features from all residual layers for FPN applications.

        Parameters
        ----------
        x : Tensor
            Input image tensor. Shape: (B, 3, H, W). Typically H=W=224 or 256.

        Returns
        -------
        List[Tensor]
            List of feature maps from each residual layer, ordered from shallow to deep.
            For input 256x256 with depth=4:
            - features[0]: (B, 256, 64, 64) from layer1
            - features[1]: (B, 512, 32, 32) from layer2
            - features[2]: (B, 1024, 16, 16) from layer3
            - features[3]: (B, 2048, 8, 8) from layer4

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        features = []
        for idx in range(1, self.layer_depth + 1):
            layer = getattr(self, f"layer{idx}")
            x = layer(x)
            features.append(x.clone())

        return features


def _resnet(
    arch: str,
    block: type[BasicBlock | Bottleneck],
    layers: list[int],
    pretrained: bool,
    **kwargs: Any,
) -> ResNet:
    """Build ResNet model with optional pretrained weights loading."""
    model = ResNet(block, layers, **kwargs)

    if pretrained:
        try:
            pretrained_state_dict = torch.load(
                resnet_checkpoint_paths[arch], map_location="cpu"
            )
            model_state_dict = model.state_dict()

            for k, v in model_state_dict.items():
                if k in pretrained_state_dict:
                    model_state_dict[k] = pretrained_state_dict[k]

            model.load_state_dict(model_state_dict)
        except Exception as e:
            print(f"Warning: Could not load pretrained weights for {arch}: {e}")

    return model


def resnet50(pretrained: bool = False, depth: int = 4, **kwargs: Any) -> ResNet:
    """Construct ResNet-50 model with configurable depth and pretrained weights.

    Parameters
    ----------
    pretrained : bool, optional
        Whether to load ImageNet pretrained weights. Default: False.
    depth : int, optional
        Number of residual layers to include (1-4). Default: 4.
        - depth=1: layer1 only, output 256 channels
        - depth=2: layer1-2, output 512 channels
        - depth=3: layer1-3, output 1024 channels
        - depth=4: full ResNet-50, output 2048 channels
    **kwargs : dict
        Additional arguments passed to ResNet constructor (groups, width_per_group, norm_layer, etc.).

    Returns
    -------
    ResNet
        Configured ResNet-50 model.

    Raises
    ------
    AssertionError
        If `depth` is not within range [1, 4].
    """
    assert 1 <= depth <= 4, f"depth must be between 1 and 4, got {depth}"

    layers = [3, 4, 6, 3][:depth]

    return _resnet("resnet50", Bottleneck, layers, pretrained, **kwargs)
