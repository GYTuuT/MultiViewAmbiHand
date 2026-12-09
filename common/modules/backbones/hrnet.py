"""
High Resolution Network (HRNet) without classification head.

This module implements the High Resolution Network (HRNet) architecture for computer vision tasks.
HRNet maintains high-resolution representations through the whole process by exchanging
information across resolutions repeatedly.

copy from: https://github.com/HRNet/HRNet-Image-Classification

"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import torch
import torch._utils
import torch.nn as nn

from .checkpoint_paths import hrnet_checkpoint_paths


def create_hrnet_config(widening_factor: int) -> dict[str, Any]:
    """
    Create HRNet configuration based on the widening factor.

    Args:
        widening_factor (int): The widening factor for the network (18, 32, or 48)

    Returns:
        Dict[str, Any]: HRNet configuration dictionary
    """
    # Base configuration that is common to all variants
    base_config = {
        "STAGE1": {
            "NUM_MODULES": 1,
            "NUM_BRANCHES": 1,
            "BLOCK": "BOTTLENECK",
            "NUM_BLOCKS": [4],
            "NUM_CHANNELS": [64],
            "FUSE_METHOD": "SUM",
        },
        "STAGE2": {
            "NUM_MODULES": 1,
            "NUM_BRANCHES": 2,
            "BLOCK": "BASIC",
            "NUM_BLOCKS": [4, 4],
            "FUSE_METHOD": "SUM",
        },
        "STAGE3": {
            "NUM_MODULES": 4,
            "NUM_BRANCHES": 3,
            "BLOCK": "BASIC",
            "NUM_BLOCKS": [4, 4, 4],
            "FUSE_METHOD": "SUM",
        },
        "STAGE4": {
            "NUM_MODULES": 3,
            "NUM_BRANCHES": 4,
            "BLOCK": "BASIC",
            "NUM_BLOCKS": [4, 4, 4, 4],
            "FUSE_METHOD": "SUM",
        },
        "PRETRAINED_PATH": None,
    }

    # Set channels based on widening factor
    if widening_factor == 18:
        base_config["STAGE2"]["NUM_CHANNELS"] = [18, 36]
        base_config["STAGE3"]["NUM_CHANNELS"] = [18, 36, 72]
        base_config["STAGE4"]["NUM_CHANNELS"] = [18, 36, 72, 144]
        base_config["PRETRAINED_PATH"] = None
    elif widening_factor == 32:
        base_config["STAGE2"]["NUM_CHANNELS"] = [32, 64]
        base_config["STAGE3"]["NUM_CHANNELS"] = [32, 64, 128]
        base_config["STAGE4"]["NUM_CHANNELS"] = [32, 64, 128, 256]
        base_config["PRETRAINED_PATH"] = hrnet_checkpoint_paths.get("hrnetv2_w32")
    elif widening_factor == 48:
        base_config["STAGE2"]["NUM_CHANNELS"] = [48, 96]
        base_config["STAGE3"]["NUM_CHANNELS"] = [48, 96, 192]
        base_config["STAGE4"]["NUM_CHANNELS"] = [48, 96, 192, 384]
        base_config["PRETRAINED_PATH"] = None
    elif widening_factor == 64:
        base_config["STAGE2"]["NUM_CHANNELS"] = [64, 128]
        base_config["STAGE3"]["NUM_CHANNELS"] = [64, 128, 256]
        base_config["STAGE4"]["NUM_CHANNELS"] = [64, 128, 256, 512]
        base_config["PRETRAINED_PATH"] = None
    else:
        raise ValueError(
            f"Invalid widening factor: {widening_factor}. Must be 18, 32, 48, or 64."
        )

    return base_config


# HRNet configuration dictionary
HRNET_CONFIGS = {
    "W18": create_hrnet_config(18),
    "W32": create_hrnet_config(32),
    "W48": create_hrnet_config(48),
    "W64": create_hrnet_config(64),
}

BN_MOMENTUM = 0.1


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """
    3x3 convolution with padding

    Args:
        in_planes (int): Number of input channels
        out_planes (int): Number of output channels
        stride (int): Stride of the convolution. Default: 1

    Returns:
        nn.Conv2d: 3x3 convolutional layer
    """
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False
    )


class BasicBlock(nn.Module):
    """
    Basic Residual Block for ResNet.
    """

    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ):
        """
        Initialize BasicBlock.

        Args:
            inplanes (int): Number of input channels
            planes (int): Number of output channels in the first convolution layer
            stride (int): Stride of the first convolution layer. Default: 1
            downsample (Optional[nn.Module]): Downsample layer for shortcut connection. Default: None
        """
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of BasicBlock.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, inplanes, height, width)

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, planes, height', width')
        """
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    """
    Bottleneck Residual Block for ResNet.
    """

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ):
        """
        Initialize Bottleneck block.

        Args:
            inplanes (int): Number of input channels
            planes (int): Number of intermediate channels
            stride (int): Stride of the 3x3 convolution layer. Default: 1
            downsample (Optional[nn.Module]): Downsample layer for shortcut connection. Default: None
        """
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(
            planes, planes * self.expansion, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(planes * self.expansion, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of Bottleneck block.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, inplanes, height, width)

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, planes * expansion, height', width')
        """
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class HighResolutionModule(nn.Module):
    """
    High Resolution Module for HRNet.
    """

    def __init__(
        self,
        num_branches: int,
        blocks: type[BasicBlock | Bottleneck],
        num_blocks: list[int],
        num_inchannels: list[int],
        num_channels: list[int],
        fuse_method: str,
        multi_scale_output: bool = True,
    ):
        """
        Initialize HighResolutionModule.

        Args:
            num_branches (int): Number of parallel branches
            blocks (Type[Union[BasicBlock, Bottleneck]]): Type of residual block to use
            num_blocks (List[int]): Number of blocks in each branch
            num_inchannels (List[int]): Number of input channels for each branch
            num_channels (List[int]): Number of output channels for each branch
            fuse_method (str): Method for fusing features from different branches
            multi_scale_output (bool): Whether to output multi-scale features. Default: True
        """
        super().__init__()
        self._check_branches(
            num_branches, blocks, num_blocks, num_inchannels, num_channels
        )

        self.num_inchannels: list[int] = num_inchannels
        self.fuse_method = fuse_method
        self.num_branches = num_branches

        self.multi_scale_output = multi_scale_output

        self.branches = self._make_branches(
            num_branches, blocks, num_blocks, num_channels
        )
        self.fuse_layers: nn.ModuleList | None = self._make_fuse_layers()
        self.relu = nn.ReLU(False)

    def _check_branches(
        self,
        num_branches: int,
        blocks: type[BasicBlock | Bottleneck],
        num_blocks: list[int],
        num_inchannels: list[int],
        num_channels: list[int],
    ) -> None:
        """
        Check if the configuration of branches is valid.

        Args:
            num_branches (int): Number of branches
            blocks (Type[Union[BasicBlock, Bottleneck]]): Type of residual block to use
            num_blocks (List[int]): Number of blocks in each branch
            num_inchannels (List[int]): Number of input channels for each branch
            num_channels (List[int]): Number of output channels for each branch

        Raises:
            ValueError: If the configuration is invalid
        """
        if num_branches != len(num_blocks):
            error_msg = (
                f"NUM_BRANCHES({num_branches}) <> NUM_BLOCKS({len(num_blocks)})"
            )
            print(error_msg)
            raise ValueError(error_msg)

        if num_branches != len(num_channels):
            error_msg = (
                f"NUM_BRANCHES({num_branches}) <> NUM_CHANNELS({len(num_channels)})"
            )
            print(error_msg)
            raise ValueError(error_msg)

        if num_branches != len(num_inchannels):
            error_msg = f"NUM_BRANCHES({num_branches}) <> NUM_INCHANNELS({len(num_inchannels)})"
            print(error_msg)
            raise ValueError(error_msg)

    def _make_one_branch(
        self,
        branch_index: int,
        block: type[BasicBlock | Bottleneck],
        num_blocks: list[int],
        num_channels: list[int],
        stride: int = 1,
    ) -> nn.Sequential:
        """
        Create one branch of high resolution module.

        Args:
            branch_index (int): Index of branch to create
            block (Type[Union[BasicBlock, Bottleneck]]): Type of residual block to use
            num_blocks (List[int]): Number of blocks in each branch
            num_channels (List[int]): Number of output channels for each branch
            stride (int): Stride for first block. Default: 1

        Returns:
            nn.Sequential: Sequential module containing blocks for branch
        """
        downsample = None
        if (
            stride != 1
            or self.num_inchannels[branch_index]
            != num_channels[branch_index] * block.expansion
        ):
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.num_inchannels[branch_index],
                    num_channels[branch_index] * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(
                    num_channels[branch_index] * block.expansion,
                    momentum=BN_MOMENTUM,
                ),
            )

        layers = []
        layers.append(
            block(
                self.num_inchannels[branch_index],
                num_channels[branch_index],
                stride,
                downsample,
            )
        )
        self.num_inchannels[branch_index] = (
            num_channels[branch_index] * block.expansion
        )
        for i in range(1, num_blocks[branch_index]):
            layers.append(
                block(self.num_inchannels[branch_index], num_channels[branch_index])
            )

        return nn.Sequential(*layers)

    def _make_branches(
        self,
        num_branches: int,
        block: type[BasicBlock | Bottleneck],
        num_blocks: list[int],
        num_channels: list[int],
    ) -> nn.ModuleList:
        """
        Create all branches of the high resolution module.

        Args:
            num_branches (int): Number of branches to create
            block (Type[Union[BasicBlock, Bottleneck]]): Type of residual block to use
            num_blocks (List[int]): Number of blocks in each branch
            num_channels (List[int]): Number of output channels for each branch

        Returns:
            nn.ModuleList: Module list containing all branches
        """
        branches = []

        for i in range(num_branches):
            branches.append(
                self._make_one_branch(i, block, num_blocks, num_channels)
            )

        return nn.ModuleList(branches)

    def _make_fuse_layers(self) -> nn.ModuleList | None:
        """
        Create the feature fusion layers that combine information from different branches.

        Returns:
            Optional[nn.ModuleList]: Module list containing fusion layers, or None if there's only one branch
        """
        if self.num_branches == 1:
            return None

        num_branches = self.num_branches
        num_inchannels = self.num_inchannels
        fuse_layers = []
        for i in range(num_branches if self.multi_scale_output else 1):
            fuse_layer = []
            for j in range(num_branches):
                if j > i:
                    fuse_layer.append(
                        nn.Sequential(
                            nn.Conv2d(
                                num_inchannels[j],
                                num_inchannels[i],
                                1,
                                1,
                                0,
                                bias=False,
                            ),
                            nn.BatchNorm2d(num_inchannels[i], momentum=BN_MOMENTUM),
                            nn.Upsample(scale_factor=2 ** (j - i), mode="nearest"),
                        )
                    )
                elif j == i:
                    fuse_layer.append(None)
                else:
                    conv3x3s = []
                    for k in range(i - j):
                        if k == i - j - 1:
                            num_outchannels_conv3x3 = num_inchannels[i]
                            conv3x3s.append(
                                nn.Sequential(
                                    nn.Conv2d(
                                        num_inchannels[j],
                                        num_outchannels_conv3x3,
                                        3,
                                        2,
                                        1,
                                        bias=False,
                                    ),
                                    nn.BatchNorm2d(
                                        num_outchannels_conv3x3, momentum=BN_MOMENTUM
                                    ),
                                )
                            )
                        else:
                            num_outchannels_conv3x3 = num_inchannels[j]
                            conv3x3s.append(
                                nn.Sequential(
                                    nn.Conv2d(
                                        num_inchannels[j],
                                        num_outchannels_conv3x3,
                                        3,
                                        2,
                                        1,
                                        bias=False,
                                    ),
                                    nn.BatchNorm2d(
                                        num_outchannels_conv3x3, momentum=BN_MOMENTUM
                                    ),
                                    nn.ReLU(False),
                                )
                            )
                    fuse_layer.append(nn.Sequential(*conv3x3s))
            fuse_layers.append(nn.ModuleList(fuse_layer))

        return nn.ModuleList(fuse_layers)

    def get_num_inchannels(self) -> list[int]:
        """
        Get the number of input channels for each branch.

        Returns:
            List[int]: Number of input channels for each branch
        """
        return self.num_inchannels

    def forward(self, x: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Forward pass of HighResolutionModule.

        Args:
            x (List[torch.Tensor]): List of input tensors, one for each branch

        Returns:
            List[torch.Tensor]: List of output tensors after processing and fusion
        """
        if self.num_branches == 1:
            return [self.branches[0](x[0])]

        for i in range(self.num_branches):
            x[i] = self.branches[i](x[i])

        if self.fuse_layers is None:
            return x

        x_fuse = []
        for i in range(len(self.fuse_layers)):
            y = x[0] if i == 0 else self.fuse_layers[i][0](x[0])  # type: ignore
            for j in range(1, self.num_branches):
                if i == j:
                    y = y + x[j]
                else:
                    fuse_layer = self.fuse_layers[i][j]  # type: ignore
                    if fuse_layer is not None:
                        y = y + fuse_layer(x[j])
            x_fuse.append(self.relu(y))

        return x_fuse


blocks_dict = {"BASIC": BasicBlock, "BOTTLENECK": Bottleneck}


class HighResolutionNet(nn.Module):
    """
    High Resolution Network (HRNet) for image classification.
    """

    def __init__(self, cfg_type: str = "W32", pretrained: bool = True, **kwargs):
        """
        Initialize HighResolutionNet.

        Args:
            cfg_type (str): Configuration type for the model. Options: 'W18', 'W32', 'W48'.
                          Default: 'W32'
            **kwargs: Additional keyword arguments
        """
        super().__init__()

        # Get configuration based on cfg_type
        if cfg_type not in HRNET_CONFIGS:
            raise ValueError(
                f"Invalid cfg_type: {cfg_type}. Must be one of {list(HRNET_CONFIGS.keys())}"
            )

        cfg = HRNET_CONFIGS[cfg_type]

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(
            64, 64, kernel_size=3, stride=2, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)

        self.stage1_cfg = cfg["STAGE1"]
        num_channels = self.stage1_cfg["NUM_CHANNELS"][0]
        block = blocks_dict[self.stage1_cfg["BLOCK"]]
        num_blocks = self.stage1_cfg["NUM_BLOCKS"][0]
        self.layer1 = self._make_layer(block, 64, num_channels, num_blocks)
        stage1_out_channel = block.expansion * num_channels

        self.stage2_cfg = cfg["STAGE2"]
        num_channels = self.stage2_cfg["NUM_CHANNELS"]
        block = blocks_dict[self.stage2_cfg["BLOCK"]]
        num_channels = [
            num_channels[i] * block.expansion for i in range(len(num_channels))
        ]
        self.transition1 = self._make_transition_layer(
            [stage1_out_channel], num_channels
        )
        self.stage2, pre_stage_channels = self._make_stage(
            self.stage2_cfg, num_channels
        )

        self.stage3_cfg = cfg["STAGE3"]
        num_channels = self.stage3_cfg["NUM_CHANNELS"]
        block = blocks_dict[self.stage3_cfg["BLOCK"]]
        num_channels = [
            num_channels[i] * block.expansion for i in range(len(num_channels))
        ]
        self.transition2 = self._make_transition_layer(
            pre_stage_channels, num_channels
        )
        self.stage3, pre_stage_channels = self._make_stage(
            self.stage3_cfg, num_channels
        )

        self.stage4_cfg = cfg["STAGE4"]
        num_channels = self.stage4_cfg["NUM_CHANNELS"]
        block = blocks_dict[self.stage4_cfg["BLOCK"]]
        num_channels = [
            num_channels[i] * block.expansion for i in range(len(num_channels))
        ]
        self.transition3 = self._make_transition_layer(
            pre_stage_channels, num_channels
        )
        self.stage4, pre_stage_channels = self._make_stage(
            self.stage4_cfg, num_channels, multi_scale_output=True
        )

        if pretrained:
            if cfg["PRETRAINED_PATH"] is not None:
                self.init_weights(cfg["PRETRAINED_PATH"])
            else:
                self.init_weights()
                warnings.warn(
                    "Pretrained path is None. Model weights are initialized randomly."
                )

    def _make_head(
        self, pre_stage_channels: list[int]
    ) -> tuple[nn.ModuleList, nn.ModuleList, nn.Sequential]:
        """
        Create the classification head of the network.

        Args:
            pre_stage_channels (List[int]): Number of channels from the previous stage

        Returns:
            Tuple[nn.ModuleList, nn.ModuleList, nn.Sequential]:
                - Increasing modules to increase channel count
                - Downsampling modules to combine features
                - Final layer for feature extraction
        """
        head_block = Bottleneck
        head_channels = [32, 64, 128, 256]

        # Increasing the #channels on each resolution
        # from C, 2C, 4C, 8C to 128, 256, 512, 1024
        incre_modules = []
        for i, channels in enumerate(pre_stage_channels):
            incre_module = self._make_layer(
                head_block, channels, head_channels[i], 1, stride=1
            )
            incre_modules.append(incre_module)
        incre_modules = nn.ModuleList(incre_modules)

        # downsampling modules
        downsamp_modules = []
        for i in range(len(pre_stage_channels) - 1):
            in_channels = head_channels[i] * head_block.expansion
            out_channels = head_channels[i + 1] * head_block.expansion

            downsamp_module = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                ),
                nn.BatchNorm2d(out_channels, momentum=BN_MOMENTUM),
                nn.ReLU(inplace=True),
            )

            downsamp_modules.append(downsamp_module)
        downsamp_modules = nn.ModuleList(downsamp_modules)

        final_layer = nn.Sequential(
            nn.Conv2d(
                in_channels=head_channels[3] * head_block.expansion,
                out_channels=2048,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
            nn.BatchNorm2d(2048, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
        )

        return incre_modules, downsamp_modules, final_layer

    def _make_transition_layer(
        self, num_channels_pre_layer: list[int], num_channels_cur_layer: list[int]
    ) -> nn.ModuleList:
        """
        Create transition layers between stages.

        Args:
            num_channels_pre_layer (List[int]): Number of channels in previous stage
            num_channels_cur_layer (List[int]): Number of channels in current stage

        Returns:
            nn.ModuleList: Module list containing transition layers
        """
        num_branches_cur = len(num_channels_cur_layer)
        num_branches_pre = len(num_channels_pre_layer)

        transition_layers = []
        for i in range(num_branches_cur):
            if i < num_branches_pre:
                if num_channels_cur_layer[i] != num_channels_pre_layer[i]:
                    transition_layers.append(
                        nn.Sequential(
                            nn.Conv2d(
                                num_channels_pre_layer[i],
                                num_channels_cur_layer[i],
                                3,
                                1,
                                1,
                                bias=False,
                            ),
                            nn.BatchNorm2d(
                                num_channels_cur_layer[i], momentum=BN_MOMENTUM
                            ),
                            nn.ReLU(inplace=True),
                        )
                    )
                else:
                    transition_layers.append(None)
            else:
                conv3x3s = []
                for j in range(i + 1 - num_branches_pre):
                    inchannels = num_channels_pre_layer[-1]
                    outchannels = (
                        num_channels_cur_layer[i]
                        if j == i - num_branches_pre
                        else inchannels
                    )
                    conv3x3s.append(
                        nn.Sequential(
                            nn.Conv2d(inchannels, outchannels, 3, 2, 1, bias=False),
                            nn.BatchNorm2d(outchannels, momentum=BN_MOMENTUM),
                            nn.ReLU(inplace=True),
                        )
                    )
                transition_layers.append(nn.Sequential(*conv3x3s))

        return nn.ModuleList(transition_layers)

    def _make_layer(
        self,
        block: type[BasicBlock | Bottleneck],
        inplanes: int,
        planes: int,
        blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        """
        Create a layer consisting of multiple residual blocks.

        Args:
            block (Type[Union[BasicBlock, Bottleneck]]): Type of residual block to use
            inplanes (int): Number of input channels
            planes (int): Number of output channels for each block
            blocks (int): Number of blocks in the layer
            stride (int): Stride for the first block. Default: 1

        Returns:
            nn.Sequential: Sequential module containing the blocks
        """
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM),
            )

        layers = []
        layers.append(block(inplanes, planes, stride, downsample))
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(inplanes, planes))

        return nn.Sequential(*layers)

    def _make_stage(
        self,
        layer_config: dict[str, Any],
        num_inchannels: list[int],
        multi_scale_output: bool = True,
    ) -> tuple[nn.Sequential, list[int]]:
        """
        Create a stage consisting of multiple high resolution modules.

        Args:
            layer_config (Dict[str, Any]): Configuration dictionary for the stage
            num_inchannels (List[int]): Number of input channels for each branch
            multi_scale_output (bool): Whether to output multi-scale features. Default: True

        Returns:
            Tuple[nn.Sequential, List[int]]:
                - Sequential module containing all high resolution modules
                - Updated number of input channels for next stage
        """
        num_modules = layer_config["NUM_MODULES"]
        num_branches = layer_config["NUM_BRANCHES"]
        num_blocks = layer_config["NUM_BLOCKS"]
        num_channels = layer_config["NUM_CHANNELS"]
        block = blocks_dict[layer_config["BLOCK"]]
        fuse_method = layer_config["FUSE_METHOD"]

        modules = []
        for i in range(num_modules):
            # multi_scale_output is only used last module
            if not multi_scale_output and i == num_modules - 1:
                reset_multi_scale_output = False
            else:
                reset_multi_scale_output = True

            modules.append(
                HighResolutionModule(
                    num_branches,
                    block,
                    num_blocks,
                    num_inchannels,
                    num_channels,
                    fuse_method,
                    reset_multi_scale_output,
                )
            )
            num_inchannels = modules[-1].get_num_inchannels()

        return nn.Sequential(*modules), num_inchannels

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of HighResolutionNet.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, height, width)

        Returns:
            torch.Tensor: Output classification logits of shape (batch_size, num_classes)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.layer1(x)

        x_list = []
        for i in range(self.stage2_cfg["NUM_BRANCHES"]):
            if self.transition1[i] is not None:
                x_list.append(self.transition1[i](x))
            else:
                x_list.append(x)
        y_list = self.stage2(x_list)

        x_list = []
        for i in range(self.stage3_cfg["NUM_BRANCHES"]):
            if self.transition2[i] is not None:
                x_list.append(self.transition2[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        y_list = self.stage3(x_list)

        x_list = []
        for i in range(self.stage4_cfg["NUM_BRANCHES"]):
            if self.transition3[i] is not None:
                x_list.append(self.transition3[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        y_list = self.stage4(x_list)

        return y_list

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)

    def init_weights(self, pretrained: str = "") -> None:
        """
        Initialize network weights.

        Args:
            pretrained (str): Path to pretrained model file. Default: ''
        """
        # Initialize weights for convolutional and batch normalization layers
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Load pretrained weights if a valid path is provided
        if os.path.isfile(pretrained):
            pretrained_dict = torch.load(pretrained)
            model_dict = self.state_dict()
            # Filter out unnecessary keys
            pretrained_dict = {
                k: v for k, v in pretrained_dict.items() if k in model_dict.keys()
            }
            model_dict.update(pretrained_dict)
            self.load_state_dict(model_dict)


if __name__ == "__main__":
    # Simple test to verify the HRNet implementation
    import torch

    model = HighResolutionNet(cfg_type="W64")
    image = torch.randn(1, 3, 256, 256)

    model.train()
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {num_params}")

    model.eval()
    output = model(image)

    for i, out in enumerate(output):
        print(f"Output from branch {i}: shape = {out.shape}")
