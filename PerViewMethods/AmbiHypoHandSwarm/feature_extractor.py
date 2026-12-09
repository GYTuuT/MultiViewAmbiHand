"""Extract the spatial DINOv3 features shared by both Swarm network designs."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from common.modules import (
    DinoVisionTransformer,
    vit_base_16,
    vit_huge_16_plus,
    vit_large_16,
    vit_small_16,
    vit_small_16_plus,
)
from common.modules.backbones import ViTPretrainedBackboneSource

BackboneType = Literal[
    "vit_small", "vit_small_plus", "vit_base", "vit_large", "vit_huge_plus"
]


@dataclass
class ImageFeatures:
    """Aligned token and map views of the same selected backbone layers.

    Attributes
    ----------
    tokens : list of Tensor
        Spatial patch sequences (B, Hp*Wp, Dv), ordered by increasing block
        depth. Each sequence follows row-major patch order.
    maps : list of Tensor
        The matching spatial maps of shape (B, Dv, Hp, Wp).
    grid : tuple of int
        Common patch grid height and width (Hp, Wp) for all selected layers.
    """

    tokens: list[Tensor]
    maps: list[Tensor]
    grid: tuple[int, int]


class DinoV3FeatureExtractor(nn.Module):
    """Expose the same DINOv3 patches as sequences and spatial feature maps."""

    def __init__(self, backbone: DinoVisionTransformer, layer_ids: tuple[int, ...]):
        super().__init__()
        self.backbone = backbone
        self.width = backbone.embed_dim
        blocks = range(len(backbone.blocks))
        self.layer_ids = tuple(blocks[index] for index in layer_ids)
        if tuple(sorted(set(self.layer_ids))) != self.layer_ids:
            raise ValueError(
                "feature_layer_ids must select distinct layers in increasing depth order"
            )
        self.mean: Tensor
        self.std: Tensor
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Set gradients on DINOv3 parameters feeding the selected layers.

        Blocks after the deepest selected layer are outside the loss graph.
        Keeping them frozen allows DDP to use its default reducer.
        """
        self.backbone.requires_grad_(trainable)
        for block in self.backbone.blocks[self.layer_ids[-1] + 1 :]:
            block.requires_grad_(False)

    def forward(self, crop_rgb: Tensor) -> ImageFeatures:
        """Normalize RGB crops (B, 3, H, W) in [0, 1] and return ImageFeatures.

        The backbone supplies normalized hidden states. Only spatial patch
        features are kept so the sequence can be reshaped into a raster map.
        """
        backbone_features = self.backbone.get_intermediate_layers(
            (crop_rgb - self.mean) / self.std, layer_ids=self.layer_ids
        )
        patch_tokens_by_level = [
            level.patch_tokens for level in backbone_features.layers
        ]
        patch_grid_hw = backbone_features.patch_grid_size
        patch_maps_by_level = [
            patch_tokens.transpose(1, 2).unflatten(-1, patch_grid_hw)
            for patch_tokens in patch_tokens_by_level
        ]
        return ImageFeatures(
            patch_tokens_by_level, patch_maps_by_level, patch_grid_hw
        )


def create_feature_extractor(
    backbone_type: BackboneType,
    pretrained_backbone_source: ViTPretrainedBackboneSource | None,
    feature_layer_ids: tuple[int, ...],
    freeze_backbone: bool,
) -> DinoV3FeatureExtractor:
    """Build a spatial extractor with optional locally sourced backbone weights.

    Layer indices follow Python indexing and select distinct blocks in
    increasing depth order. Freezing the backbone disables parameter gradients.
    """
    constructors = {
        "vit_small": vit_small_16,
        "vit_small_plus": vit_small_16_plus,
        "vit_base": vit_base_16,
        "vit_large": vit_large_16,
        "vit_huge_plus": vit_huge_16_plus,
    }
    backbone = constructors[backbone_type](
        pretrained_backbone_source=pretrained_backbone_source
    )
    extractor = DinoV3FeatureExtractor(backbone, feature_layer_ids)
    extractor.set_backbone_trainable(not freeze_backbone)
    return extractor
