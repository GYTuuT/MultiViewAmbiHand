"""DINOv3 Vision Transformer backbone factory functions."""

import logging
from typing import Literal

import torch

from ..thirdparty.Dinov3.model import DinoVisionTransformer
from .checkpoint_paths import vit_checkpoint_paths

ViTPretrainedBackboneSource = Literal["dinov3", "lingbotvision"]

__all__ = [
    "DinoVisionTransformer",
    "ViTPretrainedBackboneSource",
    "vit_small_16",
    "vit_small_16_plus",
    "vit_base_16",
    "vit_large_16",
    "vit_huge_16_plus",
]

logger = logging.getLogger("DinoV3_ViT")


def _load_pretrained(
    model: DinoVisionTransformer, name: str, source: ViTPretrainedBackboneSource
) -> None:
    if source not in vit_checkpoint_paths:
        supported_sources = ", ".join(vit_checkpoint_paths)
        raise ValueError(
            f"Unsupported pretrained backbone source {source!r}; "
            f"expected one of: {supported_sources}"
        )

    source_paths = vit_checkpoint_paths[source]
    if name not in source_paths:
        supported_models = ", ".join(source_paths)
        raise ValueError(
            f"Pretrained backbone source {source!r} has no weights for {name!r}; "
            f"supported models: {supported_models}"
        )

    path = source_paths[name]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state_dict = checkpoint["model"] if source == "lingbotvision" else checkpoint
    if model.condition_tokens is not None:
        state_dict.setdefault("condition_tokens", model.condition_tokens.detach())
    model.load_state_dict(state_dict, strict=True)
    logger.info(f"Loaded {source} pretrained weights from {path}")


def vit_small_16(
    pretrained_backbone_source: ViTPretrainedBackboneSource | None = "dinov3",
    **kwargs,
):
    """Small ViT with 16x16 patches and MLP FFN (embed_dim=384, depth=12, heads=6)."""
    model = DinoVisionTransformer(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=384,
        depth=12,
        num_heads=6,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-05,
        norm_layer="layernorm",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        **kwargs,
    )
    if pretrained_backbone_source is not None:
        _load_pretrained(model, "vit_small_16", pretrained_backbone_source)
    return model


def vit_small_16_plus(
    pretrained_backbone_source: ViTPretrainedBackboneSource | None = "dinov3",
    **kwargs,
):
    """Small ViT with 16x16 patches and SwiGLU FFN (embed_dim=384, depth=12, heads=6)."""
    model = DinoVisionTransformer(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=384,
        depth=12,
        num_heads=6,
        ffn_ratio=6,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-05,
        norm_layer="layernorm",
        ffn_layer="swiglu",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        **kwargs,
    )
    if pretrained_backbone_source is not None:
        _load_pretrained(model, "vit_small_16_plus", pretrained_backbone_source)
    return model


def vit_base_16(
    pretrained_backbone_source: ViTPretrainedBackboneSource | None = "dinov3",
    **kwargs,
):
    """Base ViT with 16x16 patches and MLP FFN (embed_dim=768, depth=12, heads=12)."""
    model = DinoVisionTransformer(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=768,
        depth=12,
        num_heads=12,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-05,
        norm_layer="layernorm",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        **kwargs,
    )
    if pretrained_backbone_source is not None:
        _load_pretrained(model, "vit_base_16", pretrained_backbone_source)
    return model


def vit_large_16(
    pretrained_backbone_source: ViTPretrainedBackboneSource | None = "dinov3",
    **kwargs,
):
    """Large ViT with 16x16 patches and MLP FFN (embed_dim=1024, depth=24, heads=16)."""
    model = DinoVisionTransformer(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=1024,
        depth=24,
        num_heads=16,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-05,
        norm_layer="layernorm",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        **kwargs,
    )
    if pretrained_backbone_source is not None:
        _load_pretrained(model, "vit_large_16", pretrained_backbone_source)
    return model


def vit_huge_16_plus(
    pretrained_backbone_source: ViTPretrainedBackboneSource | None = "dinov3",
    **kwargs,
):
    """Huge ViT with 16x16 patches and SwiGLU FFN (embed_dim=1280, depth=32, heads=20)."""
    model = DinoVisionTransformer(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=1280,
        depth=32,
        num_heads=20,
        ffn_ratio=6.0,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-05,
        norm_layer="layernorm",
        ffn_layer="swiglu",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        **kwargs,
    )
    if pretrained_backbone_source is not None:
        _load_pretrained(model, "vit_huge_16_plus", pretrained_backbone_source)
    return model
