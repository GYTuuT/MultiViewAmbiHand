"""
DinoV3 Vision Transformer Model (Custom Refactored).

This module implements the DinoV3 Vision Transformer architecture with RoPE position
encoding, supporting various model configurations through factory functions.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import torch
import torch.nn.init
from torch import Tensor, nn

from .modules.blocks import SelfAttentionBlock
from .modules.components import Mlp, PatchEmbed, RMSNorm, SwiGLUFFN
from .modules.rope_embedding import RopePositionEmbedding
from .modules.utils import init_weights_vit, named_apply

# ============================================================================
#  Configuration Dictionaries
# ============================================================================

FFN_LAYER_REGISTRY: dict[str, Any] = {
    "mlp": Mlp,
    "swiglu": SwiGLUFFN,
    "swiglu32": partial(SwiGLUFFN, align_to=32),
    "swiglu64": partial(SwiGLUFFN, align_to=64),
}

NORM_LAYER_REGISTRY: dict[str, Any] = {
    "layernorm": partial(nn.LayerNorm, eps=1e-5),  # 1e-5 for bfloat16 compatibility
    "rmsnorm": RMSNorm,
}

DTYPE_REGISTRY: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


# ============================================================================
#  Structured Output Containers
# ============================================================================


@dataclass
class ViTForwardOutput:
    """Structured output for DinoVisionTransformer forward pass.

    Attributes
    ----------
    cls_token : Tensor
        Normalized CLS token embedding, shape=(B, D)
    patch_tokens : Tensor
        Normalized patch token embeddings, shape=(B, L, D), L = H_p * W_p
    storage_tokens : Tensor
        Normalized storage token embeddings, shape=(B, S, D), S = n_storage_tokens
    patch_grid_size : Tuple[int, int]
        Spatial grid dimensions of patch tokens, (H_p, W_p)
    condition_tokens : Tensor or None, optional
        Normalized task tokens of shape (B, K, D), including an empty token
        axis when disabled. Defaults to None for direct construction.
    """

    cls_token: Tensor
    patch_tokens: Tensor
    storage_tokens: Tensor
    patch_grid_size: tuple[int, int]
    condition_tokens: Tensor | None = None


@dataclass
class IntermediateLayerOutput:
    """Structured output for a single intermediate layer.

    Attributes
    ----------
    cls_token : Tensor
        CLS token from this layer, shape=(B, D)
    patch_tokens : Tensor
        Patch tokens from this layer, shape=(B, L, D)
    storage_tokens : Tensor
        Storage tokens from this layer, shape=(B, S, D)
    condition_tokens : Tensor or None, optional
        Task tokens from this layer, shape (B, K, D). The token axis is empty
        when disabled. Defaults to None for direct construction.
    """

    cls_token: Tensor
    patch_tokens: Tensor
    storage_tokens: Tensor
    condition_tokens: Tensor | None = None


@dataclass
class IntermediateLayersOutput:
    """Structured output for multiple intermediate layers.

    Attributes
    ----------
    layers : List[IntermediateLayerOutput]
        Intermediate layer outputs, one per requested layer
    patch_grid_size : Tuple[int, int]
        Spatial grid dimensions of patch tokens, (H_p, W_p)
    """

    layers: list[IntermediateLayerOutput]
    patch_grid_size: tuple[int, int]

    def __getitem__(self, idx: int) -> IntermediateLayerOutput:
        return self.layers[idx]

    def __iter__(self):
        yield from self.layers


# ============================================================================
#  DinoV3 Vision Transformer Model
# ============================================================================


class DinoVisionTransformer(nn.Module):
    """DinoV3 Vision Transformer with RoPE position encoding.

    Optional learnable task tokens attend jointly with the image patches at
    every transformer block. The sequence contains CLS, storage, condition,
    and patch tokens in that order. Two-dimensional RoPE applies to the patch
    suffix so that its positions follow the image grid.

    Attributes
    ----------
    patch_embed : PatchEmbed
        Patch embedding layer converting images to token sequences
    cls_token : nn.Parameter
        Learnable CLS token prepended to the sequence, shape=(1, 1, D)
    storage_tokens : nn.Parameter
        Learnable storage tokens for auxiliary context, shape=(1, S, D)
    condition_tokens : nn.Parameter or None
        Shared task-token embeddings before image conditioning, shape (1, K, D)
        when enabled.
    mask_token : nn.Parameter
        Learnable mask token for masked image modeling, shape=(1, D)
    rope_embed : RopePositionEmbedding
        Rotary position embedding generator
    blocks : nn.ModuleList
        Transformer self-attention blocks
    norm : nn.Module
        Output normalization layer
    """

    # Type hints for module attributes (for IDE support)
    patch_embed: PatchEmbed
    cls_token: nn.Parameter
    storage_tokens: nn.Parameter
    condition_tokens: nn.Parameter | None
    mask_token: nn.Parameter
    rope_embed: RopePositionEmbedding
    blocks: nn.ModuleList
    norm: nn.Module

    def __init__(
        self,
        *,
        # ----- Image & Patch Configuration -----
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        # ----- RoPE Position Embedding -----
        pos_embed_rope_base: float = 100.0,
        pos_embed_rope_min_period: float | None = None,
        pos_embed_rope_max_period: float | None = None,
        pos_embed_rope_normalize_coords: Literal[
            "min", "max", "separate"
        ] = "separate",
        pos_embed_rope_shift_coords: float | None = None,
        pos_embed_rope_jitter_coords: float | None = None,
        pos_embed_rope_rescale_coords: float | None = None,
        pos_embed_rope_dtype: str = "fp32",
        # ----- Transformer Architecture -----
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop_path_rate: float = 0.0,
        layerscale_init: float | None = None,
        # ----- Layer Types -----
        norm_layer: str = "layernorm",
        ffn_layer: str = "mlp",
        # ----- Special Tokens -----
        n_storage_tokens: int = 0,
        n_condition_tokens: int = 0,
        mask_k_bias: bool = False,
        # ----- Device Configuration -----
        device: Any | None = None,
        # ----- Ignored (for compatibility) -----
        **ignored_kwargs,
    ):
        """Initialize DinoVisionTransformer.

        Parameters
        ----------
        img_size : int, optional
            Input image size (square). Default: 224.
        patch_size : int, optional
            Patch size for tokenization. Default: 16.
        in_chans : int, optional
            Number of input channels. Default: 3.
        embed_dim : int, optional
            Embedding dimension. Default: 768.
        depth : int, optional
            Number of transformer blocks. Default: 12.
        num_heads : int, optional
            Number of attention heads. Default: 12.
        ffn_ratio : float, optional
            FFN hidden dimension ratio. Default: 4.0.
        qkv_bias : bool, optional
            Use bias in QKV projection. Default: True.
        proj_bias : bool, optional
            Use bias in attention output projection. Default: True.
        ffn_bias : bool, optional
            Use bias in feed-forward network. Default: True.
        drop_path_rate : float, optional
            Drop path probability. Default: 0.0.
        layerscale_init : float or None, optional
            Initial value for LayerScale. Default: None.
        norm_layer : str, optional
            Normalization layer type, one of ``"layernorm"`` or ``"rmsnorm"``.
            Default: ``"layernorm"``.
        ffn_layer : str, optional
            Feed-forward layer type, one of ``"mlp"``, ``"swiglu"``,
            ``"swiglu32"``, ``"swiglu64"``. Default: ``"mlp"``.
        n_storage_tokens : int, optional
            Number of storage tokens. Default: 0.
        n_condition_tokens : int, optional
            Number of learnable task tokens. Zero disables the task-token
            parameter and the corresponding sequence positions. Default: 0.
        mask_k_bias : bool, optional
            Mask K bias in attention. Default: False.
        pos_embed_rope_base : float, optional
            Base period for RoPE. Default: 100.0.
        pos_embed_rope_min_period : float or None, optional
            Minimum period, mutually exclusive with rope_base. Default: None.
        pos_embed_rope_max_period : float or None, optional
            Maximum period, mutually exclusive with rope_base. Default: None.
        pos_embed_rope_normalize_coords : str, optional
            Coordinate normalization mode, one of ``"min"``, ``"max"``,
            ``"separate"``. Default: ``"separate"``.
        pos_embed_rope_shift_coords : float or None, optional
            Coordinate shift range for training augmentation. Default: None.
        pos_embed_rope_jitter_coords : float or None, optional
            Coordinate jitter range for training augmentation. Default: None.
        pos_embed_rope_rescale_coords : float or None, optional
            Coordinate rescale range for training augmentation. Default: None.
        pos_embed_rope_dtype : str, optional
            RoPE computation dtype, one of ``"fp32"``, ``"fp16"``, ``"bf16"``.
            Default: ``"fp32"``.
        device : Any or None, optional
            Device for parameter allocation. Default: None.
        **ignored_kwargs
            Ignored keyword arguments for compatibility.
        """
        super().__init__()

        # =====================================================================
        #  Store Configuration
        # =====================================================================
        self.num_features = self.embed_dim = embed_dim
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.n_storage_tokens = n_storage_tokens
        self.n_condition_tokens = n_condition_tokens

        # Resolve layer factories
        norm_layer_cls = NORM_LAYER_REGISTRY[norm_layer]
        ffn_layer_cls = FFN_LAYER_REGISTRY[ffn_layer]
        rope_dtype = DTYPE_REGISTRY[pos_embed_rope_dtype]

        # =====================================================================
        #  Patch Embedding
        # =====================================================================
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            flatten_embedding=False,
        )

        # =====================================================================
        #  Special Tokens: CLS, Storage, Condition, Mask
        # =====================================================================
        # CLS token: prepended to sequence for global representation
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim, device=device))

        # Storage tokens: additional learnable tokens for auxiliary information
        if self.n_storage_tokens > 0:
            self.storage_tokens = nn.Parameter(
                torch.empty(1, n_storage_tokens, embed_dim, device=device)
            )

        self.condition_tokens = (
            nn.Parameter(
                torch.empty(1, n_condition_tokens, embed_dim, device=device)
            )
            if n_condition_tokens
            else None
        )

        # Mask token: used for masked image modeling
        self.mask_token = nn.Parameter(torch.empty(1, embed_dim, device=device))

        # =====================================================================
        #  RoPE Position Embedding
        # =====================================================================
        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            rope_base=pos_embed_rope_base,
            min_period=pos_embed_rope_min_period,
            max_period=pos_embed_rope_max_period,
            coord_normalization=pos_embed_rope_normalize_coords,
            shift_range=pos_embed_rope_shift_coords,
            jitter_range=pos_embed_rope_jitter_coords,
            rescale_range=pos_embed_rope_rescale_coords,
            dtype=rope_dtype,
            device=device,
        )

        # =====================================================================
        #  Transformer Blocks
        # =====================================================================
        self.chunked_blocks = False  # Reserved for chunked attention (not used)
        self.blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    drop_path=drop_path_rate,
                    norm_layer=norm_layer_cls,
                    act_layer=nn.GELU,
                    ffn_layer=ffn_layer_cls,
                    init_values=layerscale_init,
                    mask_k_bias=mask_k_bias,
                    device=device,
                )
                for _ in range(depth)
            ]
        )

        # =====================================================================
        #  Output Normalization
        # =====================================================================
        self.norm = norm_layer_cls(embed_dim)
        self.init_weights()

    # =========================================================================
    #  Weight Initialization
    # =========================================================================

    def init_weights(self) -> None:
        """Initialize model weights with standard ViT initialization.

        Parameters
        ----------
        None

        Returns
        -------
        None

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        # RoPE embedding initialization
        self.rope_embed._init_weights()

        # Token initialization
        nn.init.normal_(self.cls_token, std=0.02)
        if self.n_storage_tokens > 0:
            nn.init.normal_(self.storage_tokens, std=0.02)
        nn.init.zeros_(self.mask_token)

        # Apply ViT weight initialization to all submodules
        named_apply(init_weights_vit, self)
        if self.condition_tokens is not None:
            nn.init.normal_(self.condition_tokens, std=0.02)

    # =========================================================================
    #  Token Preparation
    # =========================================================================

    def _prepare_input_tokens(
        self, images: Tensor, masks: Tensor | None = None
    ) -> tuple[Tensor, tuple[int, int]]:
        """Embed and mask patches, then prepend the non-spatial tokens."""
        # (B, C, H, W) -> (B, H_p, W_p, D)
        patch_tokens = self.patch_embed(images)
        B, H_p, W_p, _ = patch_tokens.shape

        # (B, H_p, W_p, D) -> (B, L, D)
        patch_tokens = patch_tokens.flatten(1, 2)

        # Apply masking if provided
        if masks is not None:
            mask_token_expanded = self.mask_token.to(patch_tokens.dtype).unsqueeze(0)
            patch_tokens = torch.where(
                masks.unsqueeze(-1), mask_token_expanded, patch_tokens
            )
            cls_token = self.cls_token
        else:
            # Ensure mask_token participates in gradient computation
            cls_token = self.cls_token + 0 * self.mask_token

        # Prepare storage tokens
        if self.n_storage_tokens > 0:
            storage_tokens = self.storage_tokens.expand(B, -1, -1)
        else:
            storage_tokens = torch.empty(
                B, 0, self.embed_dim, dtype=cls_token.dtype, device=cls_token.device
            )

        # RoPE uses the patch grid to locate the spatial suffix.
        prefix_tokens = [cls_token.expand(B, -1, -1), storage_tokens]
        if self.condition_tokens is not None:
            prefix_tokens.append(self.condition_tokens.expand(B, -1, -1))
        tokens = torch.cat((*prefix_tokens, patch_tokens), dim=1)

        return tokens, (H_p, W_p)

    def _split_token_sequence(
        self, tokens: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Split a sequence into CLS, storage, condition, and patch tokens."""
        condition_start = 1 + self.n_storage_tokens
        patch_start = condition_start + self.n_condition_tokens
        cls_token = tokens[:, :1]
        storage_tokens = tokens[:, 1:condition_start]
        condition_tokens = tokens[:, condition_start:patch_start]
        patch_tokens = tokens[:, patch_start:]
        return cls_token, storage_tokens, condition_tokens, patch_tokens

    # =========================================================================
    #  Forward Pass
    # =========================================================================

    def forward(
        self, images: Tensor, masks: Tensor | None = None
    ) -> ViTForwardOutput:
        """Forward pass through the Vision Transformer.

        Parameters
        ----------
        images : Tensor
            Input images, pixel values typically normalized. Shape: (B, C, H, W).
        masks : Tensor or None, optional
            Boolean mask for masked patches. Shape: (B, N_patches). Default: None.

        Returns
        -------
        ViTForwardOutput
            Normalized CLS, storage, condition, and patch tokens with the
            patch grid size (H_p, W_p).
        """
        # Prepare input tokens
        tokens, patch_grid_size = self._prepare_input_tokens(images, masks)
        H_p, W_p = patch_grid_size

        # Compute RoPE sincos embeddings
        rope_sincos = self.rope_embed(H=H_p, W=W_p)

        # Forward through transformer blocks
        for block in self.blocks:
            tokens = block(tokens, rope_sincos)

        # Apply output normalization
        tokens_normalized = self.norm(tokens)

        # Split into components
        cls_token, storage_tokens, condition_tokens, patch_tokens = (
            self._split_token_sequence(tokens_normalized)
        )

        return ViTForwardOutput(
            cls_token=cls_token.squeeze(1),  # [B, D]
            patch_tokens=patch_tokens,  # [B, L, D]
            storage_tokens=storage_tokens,  # [B, S, D]
            patch_grid_size=patch_grid_size,  # (H_p, W_p)
            condition_tokens=condition_tokens,  # [B, K, D]
        )

    # =========================================================================
    #  Intermediate Layer Extraction
    # =========================================================================

    def get_intermediate_layers(
        self,
        images: Tensor,
        layer_ids: int | Sequence[int] = 1,
        normalize: bool = True,
    ) -> IntermediateLayersOutput:
        """Extract intermediate layer outputs from specified transformer blocks.

        Supports multi-scale feature extraction by returning outputs from specific
        layers identified by index or as the last N layers.

        Parameters
        ----------
        images : Tensor
            Input images. Shape: (B, C, H, W).
        layer_ids : int or Sequence[int], optional
            If int, number of last layers to return (e.g., 4 returns layers
            [-4, -3, -2, -1]). If Sequence[int], specific layer indices
            (e.g., [0, 3, 6, 11]). Default: 1.
        normalize : bool, optional
            Whether to apply output normalization to extracted features.
            Default: True.

        Returns
        -------
        IntermediateLayersOutput
            Structured output containing a list of IntermediateLayerOutput (one per
            requested layer) and patch_grid_size (H_p, W_p).

        Raises
        ------
        AssertionError
            If the number of captured layer outputs does not match the expected count.
        """
        # Prepare input tokens
        tokens, patch_grid_size = self._prepare_input_tokens(images)
        H_p, W_p = patch_grid_size

        # Compute RoPE sincos embeddings
        rope_sincos = self.rope_embed(H=H_p, W=W_p)

        # Determine which layers to capture
        total_blocks = len(self.blocks)
        if isinstance(layer_ids, int):
            target_indices = set(range(total_blocks - layer_ids, total_blocks))
        else:
            target_indices = set(layer_ids)

        # Forward through blocks, capturing specified layers
        captured_outputs: list[Tensor] = []

        for block_idx, block in enumerate(self.blocks):
            tokens = block(tokens, rope_sincos)

            if block_idx in target_indices:
                captured_outputs.append(tokens)

        # Validate capture count
        assert len(captured_outputs) == len(target_indices), (
            f"Expected {len(target_indices)} layer outputs, got {len(captured_outputs)}"
        )

        # Apply normalization if requested
        if normalize:
            captured_outputs = [self.norm(out) for out in captured_outputs]

        # Build structured output for each layer
        layer_outputs: list[IntermediateLayerOutput] = []
        for layer_tokens in captured_outputs:
            cls_token, storage_tokens, condition_tokens, patch_tokens = (
                self._split_token_sequence(layer_tokens)
            )
            layer_outputs.append(
                IntermediateLayerOutput(
                    cls_token=cls_token.squeeze(1),  # [B, D]
                    patch_tokens=patch_tokens,  # [B, L, D]
                    storage_tokens=storage_tokens,  # [B, S, D]
                    condition_tokens=condition_tokens,  # [B, K, D]
                )
            )

        return IntermediateLayersOutput(
            layers=layer_outputs, patch_grid_size=patch_grid_size
        )

    # =========================================================================
    #  Feature Extraction (Low-Level API)
    # =========================================================================

    def forward_features(
        self, images: Tensor, masks: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Forward pass returning both normalized and pre-normalized features.

        Lower-level API than ``forward()``; returns a detailed feature dictionary
        with pre-norm and post-norm token representations.

        Parameters
        ----------
        images : Tensor
            Input images. Shape: (B, C, H, W).
        masks : Tensor or None, optional
            Boolean mask for masked patches. Shape: (B, N_patches). Default: None.

        Returns
        -------
        Dict[str, Tensor]
            Feature dictionary with keys:

            - ``cls_token_norm``      : (B, D)    Normalized CLS token
            - ``storage_tokens_norm`` : (B, S, D) Normalized storage tokens
            - ``patch_tokens_norm``   : (B, L, D) Normalized patch tokens
            - ``prenorm``             : Full sequence before normalization,
              shape (B, 1 + S + K + L, D)
            - ``cls_token``           : (B, D)    CLS token before normalization
            - ``storage_tokens``      : (B, S, D) Storage tokens before normalization
            - ``patch_tokens``        : (B, L, D) Patch tokens before normalization
            - ``masks``               : (B, N_patches) Input mask, only if provided

            When enabled, ``condition_tokens`` and ``condition_tokens_norm``
            contain the pre-norm and normalized task tokens of shape (B, K, D).
        """
        # Prepare input tokens
        tokens, patch_grid_size = self._prepare_input_tokens(images, masks)
        H_p, W_p = patch_grid_size

        # Compute RoPE sincos embeddings
        rope_sincos = self.rope_embed(H=H_p, W=W_p)

        # Forward through transformer blocks
        for block in self.blocks:
            tokens = block(tokens, rope_sincos)

        # Apply normalization
        tokens_normalized = self.norm(tokens)

        # Split pre-norm and post-norm tokens
        cls_prenorm, storage_prenorm, condition_prenorm, patch_prenorm = (
            self._split_token_sequence(tokens)
        )
        cls_norm, storage_norm, condition_norm, patch_norm = (
            self._split_token_sequence(tokens_normalized)
        )

        # Build output dictionary
        output: dict[str, Tensor] = {
            # Normalized tokens
            "cls_token_norm": cls_norm.squeeze(1),
            "storage_tokens_norm": storage_norm,
            "patch_tokens_norm": patch_norm,
            # Pre-normalization features
            "prenorm": tokens,
            "cls_token": cls_prenorm.squeeze(1),
            "storage_tokens": storage_prenorm,
            "patch_tokens": patch_prenorm,
        }

        if self.condition_tokens is not None:
            output["condition_tokens"] = condition_prenorm
            output["condition_tokens_norm"] = condition_norm

        if masks is not None:
            output["masks"] = masks

        return output
