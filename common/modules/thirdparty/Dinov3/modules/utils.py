"""
Utility Functions Module.

This module provides utility functions for tensor manipulation, module traversal,
and weight initialization used throughout the Vision Transformer implementation.
"""

from collections.abc import Callable

import torch
import torch.nn as nn

from .components import LayerScale, PatchEmbed, RMSNorm

# ============================================================================
# Module Traversal Functions
# ============================================================================


def named_replace(
    fn: Callable,
    module: nn.Module,
    name: str = "",
    depth_first: bool = True,
    include_root: bool = False,
) -> nn.Module:
    """
    Recursively replace modules in a neural network using a replacement function.

    Traverses the module tree and applies a replacement function to each module.
    The replacement function should return a new module to replace the original one.

    Args:
        fn: Replacement function that takes (module, name) and returns a new module
        module: Root module to traverse
        name: Current module name (used for building full path names)
        depth_first: If True, process children before parent;
                    if False, process parent before children
        include_root: Whether to apply the function to the root module

    Returns:
        The modified module tree with replacements applied
    """
    # ========== Step 1: Process root module (if breadth-first and include_root) ==========
    if not depth_first and include_root:
        module = fn(module=module, name=name)

    # ========== Step 2: Recursively process child modules ==========
    for child_name_original, child_module in list(module.named_children()):
        # Build full path name for child module
        child_name_full = (
            ".".join((name, child_name_original)) if name else child_name_original
        )

        # Recursively replace child module
        new_child = named_replace(
            fn=fn,
            module=child_module,
            name=child_name_full,
            depth_first=depth_first,
            include_root=True,
        )

        # Replace the child module in the parent
        setattr(module, child_name_original, new_child)

    # ========== Step 3: Process root module (if depth-first and include_root) ==========
    if depth_first and include_root:
        module = fn(module=module, name=name)

    return module


def named_apply(
    fn: Callable,
    module: nn.Module,
    name: str = "",
    depth_first: bool = True,
    include_root: bool = False,
) -> nn.Module:
    """
    Recursively apply a function to all modules in a neural network.

    Traverses the module tree and applies a function to each module without replacing it.
    This is useful for operations like parameter initialization or setting attributes.

    Args:
        fn: Function to apply, takes (module, name) as arguments
        module: Root module to traverse
        name: Current module name (used for building full path names)
        depth_first: If True, process children before parent;
                    if False, process parent before children
        include_root: Whether to apply the function to the root module

    Returns:
        The module tree (unchanged structure, but function has been applied
        to each module)
    """
    # ========== Step 1: Process root module (if breadth-first and include_root) ==========
    if not depth_first and include_root:
        fn(module=module, name=name)

    # ========== Step 2: Recursively process child modules ==========
    for child_name, child_module in module.named_children():
        # Build full path name for child module
        child_name_full = ".".join((name, child_name)) if name else child_name

        # Recursively apply function to child module
        named_apply(
            fn=fn,
            module=child_module,
            name=child_name_full,
            depth_first=depth_first,
            include_root=True,
        )

    # ========== Step 3: Process root module (if depth-first and include_root) ==========
    if depth_first and include_root:
        fn(module=module, name=name)

    return module


# ============================================================================
# Weight Initialization Functions
# ============================================================================


def init_weights_vit(module: nn.Module, name: str = ""):
    """
    Initialize weights for Vision Transformer modules.

    Applies appropriate initialization strategies for different module types:
    - Linear layers: truncated normal initialization for weights, zeros for bias
    - LayerNorm: uses reset_parameters()
    - LayerScale: uses reset_parameters()
    - PatchEmbed: uses reset_parameters()
    - RMSNorm: uses reset_parameters()
    - LinearKMaskedBias: initializes bias_mask for K projection masking

    Args:
        module: Module to initialize
        name: Module name (unused, kept for compatibility with named_apply)
    """
    if isinstance(module, nn.Linear):
        torch.nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        if hasattr(module, "bias_mask") and module.bias_mask is not None:
            o = module.out_features
            module.bias_mask.fill_(1)  # type: ignore[call-overload]
            module.bias_mask[o // 3 : 2 * o // 3].fill_(0)  # type: ignore[index]
    if isinstance(module, nn.LayerNorm):
        module.reset_parameters()
    if isinstance(module, LayerScale):
        module.reset_parameters()
    if isinstance(module, PatchEmbed):
        module.reset_parameters()
    if isinstance(module, RMSNorm):
        module.reset_parameters()
