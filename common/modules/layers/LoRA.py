"""Low-rank adaptation (LoRA) layers and helper utilities.

The adapters defined here wrap existing ``nn.Linear`` or ``nn.Conv2d`` layers with
learnable low-rank matrices. They provide three working modes:

1. **Training mode** – LoRA weights are trained while backbone weights stay frozen.
2. **Runtime fusion** – fused weights are cached for inference without touching the
    serialized ``state_dict``.
3. **Permanent merge** – LoRA deltas are added back to the backbone weights and the
    adapters detach themselves.

LoRA reduces the number of trainable parameters by decomposing weight updates into
low-rank matrices. For a weight matrix W of shape (d_out, d_in), instead of training
all d_out × d_in parameters, we train two smaller matrices:
- Down projection: A of shape (rank, d_in)
- Up projection: B of shape (d_out, rank)
The effective weight update is then B @ A, requiring only rank × (d_out + d_in)
parameters instead of d_out × d_in.
"""

import math
import warnings
import weakref
from collections.abc import Sequence
from typing import Any, Generic, TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F

# Type alias for modules that LoRA can be applied to
AffineModule = nn.Linear | nn.Conv2d
TModule = TypeVar("TModule", bound=AffineModule)

# Public API exports
__all__ = [
    "LinearLoRAAdapter",
    "Conv2dLoRAAdapter",
    "inject_lora",
    "merge_lora",
    "enable_runtime_lora_merge",
    "disable_runtime_lora_merge",
    "get_lora_params",
    "save_lora_state_dict",
    "load_lora_state_dict",
    "get_lora_status",
]


class _LowRankAdapterBase(nn.Module, Generic[TModule]):
    """Base class for LoRA adapters providing common functionality for Linear and Conv2d adapters.

    This class implements the core LoRA logic that can be shared between different layer types.
    It handles:
    - Base parameter freezing to ensure only LoRA parameters are trained
    - Three operation modes: training, runtime fusion, and permanent merge
    - Parent module tracking for reversible adapter injection

    Args:
        base_module: The original nn.Linear or nn.Conv2d layer to wrap
        rank: The rank of the low-rank decomposition (typically much smaller than layer dimensions)
        alpha: Scaling factor for the LoRA contribution (controls adaptation strength)
    """

    def __init__(
        self, base_module: TModule, rank: int, alpha: float, dropout: float = 0.0
    ) -> None:
        super().__init__()

        # Validate inputs
        if rank <= 0:
            raise ValueError("rank must be a positive integer")
        if alpha <= 0:
            raise ValueError("alpha must be a positive float")

        # Store references to original module and LoRA hyperparameters
        self.base: TModule = base_module  # Original layer (frozen during training)
        self.rank = rank  # Low-rank dimension (r in paper)
        self.alpha = alpha  # Scaling factor (α in paper)
        self.scaling = alpha / float(rank)  # Effective scaling (α/r)
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Runtime fusion cache: stores pre-computed fused weights for inference
        self._runtime_weight: torch.Tensor | None = None
        self._runtime_warning_shown: bool = False

        # Parent tracking: allows reversible adapter injection
        self._parent_ref: weakref.ReferenceType[nn.Module] | None = None
        self._parent_attr: str | None = None

        # Freeze the base layer parameters - only LoRA adapters will be trained
        self._base_frozen: bool = False
        self._freeze_base_parameters()

    def __getattr__(self, name: str) -> Any:
        """Delegate unknown attributes to the wrapped base module.

        This keeps API parity with nn.Linear/nn.Conv2d so downstream code that
        expects attributes like ``in_features`` or ``kernel_size`` continues to
        work after LoRA injection.
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            pass

        base = object.__getattribute__(self, "_modules").get("base")
        if base is not None and hasattr(base, name):
            return getattr(base, name)

        raise AttributeError(
            f"{self.__class__.__name__!s} has no attribute '{name}'"
        )

    # ------------------------------------------------------------------
    # Public API methods for external use
    # ------------------------------------------------------------------
    def bind_parent(self, parent: nn.Module, attr_name: str) -> None:
        """Track parent module to enable reversible adapter injection.

        This allows the adapter to restore the original module hierarchy when
        merging LoRA parameters back into the base model.

        Args:
            parent: The parent module containing this adapter
            attr_name: Name of the attribute in parent that holds this adapter
        """
        self._parent_ref = weakref.ref(parent)
        self._parent_attr = attr_name

    def enable_runtime_merge(self) -> None:
        """Cache fused weights for inference without computing LoRA deltas.

        In runtime fusion mode, we pre-compute the combined weights (base + LoRA)
        and cache them. This avoids the overhead of computing both base and delta
        contributions during inference, but requires more memory.
        """
        self._runtime_weight = self.fused_weight().detach()

    def disable_runtime_merge(self) -> None:
        """Remove cached fused weights and return to training-time computation.

        This switches back to computing both base output and LoRA delta separately,
        which is slower but uses less memory.
        """
        self._runtime_weight = None

    def fused_weight(self) -> torch.Tensor:
        """Compute the combined weight matrix (base weight + LoRA delta).

        This represents what the effective weights would be if LoRA was permanently
        merged into the base layer. Used for permanent merging and runtime fusion.

        Returns:
            Combined weight tensor with same shape as base.weight
        """
        return (self.base.weight + self.weight_delta()).to(self.base.weight.dtype)

    def merge_parameters_(self, cleanup: bool = True) -> nn.Module:
        """Permanently add LoRA deltas to base weights and optionally remove adapter.

        This permanently incorporates the learned LoRA adaptations into the base
        layer weights. After this operation, the adapter can be safely removed
        since the model behaves identically without it.

        Args:
            cleanup: If True, detach from parent module and remove adapter tracking

        Returns:
            The original base module with merged LoRA weights
        """
        with torch.no_grad():
            # Copy fused weights back to base layer, replacing original weights
            self.base.weight.copy_(self.fused_weight())

        # Remove adapter tracking if cleanup requested
        if cleanup:
            self._detach_from_parent()

        return self.base

    # ------------------------------------------------------------------
    # Abstract methods that must be implemented by subclasses
    # ------------------------------------------------------------------
    def weight_delta(self) -> torch.Tensor:
        """Compute the LoRA weight delta matrix.

        This should return a tensor of the same shape as base.weight that represents
        the learned adaptation: B @ A * (alpha/rank) where A and B are the low-rank
        matrices learned during training.

        Returns:
            LoRA weight delta with same shape as base.weight
        """
        raise NotImplementedError

    def _forward_with_weight(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        """Forward pass using specified weight tensor.

        This abstracts the difference between linear and convolutional operations,
        allowing the same forward logic to work with different layer types.

        Args:
            x: Input tensor
            weight: Weight tensor to use (base, LoRA, or fused)
            bias: Bias tensor to use (None for LoRA deltas)

        Returns:
            Output tensor after applying the operation
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with LoRA adaptation.

        This implements the core LoRA computation:
        - If in runtime fusion mode: use cached fused weights directly
        - Otherwise: compute base output + LoRA delta separately

        Args:
            x: Input tensor

        Returns:
            Output tensor with LoRA adaptation applied
        """
        if self.training and self._runtime_weight is not None:
            if not self._runtime_warning_shown:
                warnings.warn(
                    "LoRA runtime fusion cache is active during training; disabling to avoid stale weights.",
                    RuntimeWarning,
                )
                self._runtime_warning_shown = True
            self.disable_runtime_merge()

        if self._runtime_weight is not None:
            # Runtime fusion: use pre-computed combined weights
            return self._forward_with_weight(x, self._runtime_weight, self.base.bias)

        # Training mode: compute base and LoRA contributions separately
        base_out = self._forward_with_weight(x, self.base.weight, self.base.bias)
        delta_input = self.lora_dropout(x)
        delta_out = self._forward_with_weight(delta_input, self.weight_delta(), None)
        return base_out + delta_out

    # ------------------------------------------------------------------
    # Internal helper methods
    # ------------------------------------------------------------------
    def _freeze_base_parameters(self) -> None:
        """Freeze the original layer's parameters to ensure LoRA-only training.

        This is crucial for parameter-efficient fine-tuning. By freezing the base
        model, we ensure that only the LoRA adapter parameters are updated during
        backpropagation, dramatically reducing memory usage and training time.
        """
        if self._base_frozen:
            return
        if not hasattr(self, "base") or self.base is None:
            raise RuntimeError("Base module is not initialized before freezing.")
        for param in self.base.parameters():
            param.requires_grad = False
        self._base_frozen = True

    def _detach_from_parent(self) -> None:
        """Restore the original module hierarchy by replacing adapter with base module.

        This is called during permanent merge to restore the original model structure
        without any adapter traces.
        """
        # Ensure runtime fusion is disabled
        self.disable_runtime_merge()

        # Return early if no parent tracking exists
        if self._parent_ref is None or self._parent_attr is None:
            return

        # Get parent module from weak reference
        parent = self._parent_ref()
        if parent is None:
            return

        # Replace adapter with original base module in parent
        setattr(parent, self._parent_attr, self.base)

        # Clear tracking information
        self._parent_ref = None
        self._parent_attr = None


class LinearLoRAAdapter(_LowRankAdapterBase[nn.Linear]):
    """LoRA adapter specifically for nn.Linear layers.

    This adapter decomposes the linear weight update into low-rank matrices:
    - Down projection: projects from in_features to rank dimensions
    - Up projection: projects from rank back to out_features dimensions

    The effective weight update is: up_proj @ down_proj * scaling

    Args:
        module: The nn.Linear layer to adapt
        rank: Rank of the low-rank decomposition (default: 16)
        alpha: Scaling factor controlling adaptation strength (default: 16.0)
    """

    def __init__(
        self,
        module: nn.Linear,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(module, rank, alpha, dropout)

        # Original layer dimensions
        in_features = module.in_features
        out_features = module.out_features

        # Initialize LoRA parameters
        self.adapter_down = nn.Parameter(torch.empty(rank, in_features))
        self.adapter_up = nn.Parameter(torch.empty(out_features, rank))

        # LoRA paper-style init: down uses Kaiming, up zeros so initial delta is zero
        nn.init.kaiming_uniform_(self.adapter_down, a=math.sqrt(5))
        nn.init.zeros_(self.adapter_up)

    def weight_delta(self) -> torch.Tensor:
        """Compute LoRA weight delta for linear layer.

        Computes: up_proj @ down_proj * scaling
        Result shape: (out_features, in_features) matches base.weight.shape

        Returns:
            LoRA weight delta tensor with shape (out_features, in_features)
        """
        # Matrix multiplication: (out_features, rank) @ (rank, in_features)
        # Results in (out_features, in_features) weight delta
        delta = torch.matmul(self.adapter_up, self.adapter_down)

        # Apply scaling and convert to base weight dtype
        return (delta * self.scaling).to(self.base.weight.dtype)

    def _forward_with_weight(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        """Forward pass using torch.nn.functional.linear."""
        return F.linear(x, weight, bias)


class Conv2dLoRAAdapter(_LowRankAdapterBase[nn.Conv2d]):
    """LoRA adapter for nn.Conv2d layers with group/depthwise convolution support.

    This adapter handles the more complex case of convolutional layers, including
    grouped convolutions (depthwise, pointwise, etc.). The low-rank decomposition
    is applied per group to maintain the separation between groups.

    Args:
        module: The nn.Conv2d layer to adapt
        rank: Rank of the low-rank decomposition (default: 16)
        alpha: Scaling factor controlling adaptation strength (default: 16.0)
    """

    def __init__(
        self,
        module: nn.Conv2d,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(module, rank, alpha, dropout)

        # Group convolution parameters
        self.groups = module.groups
        self.in_per_group = module.in_channels // module.groups
        self.out_per_group = module.out_channels // module.groups

        # Kernel dimensions and flattened kernel size per group
        k_h, k_w = module.kernel_size
        inner_dim = (
            self.in_per_group * k_h * k_w
        )  # Flattened spatial + channel dims per group

        # Initialize LoRA parameters
        self.adapter_down = nn.Parameter(torch.empty(self.groups, rank, inner_dim))
        self.adapter_up = nn.Parameter(
            torch.empty(self.groups, self.out_per_group, rank)
        )

        nn.init.kaiming_uniform_(self.adapter_down, a=math.sqrt(5))
        nn.init.zeros_(self.adapter_up)

    def weight_delta(self) -> torch.Tensor:
        """Compute LoRA weight delta for convolutional layer.

        This handles the complex reshaping required for grouped convolutions:
        1. Compute per-group low-rank decomposition: up @ down
        2. Reshape from grouped format to standard conv2d weight shape

        Returns:
            LoRA weight delta tensor with shape (out_channels, in_channels, k_h, k_w)
        """
        k_h, k_w = self.base.kernel_size

        # Step 1: Compute per-group low-rank decomposition
        # Shape: (groups, out_per_group, rank) @ (groups, rank, inner_dim)
        # Results in (groups, out_per_group, inner_dim)
        delta = torch.matmul(self.adapter_up, self.adapter_down)

        # Step 2: Reshape from grouped format to conv2d format
        # From: (groups, out_per_group, inner_dim) where inner_dim = in_per_group * k_h * k_w
        # To: (groups, out_per_group, in_per_group, k_h, k_w)
        delta = delta.view(
            self.groups, self.out_per_group, self.in_per_group, k_h, k_w
        )

        # Step 3: Reshape to standard conv2d weight shape
        # From: (groups, out_per_group, in_per_group, k_h, k_w)
        # To: (out_channels, in_channels, k_h, k_w) = (groups * out_per_group, groups * in_per_group, k_h, k_w)
        delta = delta.reshape(self.base.out_channels, self.in_per_group, k_h, k_w)

        # Apply scaling and convert to base weight dtype
        return (delta * self.scaling).to(self.base.weight.dtype)

    def _forward_with_weight(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        """Forward pass using torch.nn.functional.conv2d with all convolution parameters."""
        return F.conv2d(
            x,
            weight,
            bias,
            stride=self.base.stride,
            padding=self.base.padding,
            dilation=self.base.dilation,
            groups=self.base.groups,
        )


def inject_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_layers: Sequence[str] | None = None,
    verbose: bool = True,
) -> int:
    """Automatically inject LoRA adapters into specified layers throughout the model.

    This function recursively traverses the model hierarchy and replaces eligible
    layers (nn.Linear and nn.Conv2d) with LoRA adapters. Layers can be filtered
    by name patterns for selective adaptation.

    Args:
        model: The neural network module to modify in-place
        rank: Rank for all injected adapters (default: 16)
        alpha: Alpha scaling factor for all adapters (default: 16.0)
        target_layers: Optional sequence of strings. Only layers whose names contain
                      any of these strings will be adapted. If None, all Linear/Conv2d
                      layers are adapted.
        verbose: Whether to print summary information (default: True)

    Returns:
        Number of adapters successfully injected

    Example:
        # Adapt all layers
        inject_lora(model, rank=8, alpha=16.0)

        # Adapt only attention-related layers
        inject_lora(model, target_layers=['attention', 'query', 'key', 'value'])
    """

    # Convert target layers to tuple for efficient membership testing
    targets: Sequence[str] = tuple(target_layers or ())

    def should_wrap(name: str) -> bool:
        """Check if a layer should be wrapped based on target layer patterns."""
        # If no targets specified, wrap all Linear/Conv2d layers
        # Otherwise, only wrap layers whose names contain any target pattern
        return not targets or any(token in name for token in targets)

    def visit(module: nn.Module, prefix: str = "") -> int:
        """Recursively traverse model and inject LoRA adapters."""
        replaced = 0

        # Iterate over a snapshot of named children to safely modify during iteration
        for name, child in list(module.named_children()):
            # Build full dotted name path for pattern matching
            full_name = f"{prefix}.{name}" if prefix else name

            # Check if this layer should be adapted
            if isinstance(child, nn.Linear) and should_wrap(full_name):
                # Create and inject LinearLoRAAdapter
                adapter = LinearLoRAAdapter(child, rank, alpha, dropout)
                adapter.bind_parent(module, name)
                setattr(module, name, adapter)
                replaced += 1

            elif isinstance(child, nn.Conv2d) and should_wrap(full_name):
                # Create and inject Conv2dLoRAAdapter
                adapter = Conv2dLoRAAdapter(child, rank, alpha, dropout)
                adapter.bind_parent(module, name)
                setattr(module, name, adapter)
                replaced += 1

            else:
                # Recursively process child modules
                replaced += visit(child, full_name)

        return replaced

    # Start recursive injection process
    total = visit(model)

    if verbose:
        print(f"[LoRA] attached {total} adapters (rank={rank}, alpha={alpha})")
    return total


def merge_lora(model: nn.Module, verbose: bool = True) -> int:
    """Permanently merge all LoRA adaptations back into base layer weights.

    This function finds all LoRA adapters in the model, permanently adds their
    learned deltas to the base layer weights, and removes the adapter wrappers.
    After merging, the model behaves identically but without any adapter overhead.

    This is typically done after fine-tuning is complete to create a single
    consolidated model without runtime adapter costs.

    Args:
        model: The model containing LoRA adapters to merge
        verbose: Whether to print summary information (default: True)

    Returns:
        Number of adapters successfully merged
    """

    merged = 0
    # Iterate over all modules and find LoRA adapters
    for module in list(model.modules()):
        if isinstance(module, _LowRankAdapterBase):
            # Merge this adapter and remove it from the model
            module.merge_parameters_(cleanup=True)
            merged += 1

    if verbose:
        print(f"[LoRA] merged {merged} adapters back into the backbone weights")
    return merged


def enable_runtime_lora_merge(model: nn.Module, verbose: bool = True) -> int:
    """Enable runtime fusion mode by caching pre-computed fused weights.

    In runtime fusion mode, the combined weights (base + LoRA delta) are computed
    once and cached. During inference, only the cached weights are used, avoiding
    the overhead of computing both base and delta contributions separately.

    This provides faster inference at the cost of higher memory usage.
    Use this when you want adapter functionality during inference but maximum speed.

    Args:
        model: The model containing LoRA adapters
        verbose: Whether to print summary information (default: True)

    Returns:
        Number of adapters prepared for runtime fusion
    """

    prepared = 0
    for module in model.modules():
        if isinstance(module, _LowRankAdapterBase):
            # Cache the fused weights for this adapter
            module.enable_runtime_merge()
            prepared += 1

    if verbose:
        print(f"[LoRA] enabled runtime fusion for {prepared} adapters")
    return prepared


def disable_runtime_lora_merge(model: nn.Module, verbose: bool = True) -> int:
    """Disable runtime fusion mode and return to training-time computation.

    This removes cached fused weights and returns adapters to their normal
    training-mode behavior where base and delta contributions are computed
    separately during each forward pass.

    This saves memory at the cost of slightly slower computation.

    Args:
        model: The model containing LoRA adapters
        verbose: Whether to print summary information (default: True)

    Returns:
        Number of adapters that had runtime fusion disabled
    """

    disabled = 0
    for module in model.modules():
        if isinstance(module, _LowRankAdapterBase):
            # Only disable if runtime fusion is currently enabled
            if module._runtime_weight is not None:
                module.disable_runtime_merge()
                disabled += 1

    if verbose:
        print(f"[LoRA] disabled runtime fusion on {disabled} adapters")
    return disabled


def get_lora_params(
    model: nn.Module, only_trainable: bool = True
) -> list[nn.Parameter]:
    """Collect LoRA adapter parameters (``adapter_down``, ``adapter_up``) from a model.

    This helper makes it easy to build an optimizer over just the LoRA parameters
    after calling ``inject_lora``. Base layer weights are frozen by the adapter
    itself, but ``only_trainable`` acts as an extra safety filter if some layers
    were manually unfrozen later.

    Args:
        model: The root ``nn.Module`` containing potential LoRA adapters.
        only_trainable: If True (default) return only parameters with
            ``requires_grad=True``.

    Returns:
        A list of ``nn.Parameter`` objects belonging to all LoRA adapters.

    Example:
        >>> inject_lora(model, rank=8, alpha=16.0)
        >>> optimizer = torch.optim.Adam(get_lora_params(model), lr=1e-3)
    """
    params: list[nn.Parameter] = []
    for m in model.modules():
        if isinstance(m, _LowRankAdapterBase):
            # Only direct adapter parameters (recurse=False) to avoid traversing base module
            for p in m.parameters(recurse=False):
                if (not only_trainable) or p.requires_grad:
                    params.append(p)
    return params


def save_lora_state_dict(
    model: nn.Module, only_trainable: bool = False
) -> dict[str, torch.Tensor]:
    """Save only LoRA adapter parameters.

    Args:
        model: Root model containing LoRA adapters.
        only_trainable: If True, only save parameters with ``requires_grad=True``.

    Returns:
        A state dict mapping adapter parameter names to tensors.
    """
    state: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, _LowRankAdapterBase):
            for param_name, param in module.named_parameters(recurse=False):
                if (not only_trainable) or param.requires_grad:
                    state[f"{name}.{param_name}"] = param.detach().clone()
    return state


def load_lora_state_dict(
    model: nn.Module, state_dict: dict[str, torch.Tensor]
) -> None:
    """Load LoRA adapter parameters into an already-injected model.

    Missing keys are ignored; unexpected keys raise a ValueError.
    """
    missing = []
    expected_keys: list[str] = []
    for name, module in model.named_modules():
        if isinstance(module, _LowRankAdapterBase):
            for param_name, param in module.named_parameters(recurse=False):
                key = f"{name}.{param_name}"
                expected_keys.append(key)
                if key in state_dict:
                    param.data.copy_(state_dict[key])
                else:
                    missing.append(key)
    unexpected_keys = [k for k in state_dict if k not in expected_keys]
    if unexpected_keys:
        raise ValueError(f"Unexpected LoRA keys in state_dict: {unexpected_keys}")
    if missing:
        warnings.warn(f"LoRA state_dict missing parameters: {missing}")


def get_lora_status(model: nn.Module) -> dict[str, Any]:
    """Summarize LoRA adapters in a model for debugging/inspection."""
    adapters = []
    for name, module in model.named_modules():
        if isinstance(module, _LowRankAdapterBase):
            dropout_p = (
                module.lora_dropout.p
                if isinstance(module.lora_dropout, nn.Dropout)
                else 0.0
            )
            adapters.append(
                {
                    "name": name,
                    "type": type(module).__name__,
                    "rank": module.rank,
                    "alpha": module.alpha,
                    "dropout": dropout_p,
                    "runtime_merged": module._runtime_weight is not None,
                }
            )
    return {"total_adapters": len(adapters), "adapters": adapters}


# ---------------------------------------------------------------------------
# Example usage and validation code
# ---------------------------------------------------------------------------
if __name__ == "__main__":  # Demonstration and validation example

    class TinyNet(nn.Module):
        """Simple test network demonstrating LoRA adaptation."""

        def __init__(self) -> None:
            super().__init__()
            # Depthwise separable convolution (groups=in_channels)
            self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1, groups=3)
            self.flatten = nn.Flatten()
            # Linear classification layer
            self.fc = nn.Linear(3 * 8 * 8, 6)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.conv(x)
            x = self.flatten(x)
            return self.fc(x)

    # Set random seed for reproducible results
    torch.manual_seed(0)
    model = TinyNet()

    print("Before LoRA:", model)

    # Inject LoRA adapters with small rank for demonstration
    inject_lora(model, rank=4, alpha=16.0, verbose=False)

    # Create sample input
    sample = torch.randn(2, 3, 8, 8)
    plain_out = model(sample)
    print("Adapter output shape:", plain_out.shape)

    # Test runtime fusion
    enable_runtime_lora_merge(model, verbose=False)
    fused_out = model(sample)
    print(
        "Runtime-fused output close to plain?",
        torch.allclose(plain_out, fused_out, atol=1e-6),
    )

    # Test permanent merge
    merge_lora(model, verbose=False)
    merged_out = model(sample)
    print(
        "Merged model output close to fused?",
        torch.allclose(fused_out, merged_out, atol=1e-6),
    )
