"""Load the independent filtering operators on first use."""

from pathlib import Path
from threading import Lock
from typing import Literal, cast

import torch
from torch import Tensor

__all__: list[str] = []

Backend = Literal["native", "torch"]
_LIBRARY_DIR = Path(__file__).resolve().parent
# torch.ops.load_library is process-global and not thread-safe; the lock covers
# the first load of each device backend.
_LOCK = Lock()
_LOADED: set[str] = set()


def select_backend(backend: Backend) -> Backend:
    """Validate a backend name before it is stored on a filter."""
    if backend not in ("native", "torch"):
        raise ValueError("backend must be 'native' or 'torch'")
    return backend


def operator(name: str, reference: Tensor) -> torch._ops.OpOverload:
    """Return a registered operator overload for the reference tensor's device."""
    device = reference.device.type
    if device not in ("cpu", "cuda"):
        raise ValueError(
            f"native filtering requires a CPU or CUDA tensor, got {device}"
        )
    if device not in _LOADED:
        with _LOCK:
            if device not in _LOADED:
                _load(device)
    return cast(
        torch._ops.OpOverload, getattr(torch.ops.temporal_filtering, name).default
    )


def _load(device: str) -> None:
    """Load the prebuilt library, or build it when it is missing or unloadable."""
    # The CPU library defines all schemas and CompositeImplicitAutograd
    # implementations; the CUDA library only adds CUDA kernels.
    if device == "cuda" and "cpu" not in _LOADED:
        _load("cpu")

    library = _LIBRARY_DIR / f"temporal_filtering_{device}.so"
    try:
        torch.ops.load_library(str(library))
    except OSError:
        from .build import install

        install(_LIBRARY_DIR, cpu=device == "cpu", cuda=device == "cuda")
    _LOADED.add(device)
