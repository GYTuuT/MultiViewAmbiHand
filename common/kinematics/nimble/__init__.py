"""NIMBLE geometry, pose adapters, PCA, and optional texture generation."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__all__ = [
    "NimbleBasic",
    "NimbleOutput",
    "NimblePcaLayer",
    "NimbleTextureGenerator",
    "RotQuaternionNimbleLayer",
    "RotVectorNimbleLayer",
]

_MODULE_BY_EXPORT = {
    "NimbleBasic": ".model",
    "NimbleOutput": ".model",
    "NimblePcaLayer": ".pca",
    "NimbleTextureGenerator": ".tools.generate_texture",
    "RotQuaternionNimbleLayer": ".layers",
    "RotVectorNimbleLayer": ".layers",
}

if TYPE_CHECKING:
    from .layers import RotQuaternionNimbleLayer, RotVectorNimbleLayer
    from .model import NimbleBasic, NimbleOutput
    from .pca import NimblePcaLayer
    from .tools.generate_texture import NimbleTextureGenerator


def __getattr__(name: str) -> Any:
    """Load the requested geometry or texture symbol on demand."""
    module_name = _MODULE_BY_EXPORT.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
