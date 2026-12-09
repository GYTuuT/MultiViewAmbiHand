"""Public entry points for single-view metric root translation."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from .estimator import HeatmapTrans

if TYPE_CHECKING:
    from ..factory import create_heatmap_trans as create_heatmap_trans

__all__ = ["HeatmapTrans", "create_heatmap_trans"]


def __getattr__(name: str) -> Callable[..., HeatmapTrans]:
    """Resolve the factory on demand so the assembly module can import this package."""
    if name == "create_heatmap_trans":
        from ..factory import create_heatmap_trans

        return create_heatmap_trans
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
