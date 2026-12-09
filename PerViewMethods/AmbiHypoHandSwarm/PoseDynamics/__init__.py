"""Public entry points for single-view hand pose and causal motion."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from .estimator import PoseDynamics
from .memory import MotionMemory

if TYPE_CHECKING:
    from ..factory import create_pose_dynamics as create_pose_dynamics

__all__ = ["MotionMemory", "PoseDynamics", "create_pose_dynamics"]


def __getattr__(name: str) -> Callable[..., PoseDynamics]:
    """Resolve the factory on demand so the assembly module can import this package."""
    if name == "create_pose_dynamics":
        from ..factory import create_pose_dynamics

        return create_pose_dynamics
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
