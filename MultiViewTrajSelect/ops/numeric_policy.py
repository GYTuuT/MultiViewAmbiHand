"""Floating-point contracts at selector resource and execution boundaries."""

from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

import torch

__all__ = ["validate_dtype", "without_autocast"]

_P = ParamSpec("_P")
_R = TypeVar("_R")


def validate_dtype(dtype: torch.dtype) -> None:
    """Reject precision modes unsupported by the selector's numerical solvers."""
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(
            f"Selector dtype must be torch.float32 or torch.float64, got {dtype}"
        )


def without_autocast(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Keep selector arithmetic in its explicit dtype under an outer AMP context.

    CPU/CUDA autocast contexts are restored on return, including exceptions.
    Backend matmul policy remains caller-owned; IEEE FP32 comparisons require
    the execution entry point to use the highest float32 matmul precision.
    """

    @wraps(function)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with (
            torch.autocast("cpu", enabled=False),
            torch.autocast("cuda", enabled=False),
        ):
            return function(*args, **kwargs)

    return wrapped
