"""Automatic mixed-precision contexts and gradient scaling."""

from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
from torch.amp import GradScaler

from ..recipe import PrecisionMode

__all__ = ["autocast_context", "create_gradient_scaler"]


def create_gradient_scaler(
    precision: PrecisionMode, device: torch.device
) -> GradScaler:
    """Build the GradScaler, enabled only for float16 mixed precision.

    Parameters
    ----------
    precision : PrecisionMode
        Requested precision mode.
    device : torch.device
        Device the scaler targets; mixed modes require CUDA.

    Returns
    -------
    GradScaler
        Disabled scaler for float32 and bfloat16 (bfloat16 needs no loss
        scaling), enabled scaler for float16.

    Raises
    ------
    ValueError
        If precision is not one of the supported mode strings.
    RuntimeError
        If a mixed mode is requested without CUDA, or bfloat16 is
        requested on hardware without bf16 support.
    """
    if precision not in {"float32", "float16-mixed", "bfloat16-mixed"}:
        raise ValueError(f"unsupported precision mode: {precision}")
    if precision != "float32" and device.type != "cuda":
        raise RuntimeError(f"precision '{precision}' requires a CUDA device")
    if precision == "bfloat16-mixed" and not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "precision 'bfloat16-mixed' is unsupported by this CUDA device"
        )
    return GradScaler(device="cuda", enabled=precision == "float16-mixed")


def autocast_context(
    precision: PrecisionMode, device: torch.device
) -> AbstractContextManager[Any]:
    """Return the autocast context for the mode; float32 needs none."""
    if precision == "float32":
        return nullcontext()
    dtype = torch.float16 if precision == "float16-mixed" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)
