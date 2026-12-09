"""Load the heatmap operator, building it on first use when necessary."""

import os
import subprocess
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor

__all__ = ["EdgeDecodeMode", "native_load_error", "try_decode_native"]

EdgeDecodeMode = Literal["analytic", "fit"]
_EDGE_MODES: dict[EdgeDecodeMode, int] = {"analytic": 0, "fit": 1}
_NATIVE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_NATIVE_DIR = Path(__file__).resolve().parent
_NATIVE_LOAD_ERRORS: dict[str, str] = {}
_NativeDecoder = Callable[
    [Tensor, int, int, float, int], tuple[Tensor, Tensor, Tensor]
]


def _build_backend(device_type: str) -> None:
    from .build import install

    print(f"Building native heatmap decoder for {device_type}...", file=sys.stderr)
    install(_NATIVE_DIR, cpu=device_type == "cpu", cuda=device_type == "cuda")


def _load_or_build(device_type: str) -> None:
    library = _NATIVE_DIR / f"heatmap_decode_{device_type}.so"
    from fcntl import LOCK_EX, flock

    directory_fd = os.open(_NATIVE_DIR, os.O_RDONLY | os.O_DIRECTORY)
    try:
        flock(directory_fd, LOCK_EX)
        try:
            if not library.is_file():
                raise OSError(f"missing shared library {library}")
            torch.ops.load_library(str(library))
        except OSError:
            _build_backend(device_type)
            torch.ops.load_library(str(library))
    finally:
        os.close(directory_fd)


@cache
def _load_native_decoder(device_type: str) -> _NativeDecoder | None:
    if device_type not in ("cpu", "cuda"):
        return None
    if device_type == "cuda" and _load_native_decoder("cpu") is None:
        return None
    try:
        _load_or_build(device_type)
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.CalledProcessError,
    ) as error:
        _NATIVE_LOAD_ERRORS[device_type] = f"{type(error).__name__}: {error}"
        print(
            f"Native heatmap decoder for {device_type} is unavailable: {error}. "
            "The auto backend falls back to PyTorch; the native backend raises.",
            file=sys.stderr,
        )
        return None
    return torch.ops.perview_heatmap_decode.decode.default


def native_load_error(device_type: str) -> str | None:
    """Return the recorded native build or load failure for *device_type*."""
    error = _NATIVE_LOAD_ERRORS.get(device_type)
    if error is None and device_type == "cuda":
        error = _NATIVE_LOAD_ERRORS.get("cpu")
    return error


def try_decode_native(
    heatmaps: Tensor,
    image_size: tuple[int, int],
    sigma_cells: float,
    edge_mode: EdgeDecodeMode,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Decode on the input device when its installed kernel supports the heatmap.

    Parameters
    ----------
    heatmaps : Tensor
        Raw responses of shape (B, J, Ht, Wt), in FP32, BF16 or FP16.
    image_size : tuple of int
        Crop height and width in px.
    sigma_cells : float
        Target Gaussian standard deviation in heatmap cells.
    edge_mode : EdgeDecodeMode
        Edge recovery strategy, either ``analytic`` or ``fit``.

    Returns
    -------
    tuple of Tensor or None
        Same-device FP32 means, covariances and confidences in that order.
        None selects the PyTorch implementation of the requested mode or
        indicates that the native build failed.
    """
    mode = _EDGE_MODES[edge_mode]
    if (
        torch.compiler.is_compiling()
        or heatmaps.ndim != 4
        or heatmaps.dtype not in _NATIVE_DTYPES
    ):
        return None
    height, width = heatmaps.shape[-2:]
    if height == 0 or width == 0:
        return None
    if heatmaps.is_cuda and (max(height, width) > 128 or height * width > 8192):
        return None
    decoder = _load_native_decoder(heatmaps.device.type)
    if decoder is None:
        return None
    return decoder(heatmaps, *image_size, sigma_cells, mode)
