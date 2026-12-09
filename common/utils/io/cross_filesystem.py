"""Load whole files before parsing across high-overhead filesystems."""

from __future__ import annotations

import json
import pickle
import warnings
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray

__all__ = [
    "load_json",
    "load_numpy",
    "load_pickle",
    "load_torch_checkpoint",
    "read_image_bgr",
    "read_image_rgb",
]


def read_image_bgr(path: str | Path) -> NDArray[np.uint8]:
    """Read one image as BGR uint8 HWC data.

    The encoded file is read into one byte payload before OpenCV decodes it,
    avoiding path-based decoder IO across mounted filesystems.

    Parameters
    ----------
    path : str or pathlib.Path
        Encoded image file.

    Returns
    -------
    numpy.ndarray
        BGR image. Shape: (H, W, 3). Dtype: uint8.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If OpenCV cannot decode the file as a color image.
    """
    image_path = Path(path)
    encoded = np.frombuffer(image_path.read_bytes(), dtype=np.uint8)
    try:
        image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError(f"Could not decode image: {image_path}") from error
    if image_bgr is None:
        raise ValueError(f"Could not decode image: {image_path}")
    return np.asarray(image_bgr, dtype=np.uint8)


def read_image_rgb(path: str | Path) -> NDArray[np.uint8]:
    """Read one image as RGB uint8 HWC data."""
    image_bgr = read_image_bgr(path)
    return np.asarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def load_json(path: str | Path) -> Any:
    """Load one JSON document after reading its complete encoded payload."""
    return json.loads(Path(path).read_bytes())


def load_pickle(path: str | Path) -> Any:
    """Load one trusted pickle after reading its complete encoded payload."""
    return pickle.loads(Path(path).read_bytes())


def load_numpy(
    path: str | Path, *, allow_pickle: bool = False
) -> NDArray[Any] | NpzFile:
    """Load one ``.npy`` or ``.npz`` payload from memory."""
    payload = Path(path).read_bytes()
    warnings.warn(
        "load_numpy reads the entire file into memory and cannot use mmap",
        RuntimeWarning,
        stacklevel=2,
    )
    return np.load(BytesIO(payload), allow_pickle=allow_pickle)


def load_torch_checkpoint(
    path: str | Path, *, map_location: Any = None, weights_only: bool | None = None
) -> Any:
    """Load one PyTorch checkpoint from memory."""
    payload = Path(path).read_bytes()
    warnings.warn(
        "load_torch_checkpoint reads the entire file into memory before decoding",
        RuntimeWarning,
        stacklevel=2,
    )
    import torch

    return torch.load(
        BytesIO(payload), map_location=map_location, weights_only=weights_only
    )
