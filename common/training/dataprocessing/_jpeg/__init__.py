"""Reconstruct JPEG-like RGB pixels using floating-point quantization tables."""

from ctypes import CDLL, c_bool, c_int
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

__all__ = ["reconstruct_jpeg_rgb", "require_jpeg_kernel"]

_SOURCE_DIR = Path(__file__).resolve().parent
_JPEG_LIBRARY_PATH = _SOURCE_DIR / "_jpeg_dct.so"
_LOADED_LIBRARIES: dict[Path, CDLL] = {}

# libjpeg's base luma and chroma tables (ITU-T T.81 Annex K examples).
# fmt: off
_QUANTIZATION_TABLES = np.array(
    [
        [
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99],
        ],
        [
            [17, 18, 24, 47, 99, 99, 99, 99],
            [18, 21, 26, 66, 99, 99, 99, 99],
            [24, 26, 56, 99, 99, 99, 99, 99],
            [47, 66, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
        ],
    ],
    dtype=np.float32,
).transpose(0, 2, 1).copy()
# fmt: on

_DCT_INDICES = np.arange(8, dtype=np.float64)
_DCT_BASIS = (
    0.5
    * np.cos(np.pi / 16 * _DCT_INDICES[:, None] * (2 * _DCT_INDICES[None, :] + 1))
).astype(np.float32)
_DCT_BASIS[0] *= np.sqrt(0.5)


def _open_library(path: Path) -> CDLL:
    library = CDLL(str(path))
    supported = library.jpeg_dct_supported
    reconstruct = library.jpeg_reconstruct_plane
    supported.argtypes = ()
    supported.restype = c_bool
    if not supported():
        raise RuntimeError("SingleWarp JPEG augmentation requires AVX2 and FMA.")

    pixels = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags="C_CONTIGUOUS")
    block = np.ctypeslib.ndpointer(
        dtype=np.float32, shape=(8, 8), flags="C_CONTIGUOUS"
    )
    reconstruct.argtypes = (pixels, pixels, c_int, c_int, block, block, block)
    reconstruct.restype = None
    return library


def _build_library(path: Path) -> CDLL:
    """Load the rebuilt kernel by an independent path before publishing it."""
    with TemporaryDirectory(prefix=".build-", dir=path.parent) as directory:
        candidate = Path(directory) / path.name
        target = os.path.relpath(candidate, _SOURCE_DIR)
        try:
            subprocess.run(
                ["make", f"JPEG_LIBRARY={target}"], cwd=_SOURCE_DIR, check=True
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(
                f"Cannot build the SingleWarp JPEG kernel at {path} "
                f"with GCC and Make: {error}"
            ) from error
        library = _open_library(candidate)
        candidate.replace(path)
        return library


def _load_library(path: Path) -> CDLL:
    library = _LOADED_LIBRARIES.get(path)
    if library is not None:
        return library

    from fcntl import LOCK_EX, flock

    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        flock(directory_fd, LOCK_EX)
        library = _LOADED_LIBRARIES.get(path)
        if library is None:
            try:
                library = _open_library(path)
            except (OSError, AttributeError):
                library = _build_library(path)
            _LOADED_LIBRARIES[path] = library
        return library
    finally:
        os.close(directory_fd)


def require_jpeg_kernel() -> None:
    """Load or build the native prerequisite for an enabled pipeline."""
    _load_library(_JPEG_LIBRARY_PATH)


def reconstruct_jpeg_rgb(
    image: NDArray[np.uint8], quality: float
) -> NDArray[np.uint8]:
    """Apply 4:2:0 and block quantization to a decoded RGB image.

    Image planes use replicated edges for partial 4:2:0 blocks. The continuous
    quality scale follows libjpeg for the supported range of 50 through 100.
    """
    reconstruct = _load_library(_JPEG_LIBRARY_PATH).jpeg_reconstruct_plane
    height, width = image.shape[:2]
    pad_bottom, pad_right = -height % 16, -width % 16
    ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    if pad_bottom or pad_right:
        ycrcb = cv2.copyMakeBorder(
            ycrcb, 0, pad_bottom, 0, pad_right, cv2.BORDER_REPLICATE
        )
    padded_height, padded_width = ycrcb.shape[:2]
    luma, cr, cb = cv2.split(ycrcb)

    scale = np.float32((100.0 - quality) / 50.0)
    steps = np.maximum(_QUANTIZATION_TABLES * scale, 1.0)
    inverse_steps = np.reciprocal(steps)
    decoded_planes = []
    for index, plane in enumerate((luma, cr, cb)):
        table_index = int(index != 0)
        if index:
            plane = cv2.resize(
                plane,
                (padded_width // 2, padded_height // 2),
                interpolation=cv2.INTER_AREA,
            )
        decoded = np.empty_like(plane)
        reconstruct(
            plane,
            decoded,
            *plane.shape,
            _DCT_BASIS,
            steps[table_index],
            inverse_steps[table_index],
        )
        if index:
            decoded = cv2.resize(
                decoded,
                (padded_width, padded_height),
                interpolation=cv2.INTER_LINEAR,
            )
        decoded_planes.append(decoded)
    rgb = cast(
        NDArray[np.uint8],
        cv2.cvtColor(cv2.merge(decoded_planes), cv2.COLOR_YCrCb2RGB),
    )
    return rgb[:height, :width].copy() if pad_bottom or pad_right else rgb
