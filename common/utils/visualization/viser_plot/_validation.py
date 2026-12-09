"""Validate external arrays before they cross the viser transport boundary."""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

_RESERVED_SCENE_ROOT = "/__viser_plot__"


def normalize_scene_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("scene node name must be a non-empty string")
    normalized = "/" + name.strip().strip("/")
    if normalized == _RESERVED_SCENE_ROOT or normalized.startswith(
        _RESERVED_SCENE_ROOT + "/"
    ):
        raise ValueError(
            f"scene node names under {_RESERVED_SCENE_ROOT!r} are reserved"
        )
    return normalized


def validate_vertices(vertices: np.ndarray) -> np.ndarray:
    return _validate_float_array("vertices", vertices, (-1, 3))


def validate_faces(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    values = np.asarray(faces)
    if values.ndim != 2 or values.shape[1] != 3 or values.shape[0] == 0:
        raise ValueError("faces must have non-empty shape (F, 3)")
    if values.dtype.kind not in "iu" or values.dtype.kind == "b":
        raise TypeError("faces must use an integer dtype")
    if np.any(values < 0) or np.any(values >= vertex_count):
        raise ValueError("faces contain an index outside the vertex range")
    return np.array(values, dtype=np.uint32, order="C", copy=True)


def validate_edges(edges: ArrayLike, point_count: int) -> np.ndarray:
    values = np.asarray(edges)
    if values.ndim != 2 or values.shape[1] != 2 or values.shape[0] == 0:
        raise ValueError("edges must have non-empty shape (E, 2)")
    if values.dtype.kind not in "iu" or values.dtype.kind == "b":
        raise TypeError("edges must use an integer dtype")
    if np.any(values < 0) or np.any(values >= point_count):
        raise ValueError("edges contain an index outside the point range")
    return np.array(values, dtype=np.uint32, order="C", copy=True)


def validate_points(points: np.ndarray) -> np.ndarray:
    return _validate_float_array("points", points, (-1, 3))


def validate_line_segments(points: np.ndarray) -> np.ndarray:
    return _validate_float_array("line segment points", points, (-1, 2, 3))


def validate_bounds(bounds: np.ndarray) -> np.ndarray:
    values = _validate_float_array("bounds", bounds, (2, 3), allow_empty=False)
    if np.any(values[1] < values[0]):
        raise ValueError("bounds maximum must be greater than or equal to minimum")
    return values


def validate_rgb(
    colors: np.ndarray | Sequence[int] | Sequence[float],
    *,
    expected_count: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    values = np.asarray(colors)
    allowed_shapes: set[tuple[int, ...]] = {(3,)}
    if expected_count is not None:
        allowed_shapes.add((expected_count, 3))
    if expected_shape is not None:
        allowed_shapes.add(expected_shape)
    if values.shape not in allowed_shapes:
        expected = " or ".join(str(shape) for shape in sorted(allowed_shapes))
        raise ValueError(f"RGB colors must have shape {expected}")
    if values.dtype.kind == "b" or values.dtype.kind not in "iuf":
        raise TypeError("RGB colors must use an integer or floating dtype")

    if values.dtype.kind in "iu":
        if np.any(values < 0) or np.any(values > 255):
            raise ValueError("integer RGB colors must lie in [0, 255]")
        return np.array(values, dtype=np.uint8, order="C", copy=True)

    if not np.all(np.isfinite(values)):
        raise ValueError("floating RGB colors must contain only finite values")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("floating RGB colors must lie in [0, 1]")
    return np.array(np.rint(values * 255.0), dtype=np.uint8, order="C", copy=True)


def validate_rgba(color: ArrayLike) -> np.ndarray:
    values = np.asarray(color)
    if values.shape != (4,):
        raise ValueError("RGBA color must have shape (4,)")
    if values.dtype.kind not in "iu" or values.dtype.kind == "b":
        raise TypeError("RGBA color must use an integer dtype")
    if np.any(values < 0) or np.any(values > 255):
        raise ValueError("RGBA color components must lie in [0, 255]")
    return np.array(values, dtype=np.uint8, order="C", copy=True)


def validate_intrinsics(intrinsics: ArrayLike) -> np.ndarray:
    values = np.asarray(intrinsics, dtype=np.float64)
    if values.shape != (3, 3) or not np.all(np.isfinite(values)):
        raise ValueError("camera intrinsics must have finite shape (3, 3)")
    if values[1, 1] <= 0.0:
        raise ValueError("camera fy must be positive")
    return values.copy()


def validate_rigid_transform(
    transform: ArrayLike, *, name: str = "transform"
) -> np.ndarray:
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6):
        raise ValueError(f"{name} must have homogeneous last row [0, 0, 0, 1]")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
        raise ValueError(f"{name} rotation must be orthonormal")
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-4):
        raise ValueError(f"{name} rotation determinant must be +1")
    return matrix.copy()


def validate_image(image: np.ndarray, *, allow_alpha: bool = True) -> np.ndarray:
    values = np.asarray(image)
    allowed_channels = (3, 4) if allow_alpha else (3,)
    if (
        values.ndim != 3
        or values.shape[0] == 0
        or values.shape[1] == 0
        or values.shape[2] not in allowed_channels
    ):
        channel_text = "3 or 4" if allow_alpha else "3"
        raise ValueError(f"image must have non-empty shape (H, W, {channel_text})")
    if values.dtype.kind == "b" or values.dtype.kind not in "iuf":
        raise TypeError("image must use an integer or floating dtype")

    if values.dtype.kind in "iu":
        if np.any(values < 0) or np.any(values > 255):
            raise ValueError("integer image values must lie in [0, 255]")
        return np.array(values, dtype=np.uint8, order="C", copy=True)

    if not np.all(np.isfinite(values)):
        raise ValueError("floating image values must contain only finite values")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("floating image values must lie in [0, 1]")
    return np.array(np.rint(values * 255.0), dtype=np.uint8, order="C", copy=True)


def validate_depth(
    depth: np.ndarray, *, image_shape: tuple[int, int], scale_to_meter: float
) -> np.ndarray:
    values = np.asarray(depth)
    if values.shape != image_shape:
        raise ValueError(f"depth must have shape {image_shape}")
    if values.dtype.kind == "b" or values.dtype.kind not in "iuf":
        raise TypeError("depth must use an integer or floating dtype")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("depth must contain finite, non-negative values")
    return np.array(values * scale_to_meter, dtype=np.float32, order="C", copy=True)


def validate_positive_float(
    name: str, value: float, *, allow_zero: bool = False
) -> float:
    converted = float(value)
    lower_bound_valid = converted >= 0.0 if allow_zero else converted > 0.0
    if not math.isfinite(converted) or not lower_bound_valid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return converted


def validate_fraction(name: str, value: float) -> float:
    converted = float(value)
    if not math.isfinite(converted) or not 0.0 <= converted <= 1.0:
        raise ValueError(f"{name} must be finite and lie in [0, 1]")
    return converted


def validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def validate_image_format(image_format: str) -> Literal["auto", "png", "jpeg"]:
    if image_format not in {"auto", "png", "jpeg"}:
        raise ValueError("image format must be auto, png, or jpeg")
    return image_format  # type: ignore[return-value]


def validate_jpeg_quality(jpeg_quality: int | None) -> int | None:
    if jpeg_quality is None:
        return None
    if (
        isinstance(jpeg_quality, bool)
        or not isinstance(jpeg_quality, int)
        or not 1 <= jpeg_quality <= 100
    ):
        raise ValueError("jpeg_quality must be None or an integer in [1, 100]")
    return jpeg_quality


def validate_glb_data(data: bytes) -> bytes:
    if not isinstance(data, bytes):
        raise TypeError("GLB data must be bytes")
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError("GLB data must start with a valid glTF binary header")

    version, declared_length = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise ValueError("GLB data must use glTF version 2")
    if declared_length != len(data):
        raise ValueError("GLB header length does not match the byte payload")

    json_length, json_chunk_type = struct.unpack_from("<II", data, 12)
    if json_chunk_type != 0x4E4F534A or 20 + json_length > len(data):
        raise ValueError("GLB data does not contain a valid JSON chunk")
    try:
        document = json.loads(data[20 : 20 + json_length].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("GLB JSON chunk is invalid") from exc

    for collection_name in ("buffers", "images"):
        for item in document.get(collection_name, []):
            uri = item.get("uri")
            if uri is not None and not str(uri).startswith("data:"):
                raise ValueError("GLB assets must not reference external URIs")
    return bytes(data)


def scaled_copy(values: np.ndarray, scale_to_meter: float) -> np.ndarray:
    return np.array(values * scale_to_meter, dtype=np.float32, order="C", copy=True)


def _validate_float_array(
    name: str,
    values: np.ndarray,
    expected_shape: tuple[int, ...],
    *,
    allow_empty: bool = False,
) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind == "b" or array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must use a numeric dtype")
    if array.ndim != len(expected_shape):
        raise ValueError(f"{name} must have shape {expected_shape}")
    for actual, expected in zip(array.shape, expected_shape, strict=True):
        if expected != -1 and actual != expected:
            raise ValueError(f"{name} must have shape {expected_shape}")
    if not allow_empty and array.shape[0] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.array(array, dtype=np.float32, order="C", copy=True)
