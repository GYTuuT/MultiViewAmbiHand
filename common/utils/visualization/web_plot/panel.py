"""Provide reusable 2D and 3D Plotly primitives and domain compositions."""

from __future__ import annotations

import io
from base64 import b64encode
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
import plotly.graph_objects as go
from numpy.typing import ArrayLike, NDArray
from PIL import Image

_PanelKind: TypeAlias = Literal["image", "xy", "scene3d"]


@dataclass(frozen=True)
class _TraceEntry:
    trace: Any
    geometry: NDArray[np.float64] | None = None


class _Panel:
    """Collect traces that share one coordinate system and grid position."""

    def __init__(
        self,
        row: int,
        col: int,
        kind: _PanelKind,
        title: str | None = None,
        colspan: int = 1,
    ) -> None:
        self.row = row
        self.col = col
        self.kind = kind
        self.title = title
        self.colspan = colspan
        self._traces: list[_TraceEntry] = []
        self._image_shape: tuple[int, int] | None = None

    def add_image(self, image: ArrayLike, *, name: str = "") -> None:
        """Add a compact RGB or RGBA image without modifying the input."""

        self._require_kind("image", "images")
        image_uint8 = _as_image_uint8(image)
        self._set_image_shape(image_uint8.shape[:2])
        image_format = "JPEG" if image_uint8.shape[2] == 3 else "PNG"
        buffer = io.BytesIO()
        save_options = {"quality": 80} if image_format == "JPEG" else {}
        Image.fromarray(image_uint8).save(
            buffer, format=image_format, **save_options
        )
        media_type = image_format.lower()
        source = f"data:image/{media_type};base64," + b64encode(
            buffer.getvalue()
        ).decode("ascii")
        trace = go.Image(source=source, name=name, hoverinfo="skip")
        self._traces.append(_TraceEntry(trace))

    def add_heatmap(
        self,
        values: ArrayLike,
        *,
        name: str = "",
        colorscale: str = "Magma",
        opacity: float = 1.0,
    ) -> None:
        """Add a scalar field in top-left-origin image coordinates."""

        self._require_kind("image", "heatmaps")
        value_array = _as_finite_array(values, dimensions=2, label="values")
        self._set_image_shape(value_array.shape)
        trace = go.Heatmap(
            z=value_array.astype(np.float32),
            name=name,
            colorscale=colorscale,
            opacity=_validate_opacity(opacity),
            hoverinfo="skip",
            showscale=False,
            showlegend=False,
        )
        self._traces.append(_TraceEntry(trace))

    def add_points2d(
        self,
        points: ArrayLike,
        *,
        name: str = "",
        color: str = "#38bdf8",
        size: float = 6.0,
        opacity: float = 1.0,
        max_points: int | None = None,
    ) -> None:
        """Add 2D points with deterministic optional subsampling."""

        self._require_2d("2D points")
        point_array = _as_points(points, 2, label="points")
        displayed_points = _subsample_points(point_array, max_points)
        trace = go.Scatter(
            x=displayed_points[:, 0],
            y=displayed_points[:, 1],
            mode="markers",
            marker={"color": color, "size": size},
            name=name,
            opacity=_validate_opacity(opacity),
            hoverinfo="skip",
            showlegend=False,
        )
        self._traces.append(_TraceEntry(trace, geometry=displayed_points))

    def add_points3d(
        self,
        points: ArrayLike,
        *,
        name: str = "",
        color: str = "#38bdf8",
        size: float = 4.0,
        opacity: float = 1.0,
        max_points: int | None = None,
    ) -> None:
        """Add 3D points with deterministic optional subsampling."""

        self._require_kind("scene3d", "3D points")
        point_array = _as_points(points, 3, label="points")
        displayed_points = _subsample_points(point_array, max_points)
        trace = go.Scatter3d(
            x=displayed_points[:, 0],
            y=displayed_points[:, 1],
            z=displayed_points[:, 2],
            mode="markers",
            marker={"color": color, "size": size},
            name=name,
            opacity=_validate_opacity(opacity),
            hoverinfo="skip",
            showlegend=False,
        )
        self._traces.append(_TraceEntry(trace, geometry=displayed_points))

    def add_line2d(
        self,
        points: ArrayLike,
        *,
        name: str = "",
        color: str = "#a3e635",
        width: float = 3.0,
        show_markers: bool = False,
        marker_size: float = 6.0,
        marker_color: str | None = None,
        opacity: float = 1.0,
    ) -> None:
        """Connect 2D points as one continuous polyline."""

        self._require_2d("2D lines")
        point_array = _as_points(points, 2, label="points")
        trace = _line_trace(
            point_array,
            name=name,
            color=color,
            width=width,
            show_markers=show_markers,
            marker_size=marker_size,
            marker_color=marker_color,
            opacity=opacity,
        )
        self._traces.append(_TraceEntry(trace, geometry=point_array))

    def add_line3d(
        self,
        points: ArrayLike,
        *,
        name: str = "",
        color: str = "#a3e635",
        width: float = 4.0,
        show_markers: bool = False,
        marker_size: float = 4.0,
        marker_color: str | None = None,
        opacity: float = 1.0,
    ) -> None:
        """Connect 3D points as one continuous polyline."""

        self._require_kind("scene3d", "3D lines")
        point_array = _as_points(points, 3, label="points")
        trace = _line_trace(
            point_array,
            name=name,
            color=color,
            width=width,
            show_markers=show_markers,
            marker_size=marker_size,
            marker_color=marker_color,
            opacity=opacity,
        )
        self._traces.append(_TraceEntry(trace, geometry=point_array))

    def add_segments2d(
        self,
        segments: ArrayLike,
        *,
        name: str = "",
        color: str = "#a3e635",
        width: float = 3.0,
        opacity: float = 1.0,
    ) -> None:
        """Add independent 2D line segments without connecting neighbors."""

        self._require_2d("2D segments")
        segment_array = _as_segments(segments, 2)
        trace = _segment_trace(
            segment_array, name=name, color=color, width=width, opacity=opacity
        )
        self._traces.append(
            _TraceEntry(trace, geometry=segment_array.reshape(-1, 2))
        )

    def add_segments3d(
        self,
        segments: ArrayLike,
        *,
        name: str = "",
        color: str = "#a3e635",
        width: float = 4.0,
        opacity: float = 1.0,
    ) -> None:
        """Add independent 3D line segments without connecting neighbors."""

        self._require_kind("scene3d", "3D segments")
        segment_array = _as_segments(segments, 3)
        trace = _segment_trace(
            segment_array, name=name, color=color, width=width, opacity=opacity
        )
        self._traces.append(
            _TraceEntry(trace, geometry=segment_array.reshape(-1, 3))
        )

    def add_mesh3d(
        self,
        vertices: ArrayLike,
        faces: ArrayLike,
        *,
        name: str = "",
        color: str = "#38bdf8",
        vertex_colors: ArrayLike | None = None,
        opacity: float = 0.8,
        flat_shading: bool = False,
        lighting: Mapping[str, float] | None = None,
    ) -> None:
        """Add a styled triangular mesh without modifying source geometry."""

        self._require_kind("scene3d", "meshes")
        vertex_array = _as_points(vertices, 3, label="vertices")
        face_array = _as_faces(faces, len(vertex_array))
        vertex_color_array = None
        if vertex_colors is not None:
            vertex_color_array = _as_vertex_colors(vertex_colors, len(vertex_array))
        trace = go.Mesh3d(
            x=vertex_array[:, 0],
            y=vertex_array[:, 1],
            z=vertex_array[:, 2],
            i=face_array[:, 0],
            j=face_array[:, 1],
            k=face_array[:, 2],
            name=name,
            color=color,
            vertexcolor=vertex_color_array,
            opacity=_validate_opacity(opacity),
            flatshading=flat_shading,
            lighting=None if lighting is None else dict(lighting),
            hoverinfo="skip",
            showlegend=False,
            showscale=False,
        )
        self._traces.append(
            _TraceEntry(trace, geometry=vertex_array[np.unique(face_array)])
        )

    def add_skeleton(
        self,
        points: ArrayLike,
        edges: ArrayLike,
        *,
        name: str = "",
        color: str = "#fbbf24",
        width: float = 4.0,
        joint_size: float = 6.0,
        opacity: float = 1.0,
    ) -> None:
        """Compose segment and point primitives into a skeleton."""

        coordinate_count = 3 if self.kind == "scene3d" else 2
        point_array = _as_points(points, coordinate_count, label="points")
        edge_array = _as_edges(edges, len(point_array))
        if len(edge_array):
            segment_method = (
                self.add_segments3d if coordinate_count == 3 else self.add_segments2d
            )
            segment_method(
                point_array[edge_array],
                name=name,
                color=color,
                width=width,
                opacity=opacity,
            )
        point_method = (
            self.add_points3d if coordinate_count == 3 else self.add_points2d
        )
        point_method(
            point_array, name=name, color=color, size=joint_size, opacity=opacity
        )

    def add_camera_frustum(
        self,
        world_to_camera: ArrayLike,
        intrinsics: ArrayLike,
        image_size: tuple[int, int],
        *,
        depth: float = 0.1,
        name: str = "",
        color: str = "#a78bfa",
        width: float = 3.0,
        opacity: float = 1.0,
    ) -> None:
        """Compose 3D segments into an OpenCV camera frustum."""

        self._require_kind("scene3d", "camera frustums")
        frustum_points = _camera_frustum_points(
            world_to_camera, intrinsics, image_size, depth
        )
        frustum_edges = np.asarray(
            [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]],
            dtype=np.int64,
        )
        self.add_segments3d(
            frustum_points[frustum_edges],
            name=name,
            color=color,
            width=width,
            opacity=opacity,
        )

    def _require_kind(self, expected: _PanelKind, content: str) -> None:
        if self.kind != expected:
            raise TypeError(
                f"Panel kind {self.kind!r} cannot contain {content}; "
                f"expected {expected!r}"
            )

    def _require_2d(self, content: str) -> None:
        if self.kind not in ("image", "xy"):
            raise TypeError(
                f"Panel kind {self.kind!r} cannot contain {content}; "
                "expected 'image' or 'xy'"
            )

    def _set_image_shape(self, shape: tuple[int, ...]) -> None:
        image_shape = (int(shape[0]), int(shape[1]))
        if self._image_shape is not None and self._image_shape != image_shape:
            raise ValueError(
                "Image-space layers must share dimensions; "
                f"expected {self._image_shape}, received {image_shape}"
            )
        self._image_shape = image_shape


def _line_trace(
    points: NDArray[np.float64],
    *,
    name: str,
    color: str,
    width: float,
    show_markers: bool,
    marker_size: float,
    marker_color: str | None,
    opacity: float,
) -> go.Scatter | go.Scatter3d:
    trace_type = go.Scatter if points.shape[1] == 2 else go.Scatter3d
    coordinates: dict[str, object] = {"x": points[:, 0], "y": points[:, 1]}
    if points.shape[1] == 3:
        coordinates["z"] = points[:, 2]
    return trace_type(
        **coordinates,
        mode="lines+markers" if show_markers else "lines",
        line={"color": color, "width": width},
        marker={
            "color": color if marker_color is None else marker_color,
            "size": marker_size,
        },
        name=name,
        opacity=_validate_opacity(opacity),
        hoverinfo="skip",
        showlegend=False,
    )


def _segment_trace(
    segments: NDArray[np.float64],
    *,
    name: str,
    color: str,
    width: float,
    opacity: float,
) -> go.Scatter | go.Scatter3d:
    coordinates = _segmented_coordinates(segments)
    trace_type = go.Scatter if segments.shape[2] == 2 else go.Scatter3d
    trace_coordinates: dict[str, object] = {"x": coordinates[0], "y": coordinates[1]}
    if segments.shape[2] == 3:
        trace_coordinates["z"] = coordinates[2]
    return trace_type(
        **trace_coordinates,
        mode="lines",
        line={"color": color, "width": width},
        name=name,
        opacity=_validate_opacity(opacity),
        hoverinfo="skip",
        showlegend=False,
    )


def _as_image_uint8(image: ArrayLike) -> NDArray[np.uint8]:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in (3, 4) or 0 in array.shape[:2]:
        raise ValueError("image must have shape (H, W, 3) or (H, W, 4)")
    if array.dtype == np.uint8:
        return array.copy()
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError("image dtype must be uint8 or floating point")
    if not np.isfinite(array).all() or array.min() < 0.0 or array.max() > 1.0:
        raise ValueError("floating point image values must be finite and in [0, 1]")
    return np.rint(array * 255.0).astype(np.uint8)


def _as_finite_array(
    values: ArrayLike, *, dimensions: int, label: str
) -> NDArray[np.float64]:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must contain numeric values") from error
    if array.ndim != dimensions or any(size == 0 for size in array.shape):
        raise ValueError(f"{label} must be a non-empty {dimensions}D array")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain only finite values")
    return array.copy()


def _as_points(
    points: ArrayLike, coordinate_count: int, *, label: str
) -> NDArray[np.float64]:
    array = _as_finite_array(points, dimensions=2, label=label)
    if array.shape[1] != coordinate_count:
        raise ValueError(
            f"{label} must have shape (N, {coordinate_count}); received {array.shape}"
        )
    return array


def _as_segments(segments: ArrayLike, coordinate_count: int) -> NDArray[np.float64]:
    array = _as_finite_array(segments, dimensions=3, label="segments")
    if array.shape[1:] != (2, coordinate_count):
        raise ValueError(
            f"segments must have shape (S, 2, {coordinate_count}); "
            f"received {array.shape}"
        )
    return array


def _as_edges(edges: ArrayLike, point_count: int) -> NDArray[np.int64]:
    array = np.asarray(edges)
    if array.ndim != 2 or array.shape[1:] != (2,):
        raise ValueError("edges must have shape (E, 2)")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError("edges must contain integer joint indices")
    edge_array = array.astype(np.int64, copy=True)
    if len(edge_array) and (edge_array.min() < 0 or edge_array.max() >= point_count):
        raise ValueError("edges contain indices outside the joint range")
    return edge_array


def _as_faces(faces: ArrayLike, vertex_count: int) -> NDArray[np.int64]:
    array = np.asarray(faces)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3) with at least one face")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError("faces must contain integer vertex indices")
    face_array = array.astype(np.int64, copy=True)
    if face_array.min() < 0 or face_array.max() >= vertex_count:
        raise ValueError("faces contain indices outside the vertex range")
    return face_array


def _as_vertex_colors(colors: ArrayLike, vertex_count: int) -> NDArray[np.uint8]:
    array = np.asarray(colors)
    if array.ndim != 2 or array.shape not in ((vertex_count, 3), (vertex_count, 4)):
        raise ValueError(
            "vertex_colors must have shape (V, 3) or (V, 4) matching vertices"
        )
    if array.dtype == np.uint8:
        return array.copy()
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError("vertex_colors dtype must be uint8 or floating point")
    if not np.isfinite(array).all() or array.min() < 0.0 or array.max() > 1.0:
        raise ValueError("floating point vertex_colors must be finite and in [0, 1]")
    return np.rint(array * 255.0).astype(np.uint8)


def _validate_opacity(opacity: float) -> float:
    value = float(opacity)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("opacity must be finite and in [0, 1]")
    return value


def _subsample_points(
    points: NDArray[np.float64], max_points: int | None
) -> NDArray[np.float64]:
    if max_points is None:
        return points
    if (
        not isinstance(max_points, int)
        or isinstance(max_points, bool)
        or max_points <= 0
    ):
        raise ValueError("max_points must be a positive integer")
    if len(points) <= max_points:
        return points
    indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
    return points[indices].copy()


def _segmented_coordinates(
    segments: NDArray[np.float64],
) -> tuple[list[float | None], ...]:
    coordinates: list[list[float | None]] = [[] for _ in range(segments.shape[2])]
    for segment in segments:
        for axis, values in enumerate(coordinates):
            values.extend([segment[0, axis], segment[1, axis], None])
    return tuple(coordinates)


def _camera_frustum_points(
    world_to_camera: ArrayLike,
    intrinsics: ArrayLike,
    image_size: tuple[int, int],
    depth: float,
) -> NDArray[np.float64]:
    extrinsic = _as_finite_array(
        world_to_camera, dimensions=2, label="world_to_camera"
    )
    if extrinsic.shape != (4, 4):
        raise ValueError("world_to_camera must have shape (4, 4)")
    if not np.allclose(extrinsic[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError("world_to_camera must be a homogeneous transform")
    rotation = extrinsic[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError("world_to_camera rotation must be orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
        raise ValueError("world_to_camera rotation must have determinant +1")

    intrinsic_matrix = _as_finite_array(intrinsics, dimensions=2, label="intrinsics")
    if intrinsic_matrix.shape != (3, 3):
        raise ValueError("intrinsics must have shape (3, 3)")
    if np.linalg.matrix_rank(intrinsic_matrix) < 3:
        raise ValueError("intrinsics must be invertible")
    if not np.allclose(intrinsic_matrix[2], [0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError("intrinsics must use the OpenCV last row [0, 0, 1]")
    if intrinsic_matrix[0, 0] <= 0.0 or intrinsic_matrix[1, 1] <= 0.0:
        raise ValueError("intrinsics focal lengths must be positive")
    if (
        not isinstance(image_size, tuple)
        or len(image_size) != 2
        or any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in image_size
        )
    ):
        raise ValueError("image_size must be a positive (height, width) tuple")
    depth_value = float(depth)
    if not np.isfinite(depth_value) or depth_value <= 0.0:
        raise ValueError("depth must be finite and positive")

    height, width = image_size
    pixels = np.asarray(
        [
            [0.0, 0.0, 1.0],
            [width - 1.0, 0.0, 1.0],
            [width - 1.0, height - 1.0, 1.0],
            [0.0, height - 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    camera_rays = pixels @ np.linalg.inv(intrinsic_matrix).T
    camera_corners = camera_rays * (depth_value / camera_rays[:, 2:3])
    camera_points = np.concatenate(
        [np.zeros((1, 3), dtype=np.float64), camera_corners], axis=0
    )
    homogeneous_camera = np.concatenate(
        [camera_points, np.ones((5, 1), dtype=np.float64)], axis=1
    )
    return (homogeneous_camera @ np.linalg.inv(extrinsic).T)[:, :3].copy()
