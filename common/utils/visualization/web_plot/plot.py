"""Provide the single public interface for lightweight Plotly boards."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, TypeAlias, cast

import numpy as np
import plotly.graph_objects as go
from numpy.typing import ArrayLike
from plotly.subplots import make_subplots

from .panel import _Panel, _PanelKind
from .theme import CATEGORICAL_COLORS, PLOTLY_CONFIG, make_midnight_template

PlotPosition: TypeAlias = tuple[int, int]
TwoDSpace: TypeAlias = Literal["image", "xy"]


class WebPlot:
    """Build complete multi-panel web plots through one public object.

    The class owns grid layout, panel creation, trace collection, and output so
    callers never need to assemble lower-level plotting objects. Each add method
    creates the panel at ``pos`` on first use and reuses it thereafter. Explicit
    coordinate-space conflicts fail instead of silently changing image or
    Cartesian semantics.

    Parameters
    ----------
    rows, cols : int, default=1
        Positive subplot-grid dimensions.
    title : str | None, default=None
        Optional figure title.

    Attributes
    ----------
    colors : tuple[str, ...]
        Shared categorical palette for caller-selected trace colors.

    Examples
    --------
    >>> plot = WebPlot(1, 2)
    >>> plot.add_points2d([[0.0, 1.0]], pos=(1, 1))
    >>> plot.add_points3d([[0.0, 1.0, 2.0]], pos=(1, 2))
    >>> figure = plot.to_figure()

    """

    colors = CATEGORICAL_COLORS

    def __init__(
        self, rows: int = 1, cols: int = 1, *, title: str | None = None
    ) -> None:
        if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
            raise ValueError("rows must be a positive integer")
        if not isinstance(cols, int) or isinstance(cols, bool) or cols <= 0:
            raise ValueError("cols must be a positive integer")
        self.rows = rows
        self.cols = cols
        self.title = title
        self._panels: dict[PlotPosition, _Panel] = {}
        self._occupied: set[PlotPosition] = set()

    def add_image(
        self,
        image: ArrayLike,
        *,
        pos: PlotPosition = (1, 1),
        panel_title: str | None = None,
        colspan: int | None = None,
        name: str = "",
    ) -> None:
        """Add an RGB or RGBA image at a grid position.

        Parameters
        ----------
        image : ArrayLike
            Pixels with shape (H, W, 3) or (H, W, 4). Values must be uint8 in
            ``[0, 255]`` or finite floating point in ``[0, 1]``.
        pos : tuple[int, int], default=(1, 1)
            One-based ``(row, column)`` grid position.
        panel_title : str | None, default=None
            Title used when the panel is first created.
        colspan : int | None, default=None
            Initial panel span. ``None`` means one column on creation and imposes
            no constraint when reusing a panel.
        name : str, default=""
            Trace name retained for figure inspection.
        """

        panel = self._panel_for(pos, "image", panel_title, colspan)
        panel.add_image(image, name=name)

    def add_heatmap(
        self,
        values: ArrayLike,
        *,
        pos: PlotPosition = (1, 1),
        panel_title: str | None = None,
        colspan: int | None = None,
        name: str = "",
        colorscale: str = "Magma",
        opacity: float = 1.0,
    ) -> None:
        """Add an image-space scalar field at a grid position.

        Parameters
        ----------
        values : ArrayLike
            Finite scalar field with shape (H, W).
        pos : tuple[int, int], default=(1, 1)
            One-based ``(row, column)`` grid position.
        panel_title : str | None, default=None
            Title used when the panel is first created.
        colspan : int | None, default=None
            Initial panel span or no reuse constraint when ``None``.
        name, colorscale, opacity
            Plotly trace name, colorscale, and opacity in ``[0, 1]``.
        """

        panel = self._panel_for(pos, "image", panel_title, colspan)
        panel.add_heatmap(values, name=name, colorscale=colorscale, opacity=opacity)

    def add_points2d(
        self,
        points: ArrayLike,
        *,
        pos: PlotPosition = (1, 1),
        space: TwoDSpace | None = None,
        panel_title: str | None = None,
        colspan: int | None = None,
        name: str = "",
        color: str = "#38bdf8",
        size: float = 6.0,
        opacity: float = 1.0,
        max_points: int | None = None,
    ) -> None:
        """Add points to an image or Cartesian panel.

        Parameters
        ----------
        points : ArrayLike
            Finite coordinates. Shape: (N, 2).
        pos : tuple[int, int], default=(1, 1)
            One-based ``(row, column)`` grid position.
        space : {"image", "xy"} | None, default=None
            Required coordinate space. ``None`` reuses an existing 2D panel or
            creates a Cartesian panel when the position is empty.
        panel_title : str | None, default=None
            Title used when the panel is first created.
        colspan : int | None, default=None
            Initial panel span or no reuse constraint when ``None``.
        name, color, size, opacity, max_points
            Marker styling, opacity in ``[0, 1]``, and positive deterministic
            display limit.
        """

        panel = self._panel_for_2d(pos, space, panel_title, colspan)
        panel.add_points2d(
            points,
            name=name,
            color=color,
            size=size,
            opacity=opacity,
            max_points=max_points,
        )

    def add_points3d(
        self,
        points: ArrayLike,
        *,
        pos: PlotPosition = (1, 1),
        panel_title: str | None = None,
        colspan: int | None = None,
        name: str = "",
        color: str = "#38bdf8",
        size: float = 4.0,
        opacity: float = 1.0,
        max_points: int | None = None,
    ) -> None:
        """Add points to a three-dimensional scene panel.

        Parameters
        ----------
        points : ArrayLike
            Finite scene coordinates. Shape: (N, 3).
        pos : tuple[int, int], default=(1, 1)
            One-based ``(row, column)`` grid position.
        panel_title : str | None, default=None
            Title used when the panel is first created.
        colspan : int | None, default=None
            Initial panel span or no reuse constraint when ``None``.
        name, color, size, opacity, max_points
            Marker styling, opacity in ``[0, 1]``, and positive deterministic
            display limit.
        """

        panel = self._panel_for(pos, "scene3d", panel_title, colspan)
        panel.add_points3d(
            points,
            name=name,
            color=color,
            size=size,
            opacity=opacity,
            max_points=max_points,
        )

    def add_line2d(
        self,
        points: ArrayLike,
        *,
        pos: PlotPosition = (1, 1),
        space: TwoDSpace | None = None,
        panel_title: str | None = None,
        colspan: int | None = None,
        name: str = "",
        color: str = "#a3e635",
        width: float = 3.0,
        show_markers: bool = False,
        marker_size: float = 6.0,
        marker_color: str | None = None,
        opacity: float = 1.0,
    ) -> None:
        """Add a continuous line to an image or Cartesian panel.

        Parameters
        ----------
        points : ArrayLike
            Ordered finite coordinates. Shape: (N, 2).
        pos : tuple[int, int], default=(1, 1)
            One-based ``(row, column)`` grid position.
        space : {"image", "xy"} | None, default=None
            Required coordinate space. ``None`` reuses an existing 2D panel or
            creates a Cartesian panel when the position is empty.
        panel_title : str | None, default=None
            Title used when the panel is first created.
        colspan : int | None, default=None
            Initial panel span or no reuse constraint when ``None``.
        name, color, width, show_markers, marker_size, marker_color, opacity
            Line and optional marker styling. Opacity must be in ``[0, 1]``.
        """

        panel = self._panel_for_2d(pos, space, panel_title, colspan)
        panel.add_line2d(
            points,
            name=name,
            color=color,
            width=width,
            show_markers=show_markers,
            marker_size=marker_size,
            marker_color=marker_color,
            opacity=opacity,
        )

    def add_line3d(
        self,
        points: ArrayLike,
        *,
        pos: PlotPosition = (1, 1),
        panel_title: str | None = None,
        colspan: int | None = None,
        name: str = "",
        color: str = "#a3e635",
        width: float = 4.0,
        show_markers: bool = False,
        marker_size: float = 4.0,
        marker_color: str | None = None,
        opacity: float = 1.0,
    ) -> None:
        """Add a continuous line to a three-dimensional scene panel.

        Parameters
        ----------
        points : ArrayLike
            Ordered finite scene coordinates. Shape: (N, 3).
        pos : tuple[int, int], default=(1, 1)
            One-based ``(row, column)`` grid position.
        panel_title : str | None, default=None
            Title used when the panel is first created.
        colspan : int | None, default=None
            Initial panel span or no reuse constraint when ``None``.
        name, color, width, show_markers, marker_size, marker_color, opacity
            Line and optional marker styling. Opacity must be in ``[0, 1]``.
        """

        panel = self._panel_for(pos, "scene3d", panel_title, colspan)
        panel.add_line3d(
            points,
            name=name,
            color=color,
            width=width,
            show_markers=show_markers,
            marker_size=marker_size,
            marker_color=marker_color,
            opacity=opacity,
        )

    def add_segments2d(
        self,
        segments: ArrayLike,
        *,
        pos: PlotPosition = (1, 1),
        space: TwoDSpace | None = None,
        panel_title: str | None = None,
        colspan: int | None = None,
        name: str = "",
        color: str = "#a3e635",
        width: float = 3.0,
        opacity: float = 1.0,
    ) -> None:
        """Add independent segments to an image or Cartesian panel.

        Parameters
        ----------
        segments : ArrayLike
            Segment endpoints. Shape: (S, 2, 2).
        pos : tuple[int, int], default=(1, 1)
            One-based ``(row, column)`` grid position.
        space : {"image", "xy"} | None, default=None
            Required coordinate space. ``None`` reuses an existing 2D panel or
            creates a Cartesian panel when the position is empty.
        panel_title : str | None, default=None
            Title used when the panel is first created.
        colspan : int | None, default=None
            Initial panel span or no reuse constraint when ``None``.
        name, color, width, opacity
            Segment styling with opacity in ``[0, 1]``.
        """

        panel = self._panel_for_2d(pos, space, panel_title, colspan)
        panel.add_segments2d(
            segments, name=name, color=color, width=width, opacity=opacity
        )

    def add_segments3d(
        self,
        segments: ArrayLike,
        *,
        pos: PlotPosition = (1, 1),
        panel_title: str | None = None,
        colspan: int | None = None,
        name: str = "",
        color: str = "#a3e635",
        width: float = 4.0,
        opacity: float = 1.0,
    ) -> None:
        """Add independent segments to a three-dimensional scene panel.

        Parameters
        ----------
        segments : ArrayLike
            Segment endpoints. Shape: (S, 2, 3).
        pos : tuple[int, int], default=(1, 1)
            One-based ``(row, column)`` grid position.
        panel_title : str | None, default=None
            Title used when the panel is first created.
        colspan : int | None, default=None
            Initial panel span or no reuse constraint when ``None``.
        name, color, width, opacity
            Segment styling with opacity in ``[0, 1]``.
        """

        panel = self._panel_for(pos, "scene3d", panel_title, colspan)
        panel.add_segments3d(
            segments, name=name, color=color, width=width, opacity=opacity
        )

    def add_mesh3d(
        self,
        vertices: ArrayLike,
        faces: ArrayLike,
        *,
        pos: PlotPosition = (1, 1),
        panel_title: str | None = None,
        colspan: int | None = None,
        name: str = "",
        color: str = "#38bdf8",
        vertex_colors: ArrayLike | None = None,
        opacity: float = 0.8,
        flat_shading: bool = False,
        lighting: Mapping[str, float] | None = None,
    ) -> None:
        """Add a triangular mesh to a three-dimensional scene panel.

        Flat shading uses one normal per triangle, while smooth shading
        interpolates vertex normals. ``lighting`` exposes Plotly's Mesh3d
        lighting fields so callers can choose scale-appropriate normal epsilons
        without assembling lower-level traces.

        Parameters
        ----------
        vertices : ArrayLike
            Finite scene coordinates. Shape: (V, 3).
        faces : ArrayLike
            Zero-based triangle indices. Shape: (F, 3).
        pos : tuple[int, int], default=(1, 1)
            One-based ``(row, column)`` grid position.
        panel_title : str | None, default=None
            Title used when the panel is first created.
        colspan : int | None, default=None
            Initial panel span or no reuse constraint when ``None``.
        name, color, vertex_colors, opacity
            Surface styling and optional per-vertex RGB/RGBA values with shape
            (V, 3) or (V, 4). Colors may be uint8 in ``[0, 255]`` or finite
            floating point in ``[0, 1]``; opacity must be in ``[0, 1]``.
        flat_shading : bool, default=False
            Whether each triangle uses its own face normal instead of smooth
            vertex-normal interpolation.
        lighting : Mapping[str, float] | None, default=None
            Optional Plotly Mesh3d lighting fields. Common entries include
            ``ambient``, ``diffuse``, ``specular``, ``roughness``, ``fresnel``,
            ``vertexnormalsepsilon``, and ``facenormalsepsilon``. Plotly
            validates names and value ranges.
        """

        panel = self._panel_for(pos, "scene3d", panel_title, colspan)
        panel.add_mesh3d(
            vertices,
            faces,
            name=name,
            color=color,
            vertex_colors=vertex_colors,
            opacity=opacity,
            flat_shading=flat_shading,
            lighting=lighting,
        )

    def add_skeleton(
        self,
        points: ArrayLike,
        edges: ArrayLike,
        *,
        pos: PlotPosition = (1, 1),
        space: Literal["image", "xy", "scene3d"] | None = None,
        panel_title: str | None = None,
        colspan: int | None = None,
        name: str = "",
        color: str = "#fbbf24",
        width: float = 4.0,
        joint_size: float = 6.0,
        opacity: float = 1.0,
    ) -> None:
        """Add a linked skeleton to an image, Cartesian, or scene panel.

        Parameters
        ----------
        points : ArrayLike
            Joint coordinates. Shape: (J, 2) or (J, 3).
        edges : ArrayLike
            Zero-based joint pairs. Shape: (E, 2).
        pos : tuple[int, int], default=(1, 1)
            One-based ``(row, column)`` grid position.
        space : {"image", "xy", "scene3d"} | None, default=None
            Required coordinate space. ``None`` reuses an existing panel or
            infers Cartesian versus scene coordinates from the point width.
        panel_title : str | None, default=None
            Title used when the panel is first created.
        colspan : int | None, default=None
            Initial panel span or no reuse constraint when ``None``.
        name, color, width, joint_size, opacity
            Joint and edge styling with opacity in ``[0, 1]``.
        """

        panel = self._panel_for_skeleton(points, pos, space, panel_title, colspan)
        panel.add_skeleton(
            points,
            edges,
            name=name,
            color=color,
            width=width,
            joint_size=joint_size,
            opacity=opacity,
        )

    def add_camera_frustum(
        self,
        world_to_camera: ArrayLike,
        intrinsics: ArrayLike,
        image_size: tuple[int, int],
        *,
        pos: PlotPosition = (1, 1),
        panel_title: str | None = None,
        colspan: int | None = None,
        depth: float = 0.1,
        name: str = "",
        color: str = "#a78bfa",
        width: float = 3.0,
        opacity: float = 1.0,
    ) -> None:
        """Add an OpenCV camera frustum to a three-dimensional scene panel.

        Parameters
        ----------
        world_to_camera : ArrayLike
            Homogeneous world-to-camera transform. Shape: (4, 4).
        intrinsics : ArrayLike
            OpenCV pixel intrinsics. Shape: (3, 3).
        image_size : tuple[int, int]
            Image height and width in pixels.
        pos : tuple[int, int], default=(1, 1)
            One-based ``(row, column)`` grid position.
        panel_title : str | None, default=None
            Title used when the panel is first created.
        colspan : int | None, default=None
            Initial panel span or no reuse constraint when ``None``.
        depth, name, color, width, opacity
            Positive image-plane depth and wireframe styling with opacity in
            ``[0, 1]``.
        """

        panel = self._panel_for(pos, "scene3d", panel_title, colspan)
        panel.add_camera_frustum(
            world_to_camera,
            intrinsics,
            image_size,
            depth=depth,
            name=name,
            color=color,
            width=width,
            opacity=opacity,
        )

    def to_figure(self) -> go.Figure:
        """Build a responsive Plotly figure from the collected primitives.

        Collected geometry determines image-axis orientation and equal world-axis
        ranges, while grid positions determine subplot domains.

        Returns
        -------
        plotly.graph_objects.Figure
            New figure containing the current traces and static layout.

        Raises
        ------
        ValueError
            If the plot contains no panels.
        """

        if not self._panels:
            raise ValueError("WebPlot must contain at least one panel")
        specs: list[list[dict[str, object] | None]] = []
        subplot_titles: list[str] = []
        for row in range(1, self.rows + 1):
            spec_row: list[dict[str, object] | None] = []
            for col in range(1, self.cols + 1):
                panel = self._panels.get((row, col))
                if panel is None:
                    spec_row.append(None)
                    subplot_titles.append("")
                    continue
                spec: dict[str, object] = {
                    "type": "scene" if panel.kind == "scene3d" else "xy"
                }
                if panel.colspan > 1:
                    spec["colspan"] = panel.colspan
                spec_row.append(spec)
                subplot_titles.append(panel.title or "")
            specs.append(spec_row)

        figure = make_subplots(
            rows=self.rows,
            cols=self.cols,
            specs=specs,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.025,
            vertical_spacing=min(0.12, 0.18 / self.rows),
        )
        for panel in self._panels.values():
            for entry in panel._traces:
                figure.add_trace(entry.trace, row=panel.row, col=panel.col)
            _style_panel(figure, panel)
        figure.update_layout(
            template=make_midnight_template(),
            title={"text": self.title} if self.title else None,
            autosize=True,
            height=max(480, 430 * self.rows),
            margin={"b": 30, "l": 35, "r": 25, "t": 75},
            hovermode=False,
            showlegend=False,
        )
        return figure

    def write_html(self, path: str | Path) -> Path:
        """Write a static interactive figure using a shared Plotly.js file.

        Parameters
        ----------
        path : str | pathlib.Path
            Destination. A missing suffix is replaced with ``.html``.

        Returns
        -------
        pathlib.Path
            Actual HTML destination.

        Side Effects
        ------------
        Creates the destination directory and may create ``plotly.min.js`` beside
        the HTML document.
        """

        destination = Path(path)
        if not destination.suffix:
            destination = destination.with_suffix(".html")
        elif destination.suffix.lower() != ".html":
            raise ValueError("web-plot output path must use the .html suffix")
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.to_figure().write_html(
            destination,
            full_html=True,
            include_plotlyjs="directory",
            config=PLOTLY_CONFIG,
            auto_play=False,
        )
        return destination

    def show(self) -> None:
        """Open the current plot in the default web browser.

        Plotly owns the temporary browser-renderer lifecycle, so displaying a
        plot does not add a persistent server or package-level resource.

        Side Effects
        ------------
        Opens a browser window or tab through Plotly's browser renderer.
        """

        self.to_figure().show(renderer="browser", config=PLOTLY_CONFIG)

    def _panel_for_2d(
        self,
        pos: PlotPosition,
        space: TwoDSpace | None,
        panel_title: str | None,
        colspan: int | None,
    ) -> _Panel:
        if space is not None and space not in ("image", "xy"):
            raise ValueError("2D space must be 'image', 'xy', or None")
        position = self._validate_position(pos)
        existing = self._panels.get(position)
        if (
            space is None
            and existing is not None
            and existing.kind in ("image", "xy")
        ):
            space = existing.kind
        return self._panel_for(
            position, "xy" if space is None else space, panel_title, colspan
        )

    def _panel_for_skeleton(
        self,
        points: ArrayLike,
        pos: PlotPosition,
        space: _PanelKind | None,
        panel_title: str | None,
        colspan: int | None,
    ) -> _Panel:
        if space is not None and space not in ("image", "xy", "scene3d"):
            raise ValueError(
                "skeleton space must be 'image', 'xy', 'scene3d', or None"
            )
        position = self._validate_position(pos)
        existing = self._panels.get(position)
        if space is None and existing is not None:
            space = cast(_PanelKind, existing.kind)
        if space is None:
            point_array = np.asarray(points)
            space = (
                "scene3d"
                if point_array.ndim == 2 and point_array.shape[-1] == 3
                else "xy"
            )
        return self._panel_for(position, space, panel_title, colspan)

    def _panel_for(
        self,
        pos: PlotPosition,
        kind: _PanelKind,
        panel_title: str | None,
        colspan: int | None,
    ) -> _Panel:
        position = self._validate_position(pos)
        existing = self._panels.get(position)
        if existing is None:
            return self._create_panel(
                position, kind, panel_title, 1 if colspan is None else colspan
            )
        if existing.kind != kind:
            raise TypeError(
                f"Panel at {position} uses {existing.kind!r}, not {kind!r}"
            )
        if panel_title is not None and panel_title != existing.title:
            raise ValueError(
                f"Panel at {position} already has title {existing.title!r}"
            )
        if colspan is not None and colspan != existing.colspan:
            raise ValueError(
                f"Panel at {position} already has colspan {existing.colspan}"
            )
        return existing

    def _create_panel(
        self,
        position: PlotPosition,
        kind: _PanelKind,
        title: str | None,
        colspan: int,
    ) -> _Panel:
        row, col = position
        if (
            not isinstance(colspan, int)
            or isinstance(colspan, bool)
            or colspan <= 0
            or not 1 <= row <= self.rows
            or not 1 <= col <= self.cols
            or col + colspan - 1 > self.cols
        ):
            raise ValueError("panel position and colspan must fit inside the grid")
        occupied = {(row, panel_col) for panel_col in range(col, col + colspan)}
        if occupied.intersection(self._occupied):
            raise ValueError("panel overlaps an occupied grid position")
        panel = _Panel(row, col, kind, title, colspan)
        self._panels[position] = panel
        self._occupied.update(occupied)
        return panel

    @staticmethod
    def _validate_position(pos: PlotPosition) -> PlotPosition:
        if (
            not isinstance(pos, tuple)
            or len(pos) != 2
            or any(
                not isinstance(value, int) or isinstance(value, bool)
                for value in pos
            )
        ):
            raise ValueError("pos must be a one-based (row, column) integer tuple")
        return pos


def _style_panel(figure: go.Figure, panel: _Panel) -> None:
    if panel.kind == "image":
        figure.update_xaxes(
            row=panel.row,
            col=panel.col,
            constrain="domain",
            showgrid=False,
            zeroline=False,
        )
        figure.update_yaxes(
            row=panel.row,
            col=panel.col,
            constrain="domain",
            scaleanchor=_axis_reference(figure, panel, "x"),
            scaleratio=1,
            showgrid=False,
            zeroline=False,
        )
        if panel._image_shape is not None:
            height, width = panel._image_shape
            figure.update_xaxes(
                range=[-0.5, width - 0.5], row=panel.row, col=panel.col
            )
            figure.update_yaxes(
                range=[height - 0.5, -0.5], row=panel.row, col=panel.col
            )
        return
    if panel.kind == "scene3d":
        figure.update_scenes(_scene_layout(panel), row=panel.row, col=panel.col)


def _scene_layout(panel: _Panel) -> dict[str, object]:
    geometries = [
        entry.geometry for entry in panel._traces if entry.geometry is not None
    ]
    layout: dict[str, object] = {
        "aspectmode": "cube",
        "xaxis": {"title": "X"},
        "yaxis": {"title": "Y"},
        "zaxis": {"title": "Z"},
    }
    if not geometries:
        return layout
    points = np.concatenate(geometries, axis=0)
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = (minimum + maximum) * 0.5
    span = max(float(np.max(maximum - minimum)), 1e-6) * 1.05
    half_span = span * 0.5
    for axis_index, axis_name in enumerate(("xaxis", "yaxis", "zaxis")):
        layout[axis_name] = {
            "title": axis_name[0].upper(),
            "range": [
                center[axis_index] - half_span,
                center[axis_index] + half_span,
            ],
        }
    return layout


def _axis_reference(figure: go.Figure, panel: _Panel, axis: str) -> str:
    subplot = figure.get_subplot(panel.row, panel.col)
    plotly_name = getattr(subplot, axis + "axis").plotly_name
    return axis + plotly_name.removeprefix(axis + "axis")


__all__ = ["WebPlot"]
