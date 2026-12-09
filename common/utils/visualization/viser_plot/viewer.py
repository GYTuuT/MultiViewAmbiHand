"""Provide the single public object for interactive stock-viser scenes."""

from __future__ import annotations

import io
import math
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias, cast

import numpy as np
import trimesh
import viser
from numpy.typing import ArrayLike
from trimesh.visual.color import srgb_to_linear
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals
from viser.transforms import SO3

from ...geometry.rotation_conversions import RotationCvt
from ._validation import (
    normalize_scene_name,
    scaled_copy,
    validate_bounds,
    validate_depth,
    validate_edges,
    validate_faces,
    validate_fraction,
    validate_glb_data,
    validate_image,
    validate_image_format,
    validate_intrinsics,
    validate_jpeg_quality,
    validate_line_segments,
    validate_points,
    validate_positive_float,
    validate_positive_int,
    validate_rgb,
    validate_rgba,
    validate_rigid_transform,
    validate_vertices,
)
from .presets import _apply_render_preset
from .types import (
    MeshMaterial,
    MeshSide,
    RenderPresetName,
    RgbInput,
    Scale,
    UpDirection,
    _Pose,
)

_SUPPORTED_VISER_VERSION = "1.1.0"
_UP_DIRECTIONS = {"+x", "+y", "+z", "-x", "-y", "-z"}
_RENDER_PRESETS = {"analysis", "studio", "pbr"}
_MESH_MATERIALS = {"standard", "toon3", "toon5"}
_MESH_SIDES = {"front", "back", "double"}
_POINT_SHAPES = {"square", "diamond", "circle", "rounded", "sparkle"}
_POINT_PRECISIONS = {"float16", "float32"}
_POINT_SHADING = {"flat", "gradient"}

HdriName: TypeAlias = Literal[
    "apartment",
    "city",
    "dawn",
    "forest",
    "lobby",
    "night",
    "park",
    "studio",
    "sunset",
    "warehouse",
]
PbrAsset: TypeAlias = str | Path | bytes | trimesh.Trimesh

_HDRI_NAMES = {
    "apartment",
    "city",
    "dawn",
    "forest",
    "lobby",
    "night",
    "park",
    "studio",
    "sunset",
    "warehouse",
}


@dataclass(slots=True)
class _NodeState:
    """Keep native node state needed by class-owned updates and camera fit."""

    native_handle: Any
    pose: _Pose
    visible: bool
    local_bounds: np.ndarray | None = None
    native_scale_factor: float = 1.0
    supports_scale: bool = True
    vertex_count: int | None = None
    image_shape: tuple[int, ...] | None = None


class ViserPlot:
    """Build, export, and optionally serve an interactive stock-viser scene.

    The plot keeps one native viser scene in memory so scene construction and
    standalone export never require a network listener. Calling
    :meth:`start_server` explicitly replays that state to a live viewer and
    mirrors later updates. This shared message state prevents offline and online
    representations from drifting; rendering stays inside the stock viser API,
    whose private integration points are verified against viser 1.1.0.

    Parameters
    ----------
    host : str, default="127.0.0.1"
        Interface passed to viser. Loopback avoids unintended network exposure.
    port : int, default=8080
        First TCP port viser should try.
    label : str | None, default="Viser 3D Viewer"
        Label shown by the stock client.
    verbose : bool, default=False
        Whether viser prints server startup messages.
    up_direction : {"+x", "+y", "+z", "-x", "-y", "-z"}, default="+z"
        World up direction shared by rendering and camera fitting.
    scale_to_meter : float, default=1.0
        Positive multiplier from caller length units to meters.
    preset : {"analysis", "studio", "pbr"}, default="studio"
        Initial stock-viser lighting and environment arrangement.
    show_grid : bool, default=True
        Whether render presets create their reference or shadow grid.

    Attributes
    ----------
    preset : str
        Currently active render preset.
    scale_to_meter : float
        Caller-unit to meter multiplier applied to all metric inputs.

    Warns
    -----
    UserWarning
        If the installed viser version differs from 1.1.0, the version this
        facade's private message bridge is verified against. Execution
        continues with the installed version.

    Side Effects
    ------------
    Construction allocates only in-memory scene resources. :meth:`start_server`
    opens the configured HTTP/WebSocket listener. Use the object as a context
    manager or call :meth:`close` to release owned resources.

    Examples
    --------
    >>> with ViserPlot(show_grid=False) as plot:
    ...     plot.add_point_cloud("points", np.zeros((1, 3)), (255, 0, 0))
    ...     plot.save_html("outputs/points.html")
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        label: str | None = "Viser 3D Viewer",
        verbose: bool = False,
        up_direction: UpDirection = "+z",
        scale_to_meter: float = 1.0,
        preset: RenderPresetName = "studio",
        show_grid: bool = True,
    ) -> None:
        _warn_unsupported_viser()

        # The message bridge touches viser private APIs; import it after the
        # version advisory so unverified viser versions are flagged first.
        from ._offline import _OfflineSceneServer

        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a non-empty string")
        if isinstance(port, bool) or not isinstance(port, int):
            raise ValueError("port must be an integer in [1, 65535]")
        if not 1 <= port <= 65535:
            raise ValueError("port must be an integer in [1, 65535]")
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError("label must be None or a non-empty string")
        if up_direction not in _UP_DIRECTIONS:
            raise ValueError("up_direction must be one of +x, +y, +z, -x, -y, -z")

        self.host = host.strip()
        self.port = port
        self.label = label
        self.verbose = verbose
        self.up_direction: UpDirection = cast(UpDirection, up_direction)
        self.scale_to_meter = validate_positive_float(
            "scale_to_meter", scale_to_meter
        )
        self.preset = _validate_render_preset(preset)
        self.show_grid = show_grid
        self._nodes: dict[str, _NodeState] = {}
        self._closed_event = threading.Event()
        self._is_closed = False
        self._server: viser.ViserServer | None = None

        self._scene_server = _OfflineSceneServer()
        self._scene = self._scene_server.scene
        try:
            self._scene.set_up_direction(self.up_direction)
            _apply_render_preset(
                self._scene,
                self.preset,
                up_direction=self.up_direction,
                show_grid=self.show_grid,
            )
        except Exception:
            self._scene_server.dispose()
            self._is_closed = True
            self._closed_event.set()
            raise

    def start_server(self) -> str:
        """Start online viewing and attach it to the current scene state.

        The first call opens one viser HTTP/WebSocket listener, replays the
        complete in-memory scene, and mirrors subsequent updates. Later calls
        are idempotent and return the same server's actual URL.

        Returns
        -------
        str
            URL of the running viser server, including its selected port.

        Side Effects
        ------------
        Opens the configured network listener on the first call.
        """
        self._ensure_open()
        if self._server is not None:
            return self.url

        server = viser.ViserServer(
            host=self.host, port=self.port, label=self.label, verbose=self.verbose
        )
        try:
            self._scene_server.attach(server)
        except Exception:
            server.stop()
            raise
        self._server = server
        return self.url

    @property
    def url(self) -> str:
        """Return the active server URL after :meth:`start_server` is called.

        Raises
        ------
        RuntimeError
            If online viewing has not started or the plot has been closed.
        """
        server = self._require_server("url")
        host = server.get_host()
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{server.get_port()}"

    def __enter__(self) -> ViserPlot:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def set_render_preset(self, preset: RenderPresetName) -> None:
        """Replace viewer-owned lights, environment, fog state, and grid.

        Parameters
        ----------
        preset : {"analysis", "studio", "pbr"}
            New stock-viser render arrangement.
        """
        self._ensure_open()
        validated = _validate_render_preset(preset)
        _apply_render_preset(
            self._scene,
            validated,
            up_direction=self.up_direction,
            show_grid=self.show_grid,
        )
        self.preset = validated

    def set_environment(
        self,
        hdri: HdriName | None,
        *,
        background: bool = False,
        background_blurriness: float = 0.0,
        background_intensity: float = 1.0,
        environment_intensity: float = 1.0,
    ) -> None:
        """Configure one of viser's built-in HDR environments.

        Custom HDR files remain outside the stock viser API.

        Parameters
        ----------
        hdri : str | None
            Built-in environment name, or ``None`` to disable it.
        background : bool
            Whether the environment is visible behind the scene.
        background_blurriness : float
            Visible-background blur in [0, 1].
        background_intensity : float
            Non-negative visible-background intensity.
        environment_intensity : float
            Non-negative material-lighting intensity.
        """
        self._ensure_open()
        if hdri is not None and hdri not in _HDRI_NAMES:
            raise ValueError("hdri must be a stock viser environment name or None")
        self._scene.configure_environment_map(
            hdri,
            background=background,
            background_blurriness=validate_fraction(
                "background_blurriness", background_blurriness
            ),
            background_intensity=validate_positive_float(
                "background_intensity", background_intensity, allow_zero=True
            ),
            environment_intensity=validate_positive_float(
                "environment_intensity", environment_intensity, allow_zero=True
            ),
        )

    def set_fog(
        self,
        near: float,
        far: float,
        *,
        color: tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        """Enable linear fog at distances expressed in caller length units.

        Parameters
        ----------
        near, far : float
            Fog start and end distances. ``far`` must exceed ``near``.
        color : tuple[int, int, int]
            Fog RGB color with components in [0, 255].
        """
        self._ensure_open()
        near_value = validate_positive_float("near", near, allow_zero=True)
        far_value = validate_positive_float("far", far)
        if far_value <= near_value:
            raise ValueError("far must be greater than near")
        validated_color = validate_rgb(color)
        fog_color = (
            int(validated_color[0]),
            int(validated_color[1]),
            int(validated_color[2]),
        )
        self._scene.configure_fog(
            near_value * self.scale_to_meter,
            far_value * self.scale_to_meter,
            color=fog_color,
            enabled=True,
        )

    def clear_fog(self) -> None:
        """Disable stock-viser fog without changing scene geometry."""
        self._ensure_open()
        self._scene.configure_fog(near=1.0, far=100.0, enabled=False)

    def add_mesh(
        self,
        name: str,
        vertices: ArrayLike,
        faces: ArrayLike,
        *,
        color: tuple[int, int, int, int] = (90, 200, 255, 255),
        metallic: float = 0.0,
        roughness: float = 0.7,
        double_sided: bool = True,
        cast_shadow: bool = True,
        receive_shadow: bool | float = True,
        transform: ArrayLike | None = None,
        position: tuple[float, float, float] | None = None,
        wxyz: tuple[float, float, float, float] | None = None,
        scale: Scale = 1.0,
        visible: bool = True,
    ) -> None:
        """Add a static metallic-roughness mesh from ordinary arrays.

        Display-space sRGB bytes are converted to the linear base-color factor
        required by glTF. This is the convenient path for ordinary PBR geometry;
        use :meth:`add_pbr_asset` for pre-authored GLB materials or textures.

        Parameters
        ----------
        name : str
            Unique scene-tree name.
        vertices : ArrayLike
            Vertex positions in caller units. Shape: (V, 3).
        faces : ArrayLike
            Integer triangle indices. Shape: (F, 3).
        color : tuple[int, int, int, int]
            Display-space sRGB RGBA bytes.
        metallic, roughness : float
            glTF material factors in [0, 1].
        double_sided : bool
            Whether both triangle sides are rendered.
        cast_shadow, receive_shadow
            Stock-viser shadow controls.
        transform, position, wxyz, scale
            Local-to-parent pose. A transform cannot be combined with position
            or quaternion arguments.
        visible : bool
            Initial shared visibility.
        """
        mesh_vertices = validate_vertices(np.asarray(vertices))
        mesh_faces = validate_faces(
            np.asarray(faces), mesh_vertices.shape[0]
        ).astype(np.int64)
        srgb_rgba = validate_rgba(color)
        linear_base_color = np.concatenate(
            (srgb_to_linear(srgb_rgba[:3]), srgb_rgba[3:].astype(np.float64) / 255.0)
        )
        material = PBRMaterial(
            baseColorFactor=linear_base_color,
            metallicFactor=validate_fraction("metallic", metallic),
            roughnessFactor=validate_fraction("roughness", roughness),
            doubleSided=double_sided,
            alphaMode="OPAQUE",
        )
        mesh = trimesh.Trimesh(
            vertices=mesh_vertices, faces=mesh_faces, process=False
        )
        mesh.visual = TextureVisuals(material=material)
        scene_name = self._prepare_name(name)
        pose = _make_pose(
            transform=transform, position=position, wxyz=wxyz, scale=scale
        )
        _validate_receive_shadow(receive_shadow)
        self._add_pbr_asset(
            scene_name,
            mesh,
            pose=pose,
            cast_shadow=cast_shadow,
            receive_shadow=receive_shadow,
            visible=visible,
        )

    def add_dynamic_mesh(
        self,
        name: str,
        vertices: ArrayLike,
        faces: ArrayLike,
        *,
        color: RgbInput = (90, 200, 255),
        wireframe: bool = False,
        opacity: float | None = None,
        material: MeshMaterial = "standard",
        flat_shading: bool = False,
        side: MeshSide = "front",
        cast_shadow: bool = True,
        receive_shadow: bool | float = True,
        transform: ArrayLike | None = None,
        position: tuple[float, float, float] | None = None,
        wxyz: tuple[float, float, float, float] | None = None,
        scale: Scale = 1.0,
        visible: bool = True,
    ) -> None:
        """Add a fixed-topology simple mesh for direct vertex updates.

        Parameters
        ----------
        name, vertices, faces
            Scene name, caller-unit vertices (V, 3), and integer faces (F, 3).
        color : tuple or np.ndarray
            One RGB value or per-vertex colors with shape (V, 3).
        wireframe, opacity, material, flat_shading, side
            Stock-viser simple-mesh style controls.
        cast_shadow, receive_shadow
            Stock-viser shadow controls.
        transform, position, wxyz, scale
            Local-to-parent pose.
        visible : bool
            Initial shared visibility.
        """
        scene_name = self._prepare_name(name)
        mesh_vertices = validate_vertices(np.asarray(vertices))
        mesh_faces = validate_faces(np.asarray(faces), mesh_vertices.shape[0])
        mesh_color = validate_rgb(color, expected_count=mesh_vertices.shape[0])
        if opacity is not None:
            opacity = validate_fraction("opacity", opacity)
        if material not in _MESH_MATERIALS:
            raise ValueError("material must be standard, toon3, or toon5")
        if side not in _MESH_SIDES:
            raise ValueError("side must be front, back, or double")
        _validate_receive_shadow(receive_shadow)
        pose = _make_pose(
            transform=transform, position=position, wxyz=wxyz, scale=scale
        )
        native = self._scene.add_mesh_simple(
            scene_name,
            scaled_copy(mesh_vertices, self.scale_to_meter),
            mesh_faces,
            color=mesh_color,
            wireframe=wireframe,
            opacity=opacity,
            material=material,
            flat_shading=flat_shading,
            side=side,
            scale=pose.scale,
            cast_shadow=cast_shadow,
            receive_shadow=receive_shadow,
            wxyz=np.asarray(pose.wxyz),
            position=self._position_in_meters(pose),
            visible=visible,
        )
        self._register_node(
            scene_name,
            native,
            pose=pose,
            visible=visible,
            local_bounds=_bounds_from_points(mesh_vertices),
            vertex_count=mesh_vertices.shape[0],
        )

    def add_pbr_asset(
        self,
        name: str,
        asset: PbrAsset,
        *,
        cast_shadow: bool = True,
        receive_shadow: bool | float = True,
        transform: ArrayLike | None = None,
        position: tuple[float, float, float] | None = None,
        wxyz: tuple[float, float, float, float] | None = None,
        scale: Scale = 1.0,
        visible: bool = True,
    ) -> None:
        """Add a self-contained GLB or Trimesh through viser's PBR path.

        Parameters
        ----------
        name : str
            Unique scene-tree name.
        asset : str | pathlib.Path | bytes | trimesh.Trimesh
            Self-contained GLB payload/path or Trimesh. Inputs are not mutated.
        cast_shadow, receive_shadow
            Stock-viser shadow controls.
        transform, position, wxyz, scale
            Local-to-parent pose.
        visible : bool
            Initial shared visibility.
        """
        scene_name = self._prepare_name(name)
        _validate_receive_shadow(receive_shadow)
        pose = _make_pose(
            transform=transform, position=position, wxyz=wxyz, scale=scale
        )
        self._add_pbr_asset(
            scene_name,
            asset,
            pose=pose,
            cast_shadow=cast_shadow,
            receive_shadow=receive_shadow,
            visible=visible,
        )

    def add_point_cloud(
        self,
        name: str,
        points: ArrayLike,
        colors: RgbInput,
        *,
        point_size: float = 0.01,
        point_shape: Literal[
            "square", "diamond", "circle", "rounded", "sparkle"
        ] = "circle",
        precision: Literal["float16", "float32"] = "float16",
        point_shading: Literal["flat", "gradient"] = "gradient",
        transform: ArrayLike | None = None,
        position: tuple[float, float, float] | None = None,
        wxyz: tuple[float, float, float, float] | None = None,
        scale: Scale = 1.0,
        visible: bool = True,
    ) -> None:
        """Add a stock-viser point cloud with caller-unit coordinates.

        Parameters
        ----------
        name : str
            Unique scene-tree name.
        points : ArrayLike
            Point positions. Shape: (N, 3).
        colors : tuple or np.ndarray
            One RGB value or per-point colors with shape (N, 3).
        point_size : float
            Positive point diameter in caller units.
        point_shape, precision, point_shading
            Stock-viser point rendering controls.
        transform, position, wxyz, scale
            Local-to-parent pose.
        visible : bool
            Initial shared visibility.
        """
        scene_name = self._prepare_name(name)
        cloud_points = validate_points(np.asarray(points))
        cloud_colors = validate_rgb(colors, expected_count=cloud_points.shape[0])
        size = validate_positive_float("point_size", point_size)
        if point_shape not in _POINT_SHAPES:
            raise ValueError(f"unsupported point_shape: {point_shape}")
        if precision not in _POINT_PRECISIONS:
            raise ValueError("precision must be float16 or float32")
        if point_shading not in _POINT_SHADING:
            raise ValueError("point_shading must be flat or gradient")
        pose = _make_pose(
            transform=transform, position=position, wxyz=wxyz, scale=scale
        )
        native = self._scene.add_point_cloud(
            scene_name,
            scaled_copy(cloud_points, self.scale_to_meter),
            cloud_colors,
            point_size=size * self.scale_to_meter,
            point_shape=point_shape,
            precision=precision,
            scale=pose.scale,
            point_shading=point_shading,
            wxyz=np.asarray(pose.wxyz),
            position=self._position_in_meters(pose),
            visible=visible,
        )
        self._register_node(
            scene_name,
            native,
            pose=pose,
            visible=visible,
            local_bounds=_bounds_from_points(cloud_points),
        )

    def add_line_segments(
        self,
        name: str,
        points: ArrayLike,
        colors: RgbInput,
        *,
        line_width: float = 1.0,
        transform: ArrayLike | None = None,
        position: tuple[float, float, float] | None = None,
        wxyz: tuple[float, float, float, float] | None = None,
        scale: Scale = 1.0,
        visible: bool = True,
    ) -> None:
        """Add independent 3D line segments.

        Parameters
        ----------
        name : str
            Unique scene-tree name.
        points : ArrayLike
            Segment endpoints. Shape: (N, 2, 3).
        colors : tuple or np.ndarray
            One RGB value or endpoint colors with shape (N, 2, 3).
        line_width : float
            Positive screen-space line width.
        transform, position, wxyz, scale
            Local-to-parent pose.
        visible : bool
            Initial shared visibility.
        """
        scene_name = self._prepare_name(name)
        segments = validate_line_segments(np.asarray(points))
        segment_colors = validate_rgb(
            colors, expected_shape=(segments.shape[0], 2, 3)
        )
        pose = _make_pose(
            transform=transform, position=position, wxyz=wxyz, scale=scale
        )
        native = self._scene.add_line_segments(
            scene_name,
            scaled_copy(segments, self.scale_to_meter),
            segment_colors,
            thickness=validate_positive_float("line_width", line_width),
            thickness_units="screen",
            scale=pose.scale,
            wxyz=np.asarray(pose.wxyz),
            position=self._position_in_meters(pose),
            visible=visible,
        )
        self._register_node(
            scene_name,
            native,
            pose=pose,
            visible=visible,
            local_bounds=_bounds_from_points(segments.reshape(-1, 3)),
        )

    def add_skeleton(
        self,
        name: str,
        joints: ArrayLike,
        edges: ArrayLike,
        *,
        color: tuple[int, int, int] = (251, 191, 36),
        line_width: float = 3.0,
        point_size: float = 0.006,
        point_shape: Literal[
            "square", "diamond", "circle", "rounded", "sparkle"
        ] = "circle",
        transform: ArrayLike | None = None,
        position: tuple[float, float, float] | None = None,
        wxyz: tuple[float, float, float, float] | None = None,
        scale: Scale = 1.0,
        visible: bool = True,
    ) -> None:
        """Add linked joints as one named skeleton subtree.

        The method validates the complete topology before adding ``bones`` and
        ``joints`` child nodes, avoiding repeated caller-side indexing and
        primitive setup.

        Parameters
        ----------
        name : str
            Skeleton subtree root; no renderable node is created at the root.
        joints : ArrayLike
            Joint positions. Shape: (J, 3).
        edges : ArrayLike
            Integer joint pairs. Shape: (E, 2).
        color, line_width, point_size, point_shape
            Shared skeleton rendering controls.
        transform, position, wxyz, scale
            Local-to-parent pose applied to both child nodes.
        visible : bool
            Initial visibility of both children.
        """
        skeleton_points = validate_points(np.asarray(joints))
        skeleton_edges = validate_edges(edges, skeleton_points.shape[0])
        root = normalize_scene_name(name)
        bone_name = f"{root}/bones"
        joint_name = f"{root}/joints"
        self._ensure_names_available((bone_name, joint_name))
        self.add_line_segments(
            bone_name,
            skeleton_points[skeleton_edges],
            color,
            line_width=line_width,
            transform=transform,
            position=position,
            wxyz=wxyz,
            scale=scale,
            visible=visible,
        )
        self.add_point_cloud(
            joint_name,
            skeleton_points,
            color,
            point_size=point_size,
            point_shape=point_shape,
            transform=transform,
            position=position,
            wxyz=wxyz,
            scale=scale,
            visible=visible,
        )

    def add_image_plane(
        self,
        name: str,
        image: np.ndarray,
        *,
        width: float,
        height: float | None = None,
        image_format: Literal["auto", "png", "jpeg"] = "auto",
        jpeg_quality: int | None = None,
        transform: ArrayLike | None = None,
        position: tuple[float, float, float] | None = None,
        wxyz: tuple[float, float, float, float] | None = None,
        scale: Scale = 1.0,
        visible: bool = True,
    ) -> None:
        """Add an unlit RGB or RGBA image plane in world coordinates.

        Parameters
        ----------
        name, image
            Unique scene name and pixels with shape (H, W, 3|4).
        width, height : float
            Plane dimensions in caller units. ``None`` height preserves aspect.
        image_format, jpeg_quality
            Stock-viser image transport controls.
        transform, position, wxyz, scale
            Local-to-parent pose; the image lies in local XY.
        visible : bool
            Initial shared visibility.
        """
        scene_name = self._prepare_name(name)
        pixels = validate_image(image)
        plane_width = validate_positive_float("width", width)
        plane_height = (
            plane_width * pixels.shape[0] / pixels.shape[1]
            if height is None
            else validate_positive_float("height", height)
        )
        pose = _make_pose(
            transform=transform, position=position, wxyz=wxyz, scale=scale
        )
        native = self._scene.add_image(
            scene_name,
            pixels,
            plane_width * self.scale_to_meter,
            plane_height * self.scale_to_meter,
            format=validate_image_format(image_format),
            jpeg_quality=validate_jpeg_quality(jpeg_quality),
            cast_shadow=False,
            receive_shadow=False,
            scale=pose.scale,
            wxyz=np.asarray(pose.wxyz),
            position=self._position_in_meters(pose),
            visible=visible,
        )
        local_bounds = np.asarray(
            [
                [-plane_width / 2.0, -plane_height / 2.0, 0.0],
                [plane_width / 2.0, plane_height / 2.0, 0.0],
            ]
        )
        self._register_node(
            scene_name,
            native,
            pose=pose,
            visible=visible,
            local_bounds=local_bounds,
            image_shape=pixels.shape,
        )

    def set_background_image(
        self,
        image: np.ndarray | None,
        *,
        depth: np.ndarray | None = None,
        image_format: Literal["auto", "png", "jpeg"] = "auto",
        jpeg_quality: int | None = None,
    ) -> None:
        """Set or clear the viewport background and optional metric depth.

        Parameters
        ----------
        image : np.ndarray | None
            RGB image with shape (H, W, 3), or ``None`` to clear.
        depth : np.ndarray | None
            Optional non-negative depth in caller units. Shape: (H, W).
        image_format, jpeg_quality
            Stock-viser image transport controls.
        """
        self._ensure_open()
        if image is None:
            if depth is not None:
                raise ValueError("depth must be None when clearing the background")
            self._scene.set_background_image(None)
            return

        pixels = validate_image(image, allow_alpha=False)
        metric_depth = (
            None
            if depth is None
            else validate_depth(
                depth,
                image_shape=pixels.shape[:2],
                scale_to_meter=self.scale_to_meter,
            )
        )
        self._scene.set_background_image(
            pixels,
            format=validate_image_format(image_format),
            jpeg_quality=validate_jpeg_quality(jpeg_quality),
            depth=metric_depth,
        )

    def add_camera_frustum(
        self,
        name: str,
        intrinsics: ArrayLike,
        *,
        image_size: tuple[int, int] | None = None,
        image: np.ndarray | None = None,
        frustum_scale: float = 0.3,
        color: tuple[int, int, int] = (20, 20, 20),
        line_width: float = 2.0,
        transform: ArrayLike | None = None,
        position: tuple[float, float, float] | None = None,
        wxyz: tuple[float, float, float, float] | None = None,
        scale: Scale = 1.0,
        visible: bool = True,
    ) -> None:
        """Add an image-bearing frustum from OpenCV intrinsics.

        Viser exposes only a symmetric vertical FOV and aspect ratio. The method
        uses ``fy`` and image aspect; ``fx`` and principal-point offsets cannot
        be represented by this stock-viser primitive.

        Parameters
        ----------
        name : str
            Unique scene-tree name.
        intrinsics : ArrayLike
            OpenCV camera matrix. Shape: (3, 3). Units: pixels.
        image_size : tuple[int, int] | None
            Image height and width; inferred from ``image`` when omitted.
        image : np.ndarray | None
            Optional RGB/RGBA image shown on the frustum plane.
        frustum_scale : float
            Frustum size in caller units.
        color, line_width
            Wireframe styling.
        transform, position, wxyz, scale
            Camera local-to-parent pose.
        visible : bool
            Initial shared visibility.
        """
        scene_name = self._prepare_name(name)
        camera_k = validate_intrinsics(intrinsics)
        frustum_image = None if image is None else validate_image(image)
        resolved_size = _resolve_image_size(image_size, frustum_image)
        image_height, image_width = resolved_size
        vertical_fov = 2.0 * math.atan(image_height / (2.0 * float(camera_k[1, 1])))
        aspect = image_width / image_height
        size = validate_positive_float("frustum_scale", frustum_scale)
        pose = _make_pose(
            transform=transform, position=position, wxyz=wxyz, scale=scale
        )
        native = self._scene.add_camera_frustum(
            scene_name,
            vertical_fov,
            aspect,
            scale=_multiply_scale(pose.scale, size * self.scale_to_meter),
            thickness=validate_positive_float("line_width", line_width),
            thickness_units="screen",
            color=validate_rgb(color),
            image=frustum_image,
            wxyz=np.asarray(pose.wxyz),
            position=self._position_in_meters(pose),
            visible=visible,
            cast_shadow=False,
            receive_shadow=False,
        )
        self._register_node(
            scene_name,
            native,
            pose=pose,
            visible=visible,
            native_scale_factor=size * self.scale_to_meter,
        )

    def add_frame(
        self,
        name: str,
        *,
        axes_length: float = 0.1,
        axes_radius: float = 0.005,
        transform: ArrayLike | None = None,
        position: tuple[float, float, float] | None = None,
        wxyz: tuple[float, float, float, float] | None = None,
        scale: Scale = 1.0,
        visible: bool = True,
    ) -> None:
        """Add a stock-viser coordinate frame with caller-unit dimensions.

        Parameters
        ----------
        name : str
            Unique scene-tree name.
        axes_length, axes_radius : float
            Positive axis dimensions in caller units.
        transform, position, wxyz, scale
            Local-to-parent pose.
        visible : bool
            Initial shared visibility.
        """
        scene_name = self._prepare_name(name)
        pose = _make_pose(
            transform=transform, position=position, wxyz=wxyz, scale=scale
        )
        native = self._scene.add_frame(
            scene_name,
            axes_length=validate_positive_float("axes_length", axes_length)
            * self.scale_to_meter,
            axes_radius=validate_positive_float("axes_radius", axes_radius)
            * self.scale_to_meter,
            scale=pose.scale,
            wxyz=np.asarray(pose.wxyz),
            position=self._position_in_meters(pose),
            visible=visible,
        )
        self._register_node(scene_name, native, pose=pose, visible=visible)

    def add_label(
        self,
        name: str,
        text: str,
        *,
        font_size_mode: Literal["screen", "scene"] = "screen",
        font_screen_scale: float = 1.0,
        font_scene_height: float = 0.075,
        transform: ArrayLike | None = None,
        position: tuple[float, float, float] | None = None,
        wxyz: tuple[float, float, float, float] | None = None,
        scale: Scale = 1.0,
        visible: bool = True,
    ) -> None:
        """Add a stock-viser text label at a 3D position.

        Parameters
        ----------
        name, text : str
            Unique scene name and non-empty label content.
        font_size_mode, font_screen_scale, font_scene_height
            Stock-viser label size controls.
        transform, position, wxyz, scale
            Local-to-parent pose. Node scale does not affect label font size.
        visible : bool
            Initial shared visibility.
        """
        scene_name = self._prepare_name(name)
        if not isinstance(text, str) or not text:
            raise ValueError("label text must be a non-empty string")
        if font_size_mode not in {"screen", "scene"}:
            raise ValueError("font_size_mode must be screen or scene")
        pose = _make_pose(
            transform=transform, position=position, wxyz=wxyz, scale=scale
        )
        native = self._scene.add_label(
            scene_name,
            text,
            wxyz=np.asarray(pose.wxyz),
            position=self._position_in_meters(pose),
            visible=visible,
            font_size_mode=font_size_mode,
            font_screen_scale=validate_positive_float(
                "font_screen_scale", font_screen_scale
            ),
            font_scene_height=validate_positive_float(
                "font_scene_height", font_scene_height
            )
            * self.scale_to_meter,
        )
        self._register_node(
            scene_name, native, pose=pose, visible=visible, supports_scale=False
        )

    def set_node_pose(
        self,
        name: str,
        *,
        transform: ArrayLike | None = None,
        position: tuple[float, float, float] | None = None,
        wxyz: tuple[float, float, float, float] | None = None,
        scale: Scale = 1.0,
    ) -> None:
        """Replace one node's complete local-to-parent pose.

        Parameters
        ----------
        name : str
            Existing node name.
        transform, position, wxyz, scale
            New complete pose. Unspecified position and quaternion use identity.
        """
        state = self._node(name)
        pose = _make_pose(
            transform=transform, position=position, wxyz=wxyz, scale=scale
        )
        state.native_handle.position = self._position_in_meters(pose)
        state.native_handle.wxyz = np.asarray(pose.wxyz, dtype=np.float64)
        if state.supports_scale:
            state.native_handle.scale = _multiply_scale(
                pose.scale, state.native_scale_factor
            )
        state.pose = pose

    def set_node_visible(self, name: str, visible: bool) -> None:
        """Set shared visibility for one existing scene node."""
        if not isinstance(visible, bool):
            raise TypeError("visible must be bool")
        state = self._node(name)
        state.native_handle.visible = visible
        state.visible = visible

    def on_node_click(
        self, name: str, callback: Callable[[Any], Any]
    ) -> Callable[[Any], Any]:
        """Register a native stock-viser click callback on one node.

        Registration is valid while offline so callers can finish scene setup
        before :meth:`start_server`. The callback runs only for a connected
        browser client and is not retained by standalone exports.

        Parameters
        ----------
        name : str
            Existing node name.
        callback : Callable[[Any], Any]
            Callable receiving viser's native pointer event.

        Returns
        -------
        Callable[[Any], Any]
            Callback returned by viser's registration method.
        """
        return self._node(name).native_handle.on_click(callback)

    def update_mesh_vertices(self, name: str, vertices: ArrayLike) -> None:
        """Update vertices for an existing fixed-topology dynamic mesh.

        Parameters
        ----------
        name : str
            Existing dynamic mesh node.
        vertices : ArrayLike
            Replacement caller-unit positions. Shape: (V, 3); vertex count must
            match creation.
        """
        state = self._node(name)
        if state.vertex_count is None:
            raise TypeError(
                f"scene node {normalize_scene_name(name)!r} is not dynamic"
            )
        validated = validate_vertices(np.asarray(vertices))
        if validated.shape[0] != state.vertex_count:
            raise ValueError(
                "dynamic mesh updates must preserve the original vertex count"
            )
        state.native_handle.vertices = scaled_copy(validated, self.scale_to_meter)
        state.local_bounds = _bounds_from_points(validated)

    def update_image(self, name: str, image: np.ndarray) -> None:
        """Replace pixels for an existing same-shape image plane.

        Parameters
        ----------
        name : str
            Existing image-plane node.
        image : np.ndarray
            RGB/RGBA pixels with the creation-time shape.
        """
        state = self._node(name)
        if state.image_shape is None:
            scene_name = normalize_scene_name(name)
            raise TypeError(f"scene node {scene_name!r} is not an image")
        validated = validate_image(image)
        if validated.shape != state.image_shape:
            raise ValueError(
                f"updated image must preserve shape {state.image_shape}"
            )
        state.native_handle.image = validated

    def remove_node(self, name: str) -> None:
        """Remove one scene node and its class-owned camera-fit state."""
        scene_name = normalize_scene_name(name)
        state = self._node(scene_name)
        state.native_handle.remove()
        del self._nodes[scene_name]

    def fit_camera(
        self,
        bounds: ArrayLike | None = None,
        *,
        view_direction: tuple[float, float, float] = (1.0, -1.0, 0.75),
        margin: float = 1.25,
        fov: float = math.radians(50.0),
    ) -> None:
        """Fit initial and connected-client cameras around visible geometry.

        Parameters
        ----------
        bounds : ArrayLike | None
            Explicit caller-unit world bounds with shape (2, 3). ``None`` uses
            visible bounded nodes owned by this plot. Automatic bounds do not
            resolve transformed ancestors; use explicit bounds for nested
            kinematic trees.
        view_direction : tuple[float, float, float]
            Direction from target center toward the camera.
        margin : float
            Positive multiplicative clearance around the bounding sphere.
        fov : float
            Vertical field of view in radians, between zero and pi.

        Side Effects
        ------------
        Updates the initial camera and all currently connected clients.
        """
        self._ensure_open()
        world_bounds = (
            self._automatic_bounds()
            if bounds is None
            else validate_bounds(np.asarray(bounds)).astype(np.float64)
            * self.scale_to_meter
        )
        direction = np.asarray(view_direction, dtype=np.float64)
        if direction.shape != (3,) or not np.all(np.isfinite(direction)):
            raise ValueError("view_direction must contain three finite values")
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm <= 0.0:
            raise ValueError("view_direction must have non-zero norm")
        camera_margin = validate_positive_float("margin", margin)
        field_of_view = validate_positive_float("fov", fov)
        if field_of_view >= math.pi:
            raise ValueError("fov must be less than pi radians")

        center = (world_bounds[0] + world_bounds[1]) / 2.0
        radius = max(float(np.linalg.norm(world_bounds[1] - center)), 0.05)
        distance = camera_margin * radius / math.sin(field_of_view / 2.0)
        camera_position = center + direction / direction_norm * distance
        up = _up_vector(self.up_direction)

        self._scene_server.initial_camera.position = tuple(camera_position)
        self._scene_server.initial_camera.look_at = tuple(center)
        self._scene_server.initial_camera.up = tuple(up)
        self._scene_server.initial_camera.fov = field_of_view

        if self._server is not None:
            with self._server.atomic():
                clients = self._server.get_clients().values()
                for client in clients:
                    client.camera.position = camera_position
                    client.camera.look_at = center
                    client.camera.up_direction = up
                    client.camera.fov = field_of_view

    def capture_render(
        self,
        *,
        width: int = 1280,
        height: int = 720,
        client_id: int | None = None,
        transport_format: Literal["png", "jpeg"] = "png",
    ) -> np.ndarray:
        """Request a render from one connected browser client.

        The stock viser client performs the render. When several clients are
        connected, callers must choose one because cameras are client-local.

        Parameters
        ----------
        width, height : int
            Positive output dimensions in pixels.
        client_id : int | None
            Explicit client identifier; optional only with exactly one client.
        transport_format : {"png", "jpeg"}
            Browser-to-server image transport format.

        Returns
        -------
        np.ndarray
            Copy of the RGB/RGBA image returned by viser.

        Raises
        ------
        RuntimeError
            If online viewing has not started or no browser is connected.
        KeyError
            If an explicit ``client_id`` does not identify a connected client.
        """
        self._ensure_open()
        render_width = validate_positive_int("width", width)
        render_height = validate_positive_int("height", height)
        if transport_format not in {"png", "jpeg"}:
            raise ValueError("transport_format must be png or jpeg")
        server = self._require_server("capture_render")
        clients = server.get_clients()
        if client_id is None:
            if not clients:
                raise RuntimeError("capture_render requires a connected browser")
            if len(clients) != 1:
                raise RuntimeError(
                    "client_id is required when multiple browsers are connected"
                )
            client = next(iter(clients.values()))
        else:
            try:
                client = clients[client_id]
            except KeyError as exc:
                raise KeyError(f"unknown viser client_id: {client_id}") from exc
        return np.array(
            client.get_render(
                render_height, render_width, transport_format=transport_format
            ),
            copy=True,
        )

    def save_html(self, path: str | Path, *, dark_mode: bool = True) -> Path:
        """Write the current serializable scene as interactive HTML.

        Serialization reads only the in-memory scene state and never starts a
        server. The exported stock client retains camera interaction, but it
        cannot execute Python callbacks or receive future process updates.

        Parameters
        ----------
        path : str | pathlib.Path
            Destination with optional ``.html`` suffix.
        dark_mode : bool
            Whether the embedded stock client uses its dark scheme.

        Returns
        -------
        pathlib.Path
            Final output path.

        Side Effects
        ------------
        Creates parent directories and writes the HTML file.
        """
        self._ensure_open()
        destination = _output_path(path, ".html")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            self._scene_server.get_scene_serializer().as_html(dark_mode=dark_mode),
            encoding="utf-8",
        )
        return destination

    def save_viser(self, path: str | Path) -> Path:
        """Write the current scene in viser's native recording format.

        Serialization reads only the in-memory scene state and never starts a
        server.

        Parameters
        ----------
        path : str | pathlib.Path
            Destination with optional ``.viser`` suffix.

        Returns
        -------
        pathlib.Path
            Final output path.

        Side Effects
        ------------
        Creates parent directories and writes the binary recording.
        """
        self._ensure_open()
        destination = _output_path(path, ".viser")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(
            self._scene_server.get_scene_serializer().serialize()
        )
        return destination

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for an online plot to close or an optional timeout to expire.

        Parameters
        ----------
        timeout : float | None
            Non-negative seconds, or ``None`` to wait indefinitely.

        Returns
        -------
        bool
            ``True`` when closed and ``False`` when a timeout elapsed.

        Raises
        ------
        RuntimeError
            If :meth:`start_server` has not been called.
        """
        self._require_server("wait")
        if timeout is not None:
            timeout = validate_positive_float("timeout", timeout, allow_zero=True)
        try:
            return self._closed_event.wait(timeout)
        except KeyboardInterrupt:
            self.close()
            return True

    def close(self) -> None:
        """Release the recorder and stop an active server exactly once.

        Side Effects
        ------------
        Stops the HTTP/WebSocket listener when online viewing was started and
        releases all in-memory scene resources.
        """
        if self._is_closed:
            return
        try:
            if self._server is not None:
                self._server.stop()
        finally:
            try:
                self._scene_server.dispose()
            finally:
                self._is_closed = True
                self._closed_event.set()

    def _add_pbr_asset(
        self,
        scene_name: str,
        asset: PbrAsset,
        *,
        pose: _Pose,
        cast_shadow: bool,
        receive_shadow: bool | float,
        visible: bool,
    ) -> None:
        native_scale = _multiply_scale(pose.scale, self.scale_to_meter)
        if isinstance(asset, trimesh.Trimesh):
            mesh_copy = asset.copy(include_visual=True)
            local_bounds = _bounds_from_points(
                validate_vertices(np.asarray(mesh_copy.vertices))
            )
            native = self._scene.add_mesh_trimesh(
                scene_name,
                mesh_copy,
                scale=native_scale,
                wxyz=np.asarray(pose.wxyz),
                position=self._position_in_meters(pose),
                visible=visible,
                cast_shadow=cast_shadow,
                receive_shadow=receive_shadow,
            )
        else:
            glb_data = _read_glb_data(asset)
            local_bounds = _bounds_from_glb(glb_data)
            native = self._scene.add_glb(
                scene_name,
                glb_data,
                scale=native_scale,
                wxyz=np.asarray(pose.wxyz),
                position=self._position_in_meters(pose),
                visible=visible,
                cast_shadow=cast_shadow,
                receive_shadow=receive_shadow,
            )
        self._register_node(
            scene_name,
            native,
            pose=pose,
            visible=visible,
            local_bounds=local_bounds,
            native_scale_factor=self.scale_to_meter,
        )

    def _prepare_name(self, name: str) -> str:
        self._ensure_open()
        scene_name = normalize_scene_name(name)
        if scene_name in self._nodes:
            raise ValueError(f"scene node already exists: {scene_name}")
        return scene_name

    def _ensure_names_available(self, names: tuple[str, ...]) -> None:
        self._ensure_open()
        duplicate = next((name for name in names if name in self._nodes), None)
        if duplicate is not None:
            raise ValueError(f"scene node already exists: {duplicate}")

    def _register_node(
        self,
        name: str,
        native_handle: Any,
        *,
        pose: _Pose,
        visible: bool,
        local_bounds: np.ndarray | None = None,
        native_scale_factor: float = 1.0,
        supports_scale: bool = True,
        vertex_count: int | None = None,
        image_shape: tuple[int, ...] | None = None,
    ) -> None:
        self._nodes[name] = _NodeState(
            native_handle=native_handle,
            pose=pose,
            visible=visible,
            local_bounds=(
                None if local_bounds is None else validate_bounds(local_bounds)
            ),
            native_scale_factor=native_scale_factor,
            supports_scale=supports_scale,
            vertex_count=vertex_count,
            image_shape=image_shape,
        )

    def _node(self, name: str) -> _NodeState:
        self._ensure_open()
        scene_name = normalize_scene_name(name)
        try:
            return self._nodes[scene_name]
        except KeyError as exc:
            raise KeyError(f"unknown scene node: {scene_name}") from exc

    def _automatic_bounds(self) -> np.ndarray:
        node_bounds = [
            _node_world_bounds(state, self.scale_to_meter)
            for state in self._nodes.values()
            if state.visible and state.local_bounds is not None
        ]
        if not node_bounds:
            raise RuntimeError(
                "fit_camera requires at least one visible bounded node"
            )
        return np.stack(
            (
                np.min([bounds[0] for bounds in node_bounds], axis=0),
                np.max([bounds[1] for bounds in node_bounds], axis=0),
            )
        )

    def _position_in_meters(self, pose: _Pose) -> np.ndarray:
        return np.asarray(pose.position) * self.scale_to_meter

    def _ensure_open(self) -> None:
        if self._is_closed:
            raise RuntimeError("viewer has been closed")

    def _require_server(self, operation: str) -> viser.ViserServer:
        self._ensure_open()
        if self._server is None:
            raise RuntimeError(
                f"{operation} requires an online viewer; call start_server() first"
            )
        return self._server


def _make_pose(
    *,
    transform: ArrayLike | None,
    position: tuple[float, float, float] | None,
    wxyz: tuple[float, float, float, float] | None,
    scale: Scale,
) -> _Pose:
    if transform is not None:
        if position is not None or wxyz is not None:
            raise ValueError("transform cannot be combined with position or wxyz")
        matrix = validate_rigid_transform(transform)
        quaternion = np.asarray(
            RotationCvt.rmt_2_quat(matrix[:3, :3]), dtype=np.float64
        )
        return _Pose(
            position=(float(matrix[0, 3]), float(matrix[1, 3]), float(matrix[2, 3])),
            wxyz=(
                float(quaternion[0]),
                float(quaternion[1]),
                float(quaternion[2]),
                float(quaternion[3]),
            ),
            scale=scale,
        )
    return _Pose(
        position=(0.0, 0.0, 0.0) if position is None else position,
        wxyz=(1.0, 0.0, 0.0, 0.0) if wxyz is None else wxyz,
        scale=scale,
    )


def _validate_render_preset(preset: str) -> RenderPresetName:
    if preset not in _RENDER_PRESETS:
        raise ValueError("preset must be analysis, studio, or pbr")
    return cast(RenderPresetName, preset)


def _resolve_image_size(
    image_size: tuple[int, int] | None, image: np.ndarray | None
) -> tuple[int, int]:
    if image_size is None:
        if image is None:
            raise ValueError("image_size is required when image is None")
        return (image.shape[0], image.shape[1])
    if (
        len(image_size) != 2
        or any(isinstance(value, bool) for value in image_size)
        or any(not isinstance(value, int) or value <= 0 for value in image_size)
    ):
        raise ValueError("image_size must contain positive integer height and width")
    resolved = (image_size[0], image_size[1])
    if image is not None and image.shape[:2] != resolved:
        raise ValueError("image_size must match the supplied image shape")
    return resolved


def _warn_unsupported_viser() -> None:
    installed_version = getattr(viser, "__version__", None)
    if installed_version != _SUPPORTED_VISER_VERSION:
        warnings.warn(
            "viser_plot's private message bridge is verified against viser=="
            f"{_SUPPORTED_VISER_VERSION}; found {installed_version!r}. "
            "Continuing with the installed version.",
            stacklevel=2,
        )


def _node_world_bounds(state: _NodeState, scale_to_meter: float) -> np.ndarray:
    if state.local_bounds is None:  # pragma: no cover - caller filters this.
        raise RuntimeError("node has no bounds")
    lower, upper = state.local_bounds
    corners = np.asarray(
        [
            (x, y, z)
            for x in (lower[0], upper[0])
            for y in (lower[1], upper[1])
            for z in (lower[2], upper[2])
        ],
        dtype=np.float64,
    )
    scaled = corners * _scale_vector(state.pose.scale)
    rotated = SO3(np.asarray(state.pose.wxyz)).apply(scaled)
    translated = rotated + np.asarray(state.pose.position)
    meter_points = translated * scale_to_meter
    return np.stack((meter_points.min(axis=0), meter_points.max(axis=0)))


def _bounds_from_points(points: np.ndarray) -> np.ndarray:
    flat_points = np.asarray(points).reshape(-1, 3)
    return np.stack((flat_points.min(axis=0), flat_points.max(axis=0)))


def _bounds_from_glb(data: bytes) -> np.ndarray:
    try:
        scene = trimesh.load_scene(
            io.BytesIO(data), file_type="glb", allow_remote=False, process=False
        )
    except Exception as exc:
        raise ValueError("GLB data could not be parsed by trimesh") from exc
    if scene.is_empty:
        raise ValueError("GLB asset must contain geometry")
    return validate_bounds(np.asarray(scene.bounds))


def _read_glb_data(asset: str | Path | bytes) -> bytes:
    if isinstance(asset, bytes):
        return validate_glb_data(asset)
    path = Path(asset)
    if path.suffix.lower() != ".glb":
        raise ValueError("PBR asset paths must use the .glb suffix")
    if not path.is_file():
        raise FileNotFoundError(f"GLB asset does not exist: {path}")
    return validate_glb_data(path.read_bytes())


def _scale_vector(scale: Scale) -> np.ndarray:
    if isinstance(scale, tuple):
        return np.asarray(scale, dtype=np.float64)
    return np.full(3, scale, dtype=np.float64)


def _multiply_scale(scale: Scale, multiplier: float) -> Scale:
    if isinstance(scale, tuple):
        return (scale[0] * multiplier, scale[1] * multiplier, scale[2] * multiplier)
    return scale * multiplier


def _up_vector(up_direction: str) -> np.ndarray:
    sign = 1.0 if up_direction[0] == "+" else -1.0
    vector = np.zeros(3, dtype=np.float64)
    vector[{"x": 0, "y": 1, "z": 2}[up_direction[1]]] = sign
    return vector


def _validate_receive_shadow(receive_shadow: bool | float) -> None:
    if isinstance(receive_shadow, bool):
        return
    validate_fraction("receive_shadow", receive_shadow)


def _output_path(path: str | Path, required_suffix: str) -> Path:
    destination = Path(path)
    if not destination.name:
        raise ValueError("output path must include a file name")
    if destination.suffix == "":
        return destination.with_suffix(required_suffix)
    if destination.suffix.lower() != required_suffix:
        raise ValueError(f"output path must use the {required_suffix} suffix")
    return destination
