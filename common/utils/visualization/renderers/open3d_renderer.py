"""Render independent mesh objects through one headless Open3D scene.

``Open3DMeshInput`` keeps caller-owned array geometry separate, while
``Open3DRenderer`` converts every object into one shared depth-aware scene. The
Open3D dependency is imported only when a renderer is constructed so ordinary
visualization imports do not initialize or constrain the EGL runtime.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

type _RenderType = Literal["rgb", "normal", "depth", "mask"]
type _MaterialPreset = Literal["rough", "smooth"]
type _Rendering = NDArray[np.float32] | NDArray[np.bool_]
type _PreparedMesh = tuple[
    NDArray[np.float64], NDArray[np.int32], NDArray[np.float64], _MaterialPreset
]

_VALID_RENDER_TYPES: frozenset[_RenderType] = frozenset(
    {"rgb", "normal", "depth", "mask"}
)
_VALID_MATERIAL_PRESETS = frozenset({"rough", "smooth"})
_IDENTITY_EXTRINSIC = np.eye(4, dtype=np.float64)
_ENHANCED_IBL_NAME = "hall"
_ENHANCED_IBL_INTENSITY = 30_000.0
_ENHANCED_MSAA_SAMPLE_COUNT = 4


@dataclass(frozen=True, eq=False)
class Open3DMeshInput:
    """Describe one independently indexed mesh in a rendered scene.

    Keeping topology and color together prevents object-level mismatches while
    letting the renderer add each mesh directly to Open3D. Faces therefore stay
    relative to their own vertices and never need caller-side index offsets.

    Parameters
    ----------
    vertices : numpy.ndarray
        Finite OpenCV camera-space coordinates. Shape: (V, 3). Distances may use
        any consistent unit; depth output uses the same unit.
    faces : numpy.ndarray
        Integer triangle indices relative to ``vertices``. Shape: (F, 3).
    vertex_colors : numpy.ndarray or tuple, optional
        RGB values in ``[0, 1]``. A tuple or array with shape (3,) assigns one
        color to the whole object; shape (V, 3) supplies per-vertex colors.
        ``None`` uses white.
    material_preset : {"rough", "smooth"}, default="rough"
        Object-level PBR surface used when the renderer has enhanced rendering
        enabled. ``rough`` favors diffuse appearance with weak broad highlights;
        ``smooth`` favors stronger, concentrated specular reflections. Diagnostic
        rendering ignores this field while still validating its value.
    """

    vertices: NDArray[np.float32]
    faces: NDArray[np.integer]
    vertex_colors: NDArray[np.float32] | tuple[float, float, float] | None = None
    material_preset: _MaterialPreset = "rough"


class Open3DRenderer:
    """Render one camera scene containing multiple independent meshes.

    One persistent Open3D/Filament engine owns the framebuffer and scene. Each
    render replaces the scene geometry but keeps the engine alive, avoiding the
    dominant initialization cost while preserving a shared depth buffer across
    all objects. Perspective and scaled-orthographic cameras share the same
    OpenCV camera-space geometry and output contracts.

    Parameters
    ----------
    render_size : tuple[int, int], default=(256, 256)
        Output ``(height, width)`` in pixels. Both dimensions must be positive.
    smooth_shading : bool, default=True
        Use shared vertex normals when true. When false, triangle corners are
        expanded so adjacent faces retain independent normals.
    enhanced_rendering : bool, default=False
        Enable the fixed hall IBL, per-mesh rough or smooth PBR materials, PCF
        shadows, and 4x MSAA. The setting is fixed for the renderer lifetime.

    Attributes
    ----------
    render_size : tuple[int, int]
        Output ``(height, width)`` in pixels.
    smooth_shading : bool
        Whether indexed vertices share interpolated normals.
    enhanced_rendering : bool
        Whether the fixed enhanced RGB configuration is active.

    Raises
    ------
    ValueError
        If either render dimension is non-positive.
    ImportError
        If Open3D is not installed.
    RuntimeError
        If Open3D was imported before the Linux headless EGL platform could be
        configured, or if the bundled hall IBL cannot be loaded in enhanced mode.

    Side Effects
    ------------
    On Linux, construction sets ``EGL_PLATFORM=surfaceless`` when the variable is
    absent, then initializes an Open3D offscreen rendering engine.

    Notes
    -----
    Keep one live instance per process and reuse it for sequential scenes in one
    thread. The API is intentionally unbatched and does not provide autograd or
    concurrent rendering semantics.
    """

    def __init__(
        self,
        render_size: tuple[int, int] = (256, 256),
        *,
        smooth_shading: bool = True,
        enhanced_rendering: bool = False,
    ) -> None:
        height, width = (int(dimension) for dimension in render_size)
        if height <= 0 or width <= 0:
            raise ValueError("render_size dimensions must be positive")

        self.render_size = (height, width)
        self.smooth_shading = bool(smooth_shading)
        self.enhanced_rendering = bool(enhanced_rendering)
        self._open3d = _load_open3d()
        self._renderer = self._open3d.visualization.rendering.OffscreenRenderer(
            width, height
        )
        self._scene = self._renderer.scene
        self._rgb_materials: dict[_MaterialPreset, Any]
        if self.enhanced_rendering:
            self._rgb_materials = {
                "rough": self._create_material("defaultLit", "rough"),
                "smooth": self._create_material("defaultLit", "smooth"),
            }
        else:
            rgb_material = self._create_material("defaultLit")
            self._rgb_materials = {"rough": rgb_material, "smooth": rgb_material}
        self._normal_material = self._create_material("normals")
        self._configure_scene()

    def render_perspective_view(
        self,
        render_types: Sequence[_RenderType],
        meshes: Sequence[Open3DMeshInput],
        intrinsics: NDArray[np.float32],
        background: NDArray[np.float32] | None = None,
    ) -> dict[str, _Rendering]:
        """Rasterize independent meshes through one OpenCV pinhole camera.

        Every mesh is added as a separate Open3D geometry before rendering. This
        keeps object topology independent while making all objects participate in
        the same depth test.

        Parameters
        ----------
        render_types : sequence of str
            Requested outputs chosen from ``rgb``, ``normal``, ``depth``, and
            ``mask``. At least one output must be requested.
        meshes : sequence of Open3DMeshInput
            Non-empty scene geometry. All vertices must already use the same
            OpenCV camera coordinate frame and distance unit.
        intrinsics : numpy.ndarray
            Finite pinhole camera matrix with positive focal lengths.
            Shape: (3, 3).
        background : numpy.ndarray, optional
            Float RGB image in ``[0, 1]`` composited behind RGB and normal maps.
            Shape: (H, W, 3). ``None`` uses black.

        Returns
        -------
        dict[str, numpy.ndarray]
            Only requested keys are returned. ``rgb`` and ``normal`` are float32
            arrays in ``[0, 1]`` with shape (H, W, 3). ``depth`` is float32 camera
            Z with shape (H, W, 1) and ``-1`` at background pixels. ``mask`` is a
            boolean array with shape (H, W).

        Raises
        ------
        TypeError
            If a scene item is not ``Open3DMeshInput`` or faces do not use an
            integer dtype.
        ValueError
            If render types, geometry arrays, colors, material presets,
            intrinsics, or background violate their documented contracts.

        Notes
        -----
        RGB and normal images pass through Open3D's 8-bit render target before
        conversion to float32. Shading is not pixel-identical to PyTorch3D.
        """

        requested_types = _validate_render_types(render_types)
        prepared_meshes, background_rgb = self._prepare_scene_inputs(
            meshes, background
        )
        camera_k = _validate_intrinsics(intrinsics)
        self._replace_scene_geometry(prepared_meshes)
        height, width = self.render_size
        self._renderer.setup_camera(camera_k, _IDENTITY_EXTRINSIC, width, height)
        return self._render_scene(requested_types, background_rgb)

    def render_orthographic_view(
        self,
        render_types: Sequence[_RenderType],
        meshes: Sequence[Open3DMeshInput],
        scale: float,
        translation: NDArray[np.float32] | tuple[float, float],
        background: NDArray[np.float32] | None = None,
    ) -> dict[str, _Rendering]:
        """Rasterize independent meshes through a scaled-orthographic camera.

        The camera maps OpenCV camera-space vertices to pixels as
        ``u = scale * x + translation[0]`` and
        ``v = scale * y + translation[1]``. Depth remains the original positive
        camera-space Z coordinate, so geometry at different depths keeps the same
        image scale while still participating in shared occlusion.

        Parameters
        ----------
        render_types : sequence of str
            Requested outputs chosen from ``rgb``, ``normal``, ``depth``, and
            ``mask``. At least one output must be requested.
        meshes : sequence of Open3DMeshInput
            Non-empty scene geometry. All vertices must use the same OpenCV camera
            coordinate frame and distance unit.
        scale : float
            Positive finite isotropic image scale in pixels per geometry unit.
        translation : numpy.ndarray or tuple
            Finite ``(x, y)`` pixel location assigned to camera-space ``(0, 0)``.
            Shape: (2,).
        background : numpy.ndarray, optional
            Float RGB image in ``[0, 1]`` composited behind RGB and normal maps.
            Shape: (H, W, 3). ``None`` uses black.

        Returns
        -------
        dict[str, numpy.ndarray]
            Only requested keys are returned. ``rgb`` and ``normal`` are float32
            arrays in ``[0, 1]`` with shape (H, W, 3). ``depth`` is float32
            camera-space Z with shape (H, W, 1) and -1.0 at background pixels.
            ``mask`` is a boolean array with shape (H, W).

        Raises
        ------
        TypeError
            If a scene item is not ``Open3DMeshInput``, faces do not use an
            integer dtype, or camera parameters do not use numeric values.
        ValueError
            If render types, geometry arrays, colors, material presets, camera
            parameters, or background violate their documented contracts.

        Notes
        -----
        ``scale`` and ``translation`` use direct image-pixel semantics. Upstream
        crop-relative weak-camera parameters must be converted before use.
        """
        requested_types = _validate_render_types(render_types)
        prepared_meshes, background_rgb = self._prepare_scene_inputs(
            meshes, background
        )
        image_scale, translation_px = _validate_orthographic_camera(
            scale, translation
        )
        self._replace_scene_geometry(prepared_meshes)

        # Let the existing camera setup derive a clipping range from current
        # geometry before replacing only its projection with an orthographic one.
        height, width = self.render_size
        camera_k = np.asarray(
            [
                [image_scale, 0.0, translation_px[0]],
                [0.0, image_scale, translation_px[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._renderer.setup_camera(camera_k, _IDENTITY_EXTRINSIC, width, height)
        camera = self._scene.camera
        near_clip = float(camera.get_near())
        far_clip = float(camera.get_far())
        camera.set_projection(
            camera.Projection.Ortho,
            -float(translation_px[0]) / image_scale,
            (width - float(translation_px[0])) / image_scale,
            (float(translation_px[1]) - height) / image_scale,
            float(translation_px[1]) / image_scale,
            near_clip,
            far_clip,
        )
        return self._render_scene(
            requested_types,
            background_rgb,
            orthographic_depth_range=(near_clip, far_clip),
        )

    def _prepare_scene_inputs(
        self,
        meshes: Sequence[Open3DMeshInput],
        background: NDArray[np.float32] | None,
    ) -> tuple[tuple[_PreparedMesh, ...], NDArray[np.float32] | None]:
        """Validate and prepare geometry plus an optional image background."""
        mesh_items = tuple(meshes)
        if not mesh_items:
            raise ValueError("meshes must contain at least one mesh")
        prepared_meshes = tuple(
            _prepare_mesh_input(mesh, index, self.smooth_shading)
            for index, mesh in enumerate(mesh_items)
        )
        return prepared_meshes, _validate_background(background, self.render_size)

    def _replace_scene_geometry(
        self, prepared_meshes: tuple[_PreparedMesh, ...]
    ) -> None:
        """Replace scene meshes while preserving the persistent renderer engine."""
        self._scene.clear_geometry()
        for mesh_index, prepared_mesh in enumerate(prepared_meshes):
            geometry = self._create_geometry(prepared_mesh)
            rgb_material = self._rgb_materials[prepared_mesh[3]]
            self._scene.add_geometry(f"mesh_{mesh_index}", geometry, rgb_material)

    def _render_scene(
        self,
        requested_types: set[_RenderType],
        background_rgb: NDArray[np.float32] | None,
        *,
        orthographic_depth_range: tuple[float, float] | None = None,
    ) -> dict[str, _Rendering]:
        """Render requested outputs from the configured Open3D camera.

        Open3D exposes perspective depth directly in view-space units. Its
        orthographic target instead remains normalized across the clip interval,
        so the matching near/far pair restores positive OpenCV camera-space Z.
        """
        rgb: NDArray[np.float32] | None = None
        normal: NDArray[np.float32] | None = None
        if "rgb" in requested_types:
            rgb = self._render_color_image()
        if "normal" in requested_types:
            self._scene.update_material(self._normal_material)
            normal = self._render_color_image()

        needs_depth = bool(
            {"depth", "mask"} & requested_types or background_rgb is not None
        )
        depth: NDArray[np.float32] | None = None
        mask: NDArray[np.bool_] | None = None
        if needs_depth:
            if orthographic_depth_range is None:
                raw_depth = np.asarray(
                    self._renderer.render_to_depth_image(z_in_view_space=True),
                    dtype=np.float32,
                )
                mask = np.isfinite(raw_depth)
                camera_depth = raw_depth
            else:
                raw_depth = np.asarray(
                    self._renderer.render_to_depth_image(z_in_view_space=False),
                    dtype=np.float32,
                )
                mask = raw_depth < 1.0
                near_clip, far_clip = orthographic_depth_range
                camera_depth = near_clip + raw_depth * (far_clip - near_clip)
            depth = np.where(mask, camera_depth, -1.0).astype(
                np.float32, copy=False
            )[..., None]

        if background_rgb is not None:
            assert mask is not None
            if rgb is not None:
                rgb[~mask] = background_rgb[~mask]
            if normal is not None:
                normal[~mask] = background_rgb[~mask]

        renderings: dict[str, _Rendering] = {}
        if rgb is not None:
            renderings["rgb"] = rgb
        if normal is not None:
            renderings["normal"] = normal
        if "depth" in requested_types:
            assert depth is not None
            renderings["depth"] = depth
        if "mask" in requested_types:
            assert mask is not None
            renderings["mask"] = mask
        return renderings

    def _configure_scene(self) -> None:
        black_background = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self._scene.set_background(black_background)
        self._scene.show_skybox(False)
        lighting_profile = (
            self._open3d.visualization.rendering.Open3DScene.LightingProfile
        )
        self._scene.set_lighting(
            lighting_profile.MED_SHADOWS,
            np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
        )
        if self.enhanced_rendering:
            module_file = self._open3d.__file__
            if module_file is None:
                raise RuntimeError("Could not locate the Open3D resource directory")
            ibl_base_path = (
                Path(module_file).resolve().parent / "resources" / _ENHANCED_IBL_NAME
            )
            low_level_scene = self._scene.scene
            if not low_level_scene.set_indirect_light(str(ibl_base_path)):
                raise RuntimeError(
                    "Could not load the bundled Open3D hall IBL from "
                    f"{ibl_base_path}_ibl.ktx"
                )
            low_level_scene.enable_indirect_light(True)
            low_level_scene.set_indirect_light_intensity(_ENHANCED_IBL_INTENSITY)

        view = self._scene.view
        view.set_post_processing(False)
        view.set_antialiasing(False)
        if self.enhanced_rendering:
            view.set_sample_count(_ENHANCED_MSAA_SAMPLE_COUNT)
            view.set_shadowing(
                True, self._open3d.visualization.rendering.View.ShadowType.PCF
            )
        else:
            view.set_sample_count(1)
            view.set_shadowing(False)
        view.set_ambient_occlusion(False)

    def _create_material(
        self, shader: str, material_preset: _MaterialPreset | None = None
    ) -> Any:
        material = self._open3d.visualization.rendering.MaterialRecord()
        material.shader = shader
        if shader == "defaultLit":
            material.base_color = np.ones(4, dtype=np.float32)
            material.base_metallic = 0.0
            if material_preset == "rough":
                material.base_roughness = 0.85
                material.base_reflectance = 0.25
            elif material_preset == "smooth":
                material.base_roughness = 0.15
                material.base_reflectance = 0.75
            else:
                material.base_roughness = 0.8
        return material

    def _create_geometry(self, prepared_mesh: _PreparedMesh) -> Any:
        vertices, faces, colors, _ = prepared_mesh
        geometry = self._open3d.geometry.TriangleMesh(
            self._open3d.utility.Vector3dVector(vertices),
            self._open3d.utility.Vector3iVector(faces),
        )
        geometry.vertex_colors = self._open3d.utility.Vector3dVector(colors)
        geometry.compute_vertex_normals(normalized=True)
        return geometry

    def _render_color_image(self) -> NDArray[np.float32]:
        image_u8 = np.asarray(self._renderer.render_to_image())
        return np.asarray(image_u8, dtype=np.float32) / np.float32(255.0)


def _load_open3d() -> ModuleType:
    if sys.platform.startswith("linux"):
        if "open3d" in sys.modules and "EGL_PLATFORM" not in os.environ:
            raise RuntimeError(
                "Open3D was imported before EGL_PLATFORM could be configured; "
                "set EGL_PLATFORM=surfaceless before importing Open3D"
            )
        os.environ.setdefault("EGL_PLATFORM", "surfaceless")

    try:
        return importlib.import_module("open3d")
    except ModuleNotFoundError as error:
        if error.name != "open3d":
            raise
        raise ImportError(
            "Open3DRenderer requires the optional 'open3d' package"
        ) from error


def _validate_render_types(render_types: Sequence[_RenderType]) -> set[_RenderType]:
    if isinstance(render_types, str):
        raise ValueError("render_types must be a sequence of output names")
    requested_types = set(render_types)
    if not requested_types:
        raise ValueError("render_types must contain at least one output name")
    invalid_types = requested_types - _VALID_RENDER_TYPES
    if invalid_types:
        invalid_text = ", ".join(sorted(invalid_types))
        raise ValueError(f"unsupported render types: {invalid_text}")
    return requested_types


def _prepare_mesh_input(
    mesh: Open3DMeshInput, index: int, smooth_shading: bool
) -> _PreparedMesh:
    if not isinstance(mesh, Open3DMeshInput):
        raise TypeError(f"meshes[{index}] must be Open3DMeshInput")

    vertices = np.asarray(mesh.vertices)
    if vertices.ndim != 2 or vertices.shape[0] == 0 or vertices.shape[1] != 3:
        raise ValueError(
            f"meshes[{index}].vertices must have non-empty shape (V, 3)"
        )
    if vertices.dtype.kind not in "iuf":
        raise TypeError(f"meshes[{index}].vertices must use a numeric dtype")
    if not np.all(np.isfinite(vertices)):
        raise ValueError(f"meshes[{index}].vertices must be finite")
    vertices_f64 = np.array(vertices, dtype=np.float64, order="C", copy=True)

    faces = np.asarray(mesh.faces)
    if faces.ndim != 2 or faces.shape[0] == 0 or faces.shape[1] != 3:
        raise ValueError(f"meshes[{index}].faces must have non-empty shape (F, 3)")
    if faces.dtype.kind not in "iu":
        raise TypeError(f"meshes[{index}].faces must use an integer dtype")
    if np.any(faces < 0) or np.any(faces >= vertices_f64.shape[0]):
        raise ValueError(
            f"meshes[{index}].faces contain an index outside the vertex range"
        )
    faces_i32 = np.array(faces, dtype=np.int32, order="C", copy=True)
    colors_f64 = _prepare_vertex_colors(
        mesh.vertex_colors, vertices_f64.shape[0], index
    )
    material_preset = mesh.material_preset
    if material_preset not in _VALID_MATERIAL_PRESETS:
        valid_presets = ", ".join(sorted(_VALID_MATERIAL_PRESETS))
        raise ValueError(
            f"meshes[{index}].material_preset must be one of: {valid_presets}"
        )

    if smooth_shading:
        return vertices_f64, faces_i32, colors_f64, material_preset

    flat_vertices = vertices_f64[faces_i32].reshape(-1, 3)
    flat_faces = np.arange(flat_vertices.shape[0], dtype=np.int32).reshape(-1, 3)
    flat_colors = colors_f64[faces_i32].reshape(-1, 3)
    return flat_vertices, flat_faces, flat_colors, material_preset


def _prepare_vertex_colors(
    colors: NDArray[np.float32] | tuple[float, float, float] | None,
    vertex_count: int,
    mesh_index: int,
) -> NDArray[np.float64]:
    if colors is None:
        return np.ones((vertex_count, 3), dtype=np.float64)

    values = np.asarray(colors)
    if values.shape == (3,):
        values = np.broadcast_to(values, (vertex_count, 3))
    elif values.shape != (vertex_count, 3):
        raise ValueError(
            f"meshes[{mesh_index}].vertex_colors must have shape (3,) or "
            f"({vertex_count}, 3)"
        )
    if values.dtype.kind not in "iuf":
        raise TypeError(
            f"meshes[{mesh_index}].vertex_colors must use a numeric dtype"
        )
    if (
        not np.all(np.isfinite(values))
        or np.any(values < 0.0)
        or np.any(values > 1.0)
    ):
        raise ValueError(
            f"meshes[{mesh_index}].vertex_colors must be finite and in [0, 1]"
        )
    return np.array(values, dtype=np.float64, order="C", copy=True)


def _validate_intrinsics(intrinsics: NDArray[np.float32]) -> NDArray[np.float64]:
    values = np.asarray(intrinsics)
    if values.shape != (3, 3):
        raise ValueError("intrinsics must have shape (3, 3)")
    if values.dtype.kind not in "iuf":
        raise TypeError("intrinsics must use a numeric dtype")
    if not np.all(np.isfinite(values)):
        raise ValueError("intrinsics must be finite")
    camera_k = np.array(values, dtype=np.float64, order="C", copy=True)
    if camera_k[0, 0] <= 0.0 or camera_k[1, 1] <= 0.0:
        raise ValueError("intrinsics focal lengths must be positive")
    if not np.allclose(camera_k[2], (0.0, 0.0, 1.0), atol=1e-8):
        raise ValueError("intrinsics last row must be [0, 0, 1]")
    return camera_k


def _validate_orthographic_camera(
    scale: float, translation: NDArray[np.float32] | tuple[float, float]
) -> tuple[float, NDArray[np.float64]]:
    if isinstance(scale, (bool, np.bool_)) or not isinstance(
        scale, (int, float, np.integer, np.floating)
    ):
        raise TypeError("scale must be a numeric scalar")
    image_scale = float(scale)
    if not np.isfinite(image_scale) or image_scale <= 0.0:
        raise ValueError("scale must be finite and positive")

    translation_px = np.asarray(translation)
    if translation_px.shape != (2,):
        raise ValueError("translation must have shape (2,)")
    if translation_px.dtype.kind not in "iuf":
        raise TypeError("translation must use a numeric dtype")
    if not np.all(np.isfinite(translation_px)):
        raise ValueError("translation must be finite")
    return image_scale, np.array(
        translation_px, dtype=np.float64, order="C", copy=True
    )


def _validate_background(
    background: NDArray[np.float32] | None, render_size: tuple[int, int]
) -> NDArray[np.float32] | None:
    if background is None:
        return None

    values = np.asarray(background)
    expected_shape = (*render_size, 3)
    if values.shape != expected_shape:
        raise ValueError(
            f"background must have shape {expected_shape}, got {values.shape}"
        )
    if values.dtype.kind != "f":
        raise TypeError("background must use a floating dtype")
    if (
        not np.all(np.isfinite(values))
        or np.any(values < 0.0)
        or np.any(values > 1.0)
    ):
        raise ValueError("background must be finite and in [0, 1]")
    return np.array(values, dtype=np.float32, order="C", copy=True)


__all__ = ["Open3DMeshInput", "Open3DRenderer"]
