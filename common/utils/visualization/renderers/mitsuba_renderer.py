"""Render independent mesh objects through one headless Mitsuba scene.

``MitsubaMeshInput`` keeps caller-owned array geometry separate, while
``MitsubaRenderer`` converts every object into one shared depth-aware Mitsuba
scene. The Mitsuba dependency is imported only when a renderer is constructed so
ordinary visualization imports do not initialize a rendering variant.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

type _RenderType = Literal["rgb", "normal", "depth", "mask"]
type _MitsubaVariant = Literal["scalar_rgb", "llvm_ad_rgb", "cuda_ad_rgb"]
type _Rendering = NDArray[np.float32] | NDArray[np.bool_]
type _PreparedMesh = tuple[
    NDArray[np.float64], NDArray[np.int32], NDArray[np.float64]
]

_VALID_RENDER_TYPES: frozenset[_RenderType] = frozenset(
    {"rgb", "normal", "depth", "mask"}
)
_VALID_MITSUBA_VARIANTS = frozenset({"scalar_rgb", "llvm_ad_rgb", "cuda_ad_rgb"})


@dataclass(frozen=True, eq=False)
class MitsubaMeshInput:
    """Describe one independently indexed mesh in a rendered scene.

    Keeping topology and color together prevents object-level mismatches while
    letting the renderer add each mesh directly to Mitsuba. Faces therefore stay
    relative to their own vertices and never need caller-side index offsets,
    unlike the concatenated PyTorch3D batch path.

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
    """

    vertices: NDArray[np.float32]
    faces: NDArray[np.integer]
    vertex_colors: NDArray[np.float32] | tuple[float, float, float] | None = None


class MitsubaRenderer:
    """Render one camera scene containing multiple independent meshes.

    One selected Mitsuba RGB variant owns the framebuffer and scene. Each render
    rebuilds the scene geometry but keeps the variant initialized, avoiding the
    dominant initialization cost while preserving a shared depth buffer across
    all objects.

    The interface mirrors ``Open3DRenderer``: an unbatched, single-scene API that
    consumes OpenCV camera-space numpy arrays and returns numpy images. Both
    perspective and scaled-orthographic projection preserve shared depth testing
    across independently indexed meshes. The renderer supports scalar CPU,
    vectorized LLVM CPU, and CUDA/OptiX execution. Even when an AD-capable variant
    is selected, returned NumPy arrays do not provide autograd or concurrent
    rendering semantics.

    Coordinate handling: Mitsuba's perspective sensor looks along local +Z, with
    local +X pointing left and +Y pointing up in its image. A look-at transform
    (origin, looking +Z, up -Y) maps OpenCV camera-space inputs (+X right, +Y
    down, +Z forward) to that convention without changing mesh winding. Mitsuba
    exposes one focal length, so an internal copy of each mesh is scaled along Y
    by ``fy / fx`` to preserve the full OpenCV pinhole projection.

    Parameters
    ----------
    render_size : tuple[int, int], default=(256, 256)
        Output ``(height, width)`` in pixels. Both dimensions must be positive.
    smooth_shading : bool, default=True
        Use shared vertex normals when true. When false, triangle corners are
        expanded so adjacent faces retain independent normals.
    variant : {"scalar_rgb", "llvm_ad_rgb", "cuda_ad_rgb"}, default="scalar_rgb"
        Mitsuba computational backend. CUDA execution requires a working NVIDIA
        driver and OptiX runtime.
    rgb_samples_per_pixel : int, default=1
        Positive Monte Carlo sample count for shaded RGB path tracing. Depth,
        mask, and normal AOVs retain one sample per pixel.

    Attributes
    ----------
    render_size : tuple[int, int]
        Output ``(height, width)`` in pixels.
    smooth_shading : bool
        Whether indexed vertices share interpolated normals.
    variant : str
        Requested Mitsuba computational backend.
    rgb_samples_per_pixel : int
        Monte Carlo sample count used by shaded RGB rendering.

    Raises
    ------
    ValueError
        If either render dimension is non-positive, the variant is unsupported,
        or the RGB sample count is non-positive.
    TypeError
        If the RGB sample count is not an integer.
    ImportError
        If Mitsuba is not installed.
    RuntimeError
        If the requested variant is absent from the installed Mitsuba build.

    Side Effects
    ------------
    On construction, imports ``mitsuba`` and changes Mitsuba's process-wide
    active variant to the requested backend.

    Notes
    -----
    Reuse an instance for sequential scenes in one thread and avoid mixing
    instances with different variants because Mitsuba variant selection is
    process-wide. The foreground mask and camera-space Z come from Mitsuba depth
    and position AOVs rather than the film alpha channel. The constant emitter is
    hidden from primary camera rays so it lights surfaces without replacing the
    default black background. RGB shading is not pixel-identical to PyTorch3D or
    Open3D.
    """

    def __init__(
        self,
        render_size: tuple[int, int] = (256, 256),
        *,
        smooth_shading: bool = True,
        variant: _MitsubaVariant = "scalar_rgb",
        rgb_samples_per_pixel: int = 1,
    ) -> None:
        height, width = (int(dimension) for dimension in render_size)
        if height <= 0 or width <= 0:
            raise ValueError("render_size dimensions must be positive")
        if variant not in _VALID_MITSUBA_VARIANTS:
            valid_variants = ", ".join(sorted(_VALID_MITSUBA_VARIANTS))
            raise ValueError(f"variant must be one of: {valid_variants}")
        if isinstance(rgb_samples_per_pixel, bool) or not isinstance(
            rgb_samples_per_pixel, (int, np.integer)
        ):
            raise TypeError("rgb_samples_per_pixel must be an integer")
        rgb_spp = int(rgb_samples_per_pixel)
        if rgb_spp <= 0:
            raise ValueError("rgb_samples_per_pixel must be positive")

        self.render_size = (height, width)
        self.smooth_shading = bool(smooth_shading)
        self.variant = variant
        self.rgb_samples_per_pixel = rgb_spp
        self._mi = _load_mitsuba()
        if variant not in self._mi.variants():
            raise RuntimeError(
                f"Mitsuba variant {variant!r} is not available in this build"
            )
        self._mi.set_variant(variant)
        # Camera looks +Z with up -Y so OpenCV camera-space geometry (+Z forward,
        # +Y down) is imaged without transforming the vertices themselves.
        self._camera_to_world = self._mi.ScalarTransform4f.look_at(
            [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]
        )

    def render_perspective_view(
        self,
        render_types: Sequence[_RenderType],
        meshes: Sequence[MitsubaMeshInput],
        intrinsics: NDArray[np.float32],
        background: NDArray[np.float32] | None = None,
    ) -> dict[str, _Rendering]:
        """Rasterize independent meshes through one OpenCV pinhole camera.

        Every mesh is added as a separate Mitsuba shape with its own BSDF before
        rendering. This keeps object topology independent while making all
        objects participate in the same depth test, avoiding the manual
        vertex/face concatenation that the PyTorch3D batch path requires.

        Parameters
        ----------
        render_types : sequence of str
            Requested outputs chosen from ``rgb``, ``normal``, ``depth``, and
            ``mask``. At least one output must be requested.
        meshes : sequence of MitsubaMeshInput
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
            arrays in ``[0, 1]`` with shape (H, W, 3). ``depth`` is a float32
            camera-space depth with shape (H, W, 1) and -1.0 at background
            pixels. ``mask`` is a boolean array with shape (H, W).

        Raises
        ------
        TypeError
            If a scene item is not ``MitsubaMeshInput`` or faces do not use an
            integer dtype.
        ValueError
            If render types, geometry arrays, colors, intrinsics, or background
            violate their documented contracts.

        Notes
        -----
        Mitsuba's sensor provides one focal length. The renderer uses ``fx`` for
        that sensor and projects an internal Y-scaled geometry copy so ``fy`` is
        represented exactly. The position AOV then supplies OpenCV camera-space
        Z (positive forward), while its companion depth AOV distinguishes
        foreground from background.
        """
        requested_types = _validate_render_types(render_types)
        prepared_meshes = self._prepare_meshes(meshes)
        camera_k = _validate_intrinsics(intrinsics)
        background_rgb = _validate_background(background, self.render_size)
        projection_scale_y = float(camera_k[1, 1] / camera_k[0, 0])
        sensor = self._build_perspective_sensor(camera_k)
        return self._render_scene(
            requested_types,
            prepared_meshes,
            background_rgb,
            sensor,
            projection_scale_y=projection_scale_y,
        )

    def render_orthographic_view(
        self,
        render_types: Sequence[_RenderType],
        meshes: Sequence[MitsubaMeshInput],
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
        meshes : sequence of MitsubaMeshInput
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
            If a scene item is not ``MitsubaMeshInput``, faces do not use an
            integer dtype, or camera parameters do not use numeric values.
        ValueError
            If render types, geometry arrays, colors, camera parameters, or
            background violate their documented contracts.

        Notes
        -----
        ``scale`` and ``translation`` use direct image-pixel semantics. Upstream
        crop-relative weak-camera parameters must be converted before use.
        """
        requested_types = _validate_render_types(render_types)
        prepared_meshes = self._prepare_meshes(meshes)
        image_scale, translation_px = _validate_orthographic_camera(
            scale, translation
        )
        background_rgb = _validate_background(background, self.render_size)
        sensor = self._build_orthographic_sensor(image_scale, translation_px)
        return self._render_scene(
            requested_types,
            prepared_meshes,
            background_rgb,
            sensor,
            projection_scale_y=1.0,
        )

    def _prepare_meshes(
        self, meshes: Sequence[MitsubaMeshInput]
    ) -> tuple[_PreparedMesh, ...]:
        mesh_items = tuple(meshes)
        if not mesh_items:
            raise ValueError("meshes must contain at least one mesh")
        return tuple(
            _prepare_mesh_input(mesh, index, self.smooth_shading)
            for index, mesh in enumerate(mesh_items)
        )

    def _render_scene(
        self,
        requested_types: set[_RenderType],
        prepared_meshes: tuple[_PreparedMesh, ...],
        background_rgb: NDArray[np.float32] | None,
        sensor: Any,
        *,
        projection_scale_y: float,
    ) -> dict[str, _Rendering]:
        """Render prepared geometry through one configured Mitsuba sensor."""
        shapes = tuple(
            self._create_geometry(f"mesh_{index}", prepared, projection_scale_y)
            for index, prepared in enumerate(prepared_meshes)
        )

        rgb: NDArray[np.float32] | None = None
        normal: NDArray[np.float32] | None = None
        mask: NDArray[np.bool_] | None = None
        depth: NDArray[np.float32] | None = None

        # AOV depth remains zero at background pixels regardless of the emitter.
        needs_mask = bool({"depth", "mask"} & requested_types) or (
            background_rgb is not None
        )
        if needs_mask:
            depth, mask = self._render_depth(shapes, sensor)

        if "rgb" in requested_types or "normal" in requested_types:
            rgb, normal = self._render_color(
                shapes,
                sensor,
                projection_scale_y=projection_scale_y,
                want_rgb="rgb" in requested_types,
                want_normal="normal" in requested_types,
            )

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

    def _render_depth(
        self, shapes: tuple[Any, ...], sensor: Any
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        """Render metric depth and derive the foreground boolean mask.

        Mitsuba's position AOV exposes each visible world-space intersection.
        Geometry remains unchanged along Z under the internal focal-length
        correction, so the position's Z component is the original OpenCV
        camera-space depth. A companion depth AOV is zero at background pixels
        and supplies the foreground mask.
        """
        mi = self._mi
        scene = mi.load_dict(
            {
                "type": "scene",
                "integrator": {
                    "type": "aov",
                    "aovs": "distance:depth,position:position",
                },
                "sensor_0": sensor,
                **{f"shape_{i}": s for i, s in enumerate(shapes)},
            }
        )
        image = np.asarray(mi.render(scene, sensor=0, spp=1))
        distance = np.ascontiguousarray(image[..., 0].astype(np.float32, copy=True))
        camera_z = np.ascontiguousarray(image[..., 3].astype(np.float32, copy=True))
        mask = distance > 0.0
        depth = np.where(mask, camera_z, -1.0).astype(np.float32)[..., None]
        return depth, mask

    def _render_color(
        self,
        shapes: tuple[Any, ...],
        sensor: Any,
        *,
        projection_scale_y: float,
        want_rgb: bool,
        want_normal: bool,
    ) -> tuple[NDArray[np.float32] | None, NDArray[np.float32] | None]:
        """Render the shaded RGB image and optionally the shading-normal map.

        A hidden constant emitter illuminates the diffuse surfaces uniformly
        while primary rays that miss geometry retain the default black
        background. Explicit caller backgrounds are composited with the
        depth-derived mask by the public rendering methods.
        """
        mi = self._mi
        emitter = mi.load_dict(
            {
                "type": "constant",
                "radiance": {"type": "rgb", "value": [1.0, 1.0, 1.0]},
            }
        )
        shape_kwargs = {f"shape_{i}": s for i, s in enumerate(shapes)}

        rgb = None
        if want_rgb:
            scene = mi.load_dict(
                {
                    "type": "scene",
                    "integrator": {
                        "type": "path",
                        "max_depth": 3,
                        "hide_emitters": True,
                    },
                    "sensor_0": sensor,
                    "emitter": emitter,
                    **shape_kwargs,
                }
            )
            image = np.asarray(
                mi.render(scene, sensor=0, spp=self.rgb_samples_per_pixel)
            )
            rgb = np.clip(image[..., :3], 0.0, 1.0).astype(np.float32, copy=True)

        normal = None
        if want_normal:
            normal_scene = mi.load_dict(
                {
                    "type": "scene",
                    "integrator": {
                        "type": "aov",
                        "aovs": "nn:sh_normal",
                        "image": {
                            "type": "path",
                            "max_depth": 3,
                            "hide_emitters": True,
                        },
                    },
                    "sensor_0": sensor,
                    "emitter": emitter,
                    **shape_kwargs,
                }
            )
            normal_image = np.asarray(mi.render(normal_scene, sensor=0, spp=1))
            # AOV channels follow the RGB channels: indices 3:6 hold sh_normal.
            normal_world = normal_image[..., 3:6].astype(np.float32, copy=True)
            normal = self._world_normal_to_image(normal_world, projection_scale_y)
        return rgb, normal

    def _build_perspective_sensor(self, camera_k: NDArray[np.float64]) -> Any:
        """Build a perspective sensor from an OpenCV intrinsics matrix."""
        mi = self._mi
        height, width = self.render_size
        fx = float(camera_k[0, 0])
        cx = float(camera_k[0, 2])
        cy = float(camera_k[1, 2])
        fov_x = float(np.degrees(2.0 * np.arctan(width / (2.0 * fx))))
        # Mitsuba subtracts these normalized offsets from projected film samples.
        principal_point_offset_x = 0.5 - cx / width
        principal_point_offset_y = 0.5 - cy / height
        return mi.load_dict(
            {
                "type": "perspective",
                "fov": fov_x,
                "fov_axis": "x",
                "principal_point_offset_x": principal_point_offset_x,
                "principal_point_offset_y": principal_point_offset_y,
                "near_clip": 0.01,
                "far_clip": 100.0,
                "to_world": self._camera_to_world,
                "film": {
                    "type": "hdrfilm",
                    "width": width,
                    "height": height,
                    "rfilter": {"type": "box"},
                    "pixel_format": "rgb",
                    "component_format": "float32",
                },
                "sampler": {"type": "independent", "sample_count": 1},
            }
        )

    def _build_orthographic_sensor(
        self, scale: float, translation_px: NDArray[np.float64]
    ) -> Any:
        """Build a scaled-orthographic sensor in OpenCV image coordinates."""
        mi = self._mi
        height, width = self.render_size
        half_width = width / (2.0 * scale)
        center_x = (width * 0.5 - float(translation_px[0])) / scale
        center_y = (height * 0.5 - float(translation_px[1])) / scale
        camera_to_world = mi.ScalarTransform4f.look_at(
            [center_x, center_y, 0.0], [center_x, center_y, 1.0], [0.0, -1.0, 0.0]
        ) @ mi.ScalarTransform4f.scale([half_width, half_width, 1.0])
        return mi.load_dict(
            {
                "type": "orthographic",
                "near_clip": 0.01,
                "far_clip": 100.0,
                "to_world": camera_to_world,
                "film": {
                    "type": "hdrfilm",
                    "width": width,
                    "height": height,
                    "rfilter": {"type": "box"},
                    "pixel_format": "rgb",
                    "component_format": "float32",
                },
                "sampler": {"type": "independent", "sample_count": 1},
            }
        )

    def _create_geometry(
        self, name: str, prepared_mesh: _PreparedMesh, projection_scale_y: float
    ) -> Any:
        """Build a Mitsuba mesh with a vertex-color BSDF from prepared geometry.

        Mitsuba's perspective sensor has one focal length. Scaling an internal
        vertex copy along Y by ``fy / fx`` makes its vertical projection equal
        the supplied OpenCV ``fy`` while leaving caller data, topology, and Z
        unchanged.
        """
        mi = self._mi
        vertices, faces, colors = prepared_mesh
        projected_vertices = vertices.copy()
        projected_vertices[:, 1] *= projection_scale_y

        mesh = mi.Mesh(
            name,
            vertex_count=projected_vertices.shape[0],
            face_count=faces.shape[0],
            has_vertex_normals=True,
        )
        params = mi.traverse(mesh)
        params["vertex_positions"] = np.ascontiguousarray(
            projected_vertices, dtype=np.float32
        ).reshape(-1)
        params["faces"] = np.ascontiguousarray(faces, dtype=np.uint32).reshape(-1)
        params.update()
        mesh.recompute_vertex_normals()
        mesh.add_attribute(
            "vertex_color",
            3,
            np.ascontiguousarray(colors, dtype=np.float32).reshape(-1),
        )
        mesh.set_bsdf(
            mi.load_dict(
                {
                    "type": "diffuse",
                    "reflectance": {
                        "type": "mesh_attribute",
                        "name": "vertex_color",
                    },
                }
            )
        )
        return mesh

    @staticmethod
    def _world_normal_to_image(
        normal_world: NDArray[np.float32], projection_scale_y: float
    ) -> NDArray[np.float32]:
        """Restore OpenCV-space normals and map valid pixels into [0, 1]."""
        normal_camera = np.array(
            normal_world, dtype=np.float32, order="C", copy=True
        )
        # Undo the inverse-transpose normal effect of Y-projected geometry.
        normal_camera[..., 1] *= projection_scale_y
        normal_length = np.linalg.norm(normal_camera, axis=-1, keepdims=True)
        valid = normal_length[..., 0] > 0.0
        np.divide(
            normal_camera,
            normal_length,
            out=normal_camera,
            where=normal_length > 0.0,
        )
        normal_map = np.zeros_like(normal_camera)
        normal_map[valid] = (normal_camera[valid] + 1.0) * 0.5
        return np.clip(normal_map, 0.0, 1.0).astype(np.float32, copy=False)


def _load_mitsuba() -> ModuleType:
    """Import Mitsuba lazily so module import never initializes the runtime."""
    try:
        return importlib.import_module("mitsuba")
    except ModuleNotFoundError as error:
        if error.name != "mitsuba":
            raise
        raise ImportError(
            "MitsubaRenderer requires the optional 'mitsuba' package"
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
    mesh: MitsubaMeshInput, index: int, smooth_shading: bool
) -> _PreparedMesh:
    if not isinstance(mesh, MitsubaMeshInput):
        raise TypeError(f"meshes[{index}] must be MitsubaMeshInput")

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

    if smooth_shading:
        return vertices_f64, faces_i32, colors_f64

    flat_vertices = vertices_f64[faces_i32].reshape(-1, 3)
    flat_faces = np.arange(flat_vertices.shape[0], dtype=np.int32).reshape(-1, 3)
    flat_colors = colors_f64[faces_i32].reshape(-1, 3)
    return flat_vertices, flat_faces, flat_colors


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


__all__ = ["MitsubaMeshInput", "MitsubaRenderer"]
