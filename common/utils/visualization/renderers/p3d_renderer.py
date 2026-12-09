import contextlib
import warnings
from typing import Any

import torch
import torch.nn as nn
from pytorch3d.ops import interpolate_face_attributes
from pytorch3d.renderer import (
    BlendParams,
    Materials,
    MeshRasterizer,
    MeshRenderer,
    RasterizationSettings,
    TexturesVertex,
)
from pytorch3d.renderer.cameras import (
    CamerasBase,
    OrthographicCameras,
    PerspectiveCameras,
    look_at_view_transform,
)
from pytorch3d.renderer.lighting import AmbientLights, DirectionalLights, PointLights
from pytorch3d.renderer.mesh.rasterizer import Fragments
from pytorch3d.renderer.mesh.shader import HardFlatShader, HardPhongShader
from pytorch3d.renderer.utils import TensorProperties
from pytorch3d.structures import Meshes
from torch import Tensor

_LightType = PointLights | DirectionalLights | AmbientLights


# ----------------
def normalize_points_to_ndc(points_3d: Tensor) -> Tensor:
    """Normalize batched 3D points to the [-1, 1] NDC cube.

    Parameters
    ----------
    points_3d : Tensor
        Batched 3D points. Shape: (B, N, 3).

    Returns
    -------
    Tensor
        Normalized points centered and scaled to [-1, 1]. Shape: (B, N, 3).

    Raises
    ------
    None
        This function does not raise any exceptions.
    """
    max_corner = points_3d.max(dim=1, keepdim=True).values  # (B, N, 3) -> (B, 1, 3)
    min_corner = points_3d.min(dim=1, keepdim=True).values  # (B, N, 3) -> (B, 1, 3)
    centroid = (max_corner + min_corner) / 2.0
    scale = (max_corner - min_corner).max(dim=-1, keepdim=True).values
    normalized = (points_3d - centroid) / (scale + 1e-8)
    return normalized


# ----------------
DEFAULT_MATERIAL: Materials = Materials(
    ambient_color=[[0.5, 0.5, 0.5]],
    diffuse_color=[[0.5, 0.5, 0.5]],
    specular_color=[[0.1, 0.1, 0.1]],
)

DEFAULT_POINT_LIGHTS: PointLights = PointLights(
    ambient_color=[[1.0, 1.0, 1.0]],
    diffuse_color=[[0.7, 0.7, 0.7]],
    specular_color=[[0.7, 0.7, 0.7]],
    location=[[0.0, 0.0, -1.0]],
)


## =================
class Pytorch3DRenderer(TensorProperties):
    """Thin wrapper around the PyTorch3D rasterizer + shader stack.

    Provides unified interface for rendering 3D meshes to 2D images with support
    for perspective and orthographic cameras, RGB/normal/depth outputs, and
    background compositing.

    Attributes
    ----------
    render_size : Tensor
        Output image resolution (H, W). Shape: (2,), default=(256, 256).
    camera_correction_rotation : Tensor
        Rotation matrix to align PyTorch3D coordinates with OpenCV. Shape: (3, 3).
    rasterizer : nn.Module
        MeshRasterizer for converting meshes to fragments.
    shader : nn.Module
        HardPhongShader or HardFlatShader for pixel coloring.
    material : Materials
        Surface material properties for shading.
    light : _LightType
        Lighting configuration (PointLights, DirectionalLights, or AmbientLights).
    camera : nn.Module
        Default orthographic camera for reference.
    smooth_shading : bool
        Whether to use vertex-interpolated (True) or flat (False) shading.

    Examples
    --------
    >>> renderer = Pytorch3DRenderer(render_size=(512, 512))
    >>> outputs = renderer.render_perspective_view(
    ...     render_types=['rgb', 'depth'],
    ...     vertices=verts,  # (B, N, 3)
    ...     faces=faces,     # (B, F, 3)
    ...     intrinsics=K,    # (B, 3, 3)
    ... )
    >>> rgb_image = outputs['rgb']  # (B, H, W, 3)
    """

    render_size: Tensor
    camera_correction_rotation: Tensor

    rasterizer: nn.Module
    shader: nn.Module
    material: Materials
    light: _LightType
    camera: nn.Module

    # ----------------
    def __init__(
        self,
        render_size: tuple[int, int] = (256, 256),
        smooth_shading: bool = True,
        material: Materials = DEFAULT_MATERIAL,
        light: _LightType = DEFAULT_POINT_LIGHTS,
    ) -> None:
        """Initialize Pytorch3DRenderer with rasterizer, shader, and default camera.

        Parameters
        ----------
        render_size : Tuple[int, int], optional
            Output image resolution (height, width). Default: (256, 256).
        smooth_shading : bool, optional
            Use HardPhongShader (True) or HardFlatShader (False). Default: True.
        material : Materials, optional
            Surface material properties. Default: DEFAULT_MATERIAL.
        light : _LightType, optional
            Light source configuration. Default: DEFAULT_POINT_LIGHTS.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.register_buffer("render_size", torch.tensor(render_size))

        self.register_module("material", material)
        self.register_module("light", light)

        # Configure rasterization settings for hard edges
        rast_config = RasterizationSettings(
            image_size=render_size, blur_radius=0.0, bin_size=0, cull_backfaces=False
        )
        self.register_module(
            "rasterizer", MeshRasterizer(cameras=None, raster_settings=rast_config)
        )

        self.smooth_shading = smooth_shading
        # Black background with minimal blending for clean edges
        blend_params = BlendParams(
            sigma=1e-4, gamma=1e-4, background_color=(0.0, 0.0, 0.0)
        )
        ShaderClass = HardPhongShader if self.smooth_shading else HardFlatShader
        self.register_module("shader", ShaderClass(blend_params=blend_params))

        # NOTE: PyTorch3D uses OpenGL Coordinate System (+X left, +Y up, +Z into image) while OpenCV uses
        # (+X right, +Y down, +Z into image). Apply correction to produce standard images.
        correction_rotation, correction_translation = look_at_view_transform(
            dist=1.0, elev=0.0, azim=180.0, up=((0, -1, 0),)
        )
        self.register_buffer("camera_correction_rotation", correction_rotation)
        self.register_module(
            "camera",
            OrthographicCameras(R=correction_rotation, T=correction_translation),
        )

    # ----------------
    def build_perspective_cameras(self, intrinsics: Tensor) -> PerspectiveCameras:
        """Create per-sample perspective cameras from camera intrinsics matrices.

        Parameters
        ----------
        intrinsics : Tensor
            Camera calibration matrices containing fx, fy, cx, cy. Shape: (B, 3, 3).

        Returns
        -------
        PerspectiveCameras
            Batch of perspective cameras configured in screen space.

        Raises
        ------
        AssertionError
            If intrinsics shape is not (B, 3, 3).
        """
        batch = intrinsics.shape[0]
        assert intrinsics.shape[1:] == (3, 3), (
            f"Invalid intrinsics shape {intrinsics.shape}."
        )

        device = self._device
        intrinsics_f32 = intrinsics.to(device=device, dtype=torch.float32)
        # Extract focal length and principal point from intrinsics
        focal_length = torch.stack(
            [intrinsics_f32[:, 0, 0], intrinsics_f32[:, 1, 1]], dim=-1
        )
        principal_point = intrinsics_f32[:, :2, 2]
        cameras = PerspectiveCameras(
            focal_length=focal_length.to(device),
            principal_point=principal_point.to(device),
            R=self.camera_correction_rotation.expand(batch, -1, -1),
            T=torch.zeros(batch, 3).to(device),
            image_size=self.render_size.unsqueeze(0).expand(batch, -1),
            in_ndc=False,
            device=device,
        )
        return cameras

    # ----------------
    def build_orthographic_cameras(
        self, scale: Tensor, translation: Tensor
    ) -> OrthographicCameras:
        """Create orthographic cameras from scale and translation parameters.

        Parameters
        ----------
        scale : Tensor
            Per-image isotropic scale factors. Shape: (B, 1).
        translation : Tensor
            XY offsets in pixels. Shape: (B, 2).

        Returns
        -------
        OrthographicCameras
            Batch of orthographic cameras aligned with PyTorch3D screen space.

        Raises
        ------
        AssertionError
            If scale shape is not (B, 1) or translation shape is not (B, 2).
        """
        batch = scale.shape[0]
        assert scale.shape[1:] == (1,), f"Invalid scale shape {scale.shape}."
        assert translation.shape[1:] == (2,), (
            f"Invalid translation shape {translation.shape}."
        )

        device = self._device
        scale_f32 = scale.to(device=device, dtype=torch.float32)
        translation_f32 = translation.to(device=device, dtype=torch.float32)
        cameras = OrthographicCameras(
            focal_length=scale_f32.expand(-1, 2).to(device),
            principal_point=translation_f32.to(device),
            R=self.camera_correction_rotation.expand(batch, -1, -1),
            T=torch.zeros(batch, 3).to(device),
            image_size=self.render_size.unsqueeze(0).expand(batch, -1),
            in_ndc=False,
            device=device,
        )
        return cameras

    # ----------------
    def _autocast_disabled(self) -> contextlib.AbstractContextManager:
        """Return context manager that disables autocast for PyTorch3D custom ops."""
        device_type = self._device.type
        if device_type in {"cuda", "cpu"}:
            return torch.autocast(device_type=device_type, enabled=False)
        return contextlib.nullcontext()

    # ----------------
    def rasterize(
        self, meshes: Meshes, cameras: CamerasBase, *, disable_autocast: bool = True
    ) -> Fragments:
        """Convert meshes into rasterized fragments for downstream shading.

        Parameters
        ----------
        meshes : Meshes
            Batched 3D meshes to project onto image plane.
        cameras : CamerasBase
            Camera instances defining the projection model.
        disable_autocast : bool, optional
            Whether to disable autocast internally. Set False if already wrapped
            externally to avoid nested contexts. Default: True.

        Returns
        -------
        Fragments
            PyTorchD Fragments tuple containing pix_to_face, bary_coords, and zbuf.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        # Run rasterization in fp32 even under AMP; PyTorch3D custom ops require fp32
        if disable_autocast:
            with self._autocast_disabled():
                return self.rasterizer(meshes, cameras=cameras)
        return self.rasterizer(meshes, cameras=cameras)

    # ----------------
    def render_from_fragments(
        self,
        fragments: Fragments,
        meshes: Meshes,
        cameras: CamerasBase,
        render_types: list[str],
        background_images: Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Tensor]:
        """Convert rasterized fragments into color/normal/depth outputs.

        Parameters
        ----------
        fragments : Fragments
            Rasterizer output containing pix_to_face, bary_coords, and zbuf.
        meshes : Meshes
            Mesh batch aligned with fragments.
        cameras : CamerasBase
            Camera batch used during rasterization (required by shader).
        render_types : List[str]
            Target outputs from ['rgb', 'normal', 'depth'].
        background_images : Optional[Tensor], optional
            Background images for compositing. Shape: (B, H, W, 3), values in [0, 1].
            Depth rendering ignores this parameter. Default: None.
        **kwargs : Any
            Optional overrides for 'lights' or 'materials'.

        Returns
        -------
        Dict[str, Tensor]
            Dictionary mapping render type to output tensor:
            - 'rgb': Shape (B, H, W, 3), values in [0, 1]
            - 'normal': Shape (B, H, W, 3), values in [0, 1]
            - 'depth': Shape (B, H, W, 1), z-buffer values

        Raises
        ------
        AssertionError
            If render_types contains invalid type or background_images has wrong shape.
        """
        valid_render_types = ["rgb", "normal", "depth"]
        for render_type in render_types:
            assert render_type in valid_render_types, (
                f"Invalid render type {render_type}."
            )

        if background_images is not None:
            assert (
                background_images.ndim == 4 and background_images.shape[-1] == 3
            ), f"Invalid background_images shape {background_images.shape}."
            backgrounds = background_images.to(self._device)
        else:
            backgrounds = None

        device = self._device
        renderings: dict[str, Tensor] = {}

        pix_to_face = fragments.pix_to_face[..., :1]  # (B, H, W, 1)
        background_mask = (pix_to_face == -1).squeeze(-1)  # (B, H, W)

        # Generate RGB rendering with shading
        if "rgb" in render_types:
            lights = kwargs.get("lights", self.light).to(device)
            materials = kwargs.get("materials", self.material).to(device)
            rgbs = self.shader(
                fragments=fragments,
                meshes=meshes,
                cameras=cameras,
                lights=lights,
                materials=materials,
            )[..., :3]  # (B, H, W, 3), discard alpha channel

            if backgrounds is not None:
                rgbs[background_mask] = backgrounds[background_mask]

            renderings.update({"rgb": rgbs})

        # Generate normal maps from mesh normals
        if "normal" in render_types:
            if self.smooth_shading:
                vertex_normals = meshes.verts_normals_packed()
                assert vertex_normals is not None, (
                    "Vertex normals are not available in the meshes."
                )
                face_normals = vertex_normals[meshes.faces_packed()]
                normal_maps = interpolate_face_attributes(
                    pix_to_face, fragments.bary_coords[..., :1, :], face_normals
                ).squeeze(-2)  # (B, H, W, 3)
            else:
                sample_indices = pix_to_face.clone()
                sample_indices[background_mask] = 0
                sample_indices = sample_indices.reshape(-1, 1).expand(-1, 3)

                face_normals = meshes.faces_normals_packed()
                assert face_normals is not None, (
                    "Face normals are not available in the meshes."
                )
                normal_maps = torch.gather(face_normals, dim=0, index=sample_indices)
                normal_maps = normal_maps.reshape(*pix_to_face.shape[:-1], 3)

            # Remap from [-1, 1] to [0, 1] for visualization
            normal_maps = (normal_maps + 1.0) / 2.0
            normal_maps[background_mask] = 0.0
            normal_maps = normal_maps.clamp(0.0, 1.0)

            if backgrounds is not None:
                normal_maps[background_mask] = backgrounds[background_mask]

            renderings.update({"normal": normal_maps})

        # Extract depth from z-buffer
        if "depth" in render_types:
            depth_maps = fragments.zbuf[..., :1]  # (B, H, W, 1)
            renderings.update({"depth": depth_maps})

        return renderings

    # ----------------
    def render_perspective_view(
        self,
        render_types: list[str],
        vertices: Tensor,
        faces: Tensor,
        intrinsics: Tensor,
        backgrounds: Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Tensor]:
        """Rasterize meshes with perspective cameras and return requested maps.

        Parameters
        ----------
        render_types : List[str]
            Target outputs from ['rgb', 'normal', 'depth'].
        vertices : Tensor
            Mesh vertices. Shape: (B, N, 3).
        faces : Tensor
            Triangular face indices. Shape: (B, F, 3).
        intrinsics : Tensor
            Camera intrinsics matrices. Shape: (B, 3, 3).
        backgrounds : Optional[Tensor], optional
            Background images for compositing. Shape: (B, H, W, 3), values in [0, 1].
            Default: None (black background).
        **kwargs : Any
            Optional parameters including 'textures' and 'lights'.

        Returns
        -------
        Dict[str, Tensor]
            Dictionary mapping render type to output tensors.

        Raises
        ------
        AssertionError
            If batch size of backgrounds does not match vertices, or if input shapes are invalid.
        """
        if backgrounds is not None:
            assert backgrounds.shape[0] == vertices.shape[0], (
                f"Batch size mismatch: backgrounds {backgrounds.shape[0]}, vertices {vertices.shape[0]}."
            )

        textures = kwargs.get(
            "textures", torch.ones_like(vertices)
        )  # Default white texture
        self._check_inputs(vertices, faces, textures, intrinsics, None)

        device = self._device
        # Build meshes and cameras in fp32 within autocast-disabled region
        with self._autocast_disabled():
            vertices_f32 = vertices.to(device=device, dtype=torch.float32)
            textures_f32 = textures.to(device=device, dtype=torch.float32)
            faces_i64 = faces.to(device=device)
            texture_vert = TexturesVertex(verts_features=textures_f32)
            meshes = Meshes(vertices_f32, faces_i64, texture_vert)
            cameras = self.build_perspective_cameras(intrinsics)
            fragments = self.rasterize(meshes, cameras, disable_autocast=False)
        renderings = self.render_from_fragments(
            fragments,
            meshes,
            cameras,
            render_types,
            background_images=backgrounds,
            **kwargs,
        )
        return renderings

    # ----------------
    def render_orthographic_view(
        self,
        render_types: list[str],
        vertices: Tensor,
        faces: Tensor,
        ortho_params: tuple[Tensor, Tensor],
        backgrounds: Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Tensor]:
        """Rasterize meshes with orthographic cameras and return requested maps.

        Parameters
        ----------
        render_types : List[str]
            Target outputs from ['rgb', 'normal', 'depth'].
        vertices : Tensor
            Mesh vertices. Shape: (B, N, 3).
        faces : Tensor
            Triangular face indices. Shape: (B, F, 3).
        ortho_params : Tuple[Tensor, Tensor]
            Scale and translation parameters (scale: (B, 1), translation: (B, 2)).
        backgrounds : Optional[Tensor], optional
            Background images for compositing. Shape: (B, H, W, 3), values in [0, 1].
            Default: None.
        **kwargs : Any
            Optional parameters including 'textures' and 'lights'.

        Returns
        -------
        Dict[str, Tensor]
            Dictionary mapping render type to output tensors.

        Raises
        ------
        UserWarning
            Warns that orthographic projection is not fully verified.
        AssertionError
            If batch size of backgrounds does not match vertices, or if input shapes are invalid.
        """
        warnings.warn(
            "The orthographic projection method is not verified yet, please use it with caution!",
            UserWarning,
        )
        if backgrounds is not None:
            assert backgrounds.shape[0] == vertices.shape[0], (
                f"Batch size mismatch: backgrounds {backgrounds.shape[0]}, vertices {vertices.shape[0]}."
            )

        scale, translation = ortho_params
        textures = kwargs.get(
            "textures", torch.ones_like(vertices) * 0.9
        )  # Slightly dimmer default
        self._check_inputs(vertices, faces, textures, None, (scale, translation))

        device = self._device
        with self._autocast_disabled():
            vertices_f32 = vertices.to(device=device, dtype=torch.float32)
            textures_f32 = textures.to(device=device, dtype=torch.float32)
            faces_i64 = faces.to(device=device)
            texture_vert = TexturesVertex(verts_features=textures_f32)
            meshes = Meshes(vertices_f32, faces_i64, texture_vert)
            cameras = self.build_orthographic_cameras(scale, translation)
            fragments = self.rasterize(meshes, cameras, disable_autocast=False)
        renderings = self.render_from_fragments(
            fragments,
            meshes,
            cameras,
            render_types,
            background_images=backgrounds,
            **kwargs,
        )
        return renderings

    # ----------------
    def restore_face_indices(self, meshes: Meshes, pix_to_face: Tensor) -> Tensor:
        """Convert packed face indices back to per-mesh relative indices.

        Enables pixel-level semantic classification by mapping packed indices
        back to per-mesh indices. Useful for distinguishing different parts
        (e.g., left/right hand, finger segments) based on face membership.

        Parameters
        ----------
        meshes : Meshes
            Batch of meshes used for rasterization.
        pix_to_face : Tensor
            Packed face indices from rasterization. Shape: (B, H, W, K).
            Value -1 indicates background pixels.

        Returns
        -------
        Tensor
            Per-mesh relative face indices. Shape: (B, H, W, K).
            Value -1 indicates background pixels.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        start_indices = meshes.mesh_to_faces_packed_first_idx().reshape(-1, 1, 1, 1)  # type: ignore
        adjusted = pix_to_face - start_indices
        adjusted[pix_to_face < 0] = -1
        return adjusted

    # ----------------
    def _check_inputs(
        self,
        vertices: Tensor,
        faces: Tensor,
        textures: Tensor | None = None,
        intrinsics: Tensor | None = None,
        ortho_params: tuple[Tensor, Tensor] | None = None,
    ) -> None:
        """Assert input tensors have valid shapes and consistent batch dimensions."""
        batch, vertex_count, _ = vertices.shape
        assert vertices.ndim == 3 and vertices.shape[-1] == 3, (
            f"Invalid vertices shape {vertices.shape}"
        )

        assert faces.ndim == 3 and faces.shape[-1] == 3, (
            f"Invalid faces shape {faces.shape}"
        )
        assert faces.shape[0] == batch, (
            f"Batch size mismatch: vertices {batch}, faces {faces.shape[0]}"
        )

        if textures is not None:
            expected_shape = (batch, vertex_count, 3)
            assert textures.shape == expected_shape, (
                f"Invalid vertex textures shape {textures.shape}."
            )

        if intrinsics is not None:
            assert intrinsics.shape == (batch, 3, 3), (
                f"Invalid intrinsics shape {intrinsics.shape}."
            )

        if ortho_params is not None:
            assert len(ortho_params) == 2, (
                f"Invalid ortho_params length {len(ortho_params)}."
            )
            scale, translation = ortho_params
            assert scale.shape == (batch, 1), f"Invalid scale shape {scale.shape}."
            assert translation.shape == (batch, 2), (
                f"Invalid translation shape {translation.shape}."
            )

    # ----------------
    def to(self, device: torch.device | str | None = None) -> "Pytorch3DRenderer":
        """Move all renderer modules and buffers to the specified device.

        Extended from TensorProperties to handle renderer-specific device placement.
        Automatically moves rasterizer, shader, material, light, and camera modules.

        Parameters
        ----------
        device : Union[torch.device, str, None], optional
            Target device. If None, defaults to cuda:0 if available, else cpu.
            Default: None.

        Returns
        -------
        Pytorch3DRenderer
            Self reference for method chaining.

        Raises
        ------
        UserWarning
            If device is not specified and defaulting to cuda:0.

        See Also
        --------
        TensorProperties.to : Parent class device transfer method.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            warnings.warn(
                "No device specified, using default device cuda:0.", UserWarning
            )

        # TensorProperties handles all registered buffers and modules automatically
        super().to(device)

        return self

    # ----------------
    @property
    def _device(self) -> torch.device:
        """Return device of render_size buffer for module device tracking."""
        return self.render_size.device
