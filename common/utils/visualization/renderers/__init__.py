"""Mesh renderers for GPU, Open3D offscreen, and software visualization."""

from .mitsuba_renderer import MitsubaMeshInput, MitsubaRenderer
from .open3d_renderer import Open3DMeshInput, Open3DRenderer
from .p3d_renderer import (
    DEFAULT_MATERIAL,
    DEFAULT_POINT_LIGHTS,
    Pytorch3DRenderer,
    normalize_points_to_ndc,
)

__all__ = [
    # PyTorch3D GPU renderer
    "Pytorch3DRenderer",
    "normalize_points_to_ndc",
    "DEFAULT_MATERIAL",
    "DEFAULT_POINT_LIGHTS",
    # Open3D multi-object offscreen renderer
    "Open3DMeshInput",
    "Open3DRenderer",
    # Mitsuba multi-object CPU renderer
    "MitsubaMeshInput",
    "MitsubaRenderer",
]
