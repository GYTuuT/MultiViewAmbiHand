"""Derive OakInk2 image support and object geometry from native truth."""

from ..H2O3D.frame_ops import (
    compute_joint_validity,
    project_camera_points,
    transform_object_vertices,
)

__all__ = [
    "compute_joint_validity",
    "project_camera_points",
    "transform_object_vertices",
]
