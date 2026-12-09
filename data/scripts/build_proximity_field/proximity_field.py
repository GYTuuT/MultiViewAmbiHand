"""Compute metric proximity fields on original triangle surfaces."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import open3d as o3d
import torch
from numpy.typing import NDArray

from common.kinematics.mano.layers import RotVectorManolayer

__all__ = [
    "ProximityField",
    "TriangleSurface",
    "combine_surface_fields",
    "decode_mano_mesh",
]


@dataclass(frozen=True)
class ProximityField:
    """Distances in metres with negative values at points known to be inside.

    `sign_complete` indicates whether every target supports inside queries.
    A nonnegative value may have unknown sign when this flag is false.
    """

    distance_m: NDArray[np.float32]
    sign_complete: bool


def decode_mano_mesh(
    layer: RotVectorManolayer,
    pose: NDArray[np.float32],
    shape: NDArray[np.float32],
    root_translation_m: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Decode the 778 original MANO vertices and faces in the root translation frame."""
    pose_tensor = torch.as_tensor(pose).reshape(1, 16, 3)
    vertices, _ = layer(
        pose_tensor[:, :1],
        pose_tensor[:, 1:],
        torch.as_tensor(shape)[None],
        torch.as_tensor(root_translation_m)[None],
    )
    return vertices[0].numpy(), layer.faces.numpy()


class TriangleSurface:
    """Cache nearest-point and inside queries for one mesh in a metric frame."""

    def __init__(
        self,
        vertices_m: NDArray[np.float32],
        faces: NDArray[np.integer],
        *,
        threads: int,
    ) -> None:
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices_m.astype(np.float64)),
            o3d.utility.Vector3iVector(faces.astype(np.int32)),
        )
        # Open3D's watertight predicate includes a self-intersection check.
        self._sign_complete: bool = mesh.is_watertight()
        self._threads = threads
        self._scene = o3d.t.geometry.RaycastingScene(nthreads=threads)
        self._scene.add_triangles(
            o3d.core.Tensor(vertices_m, dtype=o3d.core.Dtype.Float32),
            o3d.core.Tensor(faces, dtype=o3d.core.Dtype.UInt32),
        )

    def query(self, points_m: NDArray[np.float32]) -> ProximityField:
        """Return one distance per point in the mesh's coordinate frame."""
        points = o3d.core.Tensor(points_m, dtype=o3d.core.Dtype.Float32)
        distance_m = self._scene.compute_distance(
            points, nthreads=self._threads
        ).numpy()
        if self._sign_complete:
            inside = self._scene.compute_occupancy(
                points, nthreads=self._threads, nsamples=7
            ).numpy()
            distance_m[inside != 0] *= -1
        return ProximityField(distance_m, self._sign_complete)


def combine_surface_fields(
    fields: Iterable[ProximityField],
) -> ProximityField | None:
    """Use the nearest surface magnitude and inside status of any target.

    Each field is evaluated on the same source points in target-local frames.
    An empty target set has no distance field.
    """
    fields = tuple(fields)
    if not fields:
        return None
    distances_m = np.stack([field.distance_m for field in fields])
    nearest_m = np.min(np.abs(distances_m), axis=0)
    nearest_m[np.any(distances_m < 0, axis=0)] *= -1
    return ProximityField(nearest_m, all(field.sign_complete for field in fields))
