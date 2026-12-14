"""Reconstruct source scenes and query their triangle surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
import trimesh
from numpy.typing import NDArray

from .proximity_field import ProximityField, TriangleSurface, combine_surface_fields

__all__ = [
    "Mesh",
    "ObjectMesh",
    "ProximityQueries",
    "Scene",
    "SceneReader",
    "verify_shared_scene",
    "verify_triangle_distances",
]

_GEOMETRY_TOLERANCE_M = 0.0001
_AUDIT_VERTEX_BATCH_SIZE = 16


@dataclass(frozen=True)
class Mesh:
    """Vertices in metres, with original triangle indexing."""

    vertices_m: NDArray[np.float32]
    faces: NDArray[np.int64] | NDArray[np.int32]


@dataclass(frozen=True)
class ObjectMesh:
    """A rigid canonical object or a freshly posed camera-space object."""

    mesh: Mesh
    object_to_camera: NDArray[np.float32] | None = None
    asset_id: int | None = None

    def vertices_camera_m(self) -> NDArray[np.float32]:
        """Pose canonical vertices when a transform is supplied."""
        if self.object_to_camera is None:
            return self.mesh.vertices_m
        pose = self.object_to_camera
        return self.mesh.vertices_m @ pose[:3, :3].T + pose[:3, 3]


@dataclass(frozen=True)
class Scene:
    """Both relations in one native camera frame."""

    camera_to_world: NDArray[np.float32]
    hands: tuple[Mesh | None, ...]
    objects: tuple[ObjectMesh, ...] = ()
    missing_object_reason: str | None = None


class SceneReader(Protocol):
    """Dataset adapter that reconstructs the hands required at a physical frame."""

    def read(self, image_index: int, hands_needed: NDArray[np.bool_]) -> Scene: ...

    def close(self) -> None: ...


class ProximityQueries:
    """Reuse rigid YCB surfaces across frames without caching articulated poses."""

    def __init__(self) -> None:
        self._rigid_surfaces: dict[int, TriangleSurface] = {}

    def compute(
        self, scene: Scene, paired: bool
    ) -> tuple[list[ProximityField | None], list[ProximityField | None]]:
        """Compute independent hand–object and hand–hand fields for each source slot."""
        object_surfaces = []
        for obj in scene.objects:
            if obj.asset_id is None:
                surface = TriangleSurface(
                    obj.mesh.vertices_m, obj.mesh.faces, threads=1
                )
            else:
                surface = self._rigid_surfaces.get(obj.asset_id)
                if surface is None:
                    surface = TriangleSurface(
                        obj.mesh.vertices_m, obj.mesh.faces, threads=1
                    )
                    self._rigid_surfaces[obj.asset_id] = surface
            object_surfaces.append((obj, surface))

        hand_to_object = []
        hand_to_hand = []
        for slot, hand in enumerate(scene.hands):
            if hand is None:
                hand_to_object.append(None)
                hand_to_hand.append(None)
                continue
            points_camera_m = hand.vertices_m
            object_fields = []
            for obj, surface in object_surfaces:
                pose = obj.object_to_camera
                points_m = (
                    points_camera_m
                    if pose is None
                    else np.asarray(
                        (points_camera_m - pose[:3, 3]) @ pose[:3, :3],
                        dtype=np.float32,
                    )
                )
                object_fields.append(surface.query(points_m))
            hand_to_object.append(combine_surface_fields(object_fields))
            other = scene.hands[1 - slot] if paired else None
            hand_to_hand.append(
                TriangleSurface(other.vertices_m, other.faces, threads=1).query(
                    points_camera_m
                )
                if other is not None
                else None
            )
        return hand_to_object, hand_to_hand


def verify_shared_scene(
    reference: Scene,
    candidate: Scene,
    reference_fields: tuple[
        list[ProximityField | None], list[ProximityField | None]
    ],
    candidate_fields: tuple[
        list[ProximityField | None], list[ProximityField | None]
    ],
    context: str,
) -> None:
    """Require sampled views to agree on geometry, distance, and reliable signs."""
    reference_camera_to_world = reference.camera_to_world.astype(np.float64)
    candidate_camera_to_world = candidate.camera_to_world.astype(np.float64)
    reference_surfaces = [
        (mesh.vertices_m, mesh.faces) for mesh in reference.hands if mesh is not None
    ]
    reference_surfaces.extend(
        (obj.vertices_camera_m(), obj.mesh.faces) for obj in reference.objects
    )
    reference_surfaces = [
        (
            vertices @ reference_camera_to_world[:3, :3].T
            + reference_camera_to_world[:3, 3],
            faces,
        )
        for vertices, faces in reference_surfaces
    ]
    candidate_surfaces = [
        (mesh.vertices_m, mesh.faces) for mesh in candidate.hands if mesh is not None
    ]
    candidate_surfaces.extend(
        (obj.vertices_camera_m(), obj.mesh.faces) for obj in candidate.objects
    )
    candidate_surfaces = [
        (
            vertices @ candidate_camera_to_world[:3, :3].T
            + candidate_camera_to_world[:3, 3],
            faces,
        )
        for vertices, faces in candidate_surfaces
    ]

    if len(reference_surfaces) != len(candidate_surfaces):
        raise ValueError(f"{context}: shared views have different surfaces")
    for (ref_vertices, ref_faces), (vertices, faces) in zip(
        reference_surfaces, candidate_surfaces, strict=True
    ):
        if ref_vertices.shape != vertices.shape or not np.array_equal(
            ref_faces, faces
        ):
            raise ValueError(f"{context}: shared views have different mesh topology")
        # A template can contain unreferenced vertices outside its actual surface.
        used = np.unique(faces)
        error = np.linalg.norm(ref_vertices[used] - vertices[used], axis=1).max()
        if not error <= _GEOMETRY_TOLERANCE_M:
            raise ValueError(
                f"{context}: cross-view geometry differs by {error * 1000:.4g} mm"
            )

    for ref_relation, relation in zip(
        reference_fields, candidate_fields, strict=True
    ):
        for ref, field in zip(ref_relation, relation, strict=True):
            if ref is None or field is None:
                if ref is not field:
                    raise ValueError(
                        f"{context}: shared views disagree on target availability"
                    )
                continue
            if ref.sign_complete != field.sign_complete:
                raise ValueError(
                    f"{context}: shared views disagree on sign coverage"
                )
            ref_m, candidate_m = ref.distance_m, field.distance_m
            error = np.max(np.abs(np.abs(ref_m) - np.abs(candidate_m)))
            if not error <= _GEOMETRY_TOLERANCE_M:
                raise ValueError(
                    f"{context}: cross-view distance differs by {error * 1000:.4g} mm"
                )
            far = np.minimum(np.abs(ref_m), np.abs(candidate_m)) > (
                _GEOMETRY_TOLERANCE_M
            )
            if np.any(far & ((ref_m < 0) != (candidate_m < 0))):
                raise ValueError(
                    f"{context}: shared views disagree on signs away from the surface"
                )


def verify_triangle_distances(
    scene: Scene,
    fields: tuple[list[ProximityField | None], list[ProximityField | None]],
    context: str,
) -> None:
    """Independently check untruncated magnitudes against Trimesh."""
    targets = [
        Mesh(obj.vertices_camera_m(), obj.mesh.faces) for obj in scene.objects
    ]
    for relation, hand_fields in enumerate(fields):
        for slot, field in enumerate(hand_fields):
            if field is None:
                continue
            hand = cast(Mesh, scene.hands[slot])
            surfaces = (
                targets if relation == 0 else [cast(Mesh, scene.hands[1 - slot])]
            )
            nearest_m = np.full(len(hand.vertices_m), np.inf)
            for mesh in surfaces:
                target = trimesh.Trimesh(mesh.vertices_m, mesh.faces, process=False)
                # Distant points can each yield a large candidate triangle list.
                for start in range(0, len(nearest_m), _AUDIT_VERTEX_BATCH_SIZE):
                    batch = slice(start, start + _AUDIT_VERTEX_BATCH_SIZE)
                    _, distances_m, _ = trimesh.proximity.closest_point(
                        target, hand.vertices_m[batch]
                    )
                    np.minimum(nearest_m[batch], distances_m, out=nearest_m[batch])
            error = np.max(np.abs(nearest_m - np.abs(field.distance_m)))
            if not error <= _GEOMETRY_TOLERANCE_M:
                raise ValueError(
                    f"{context}: Trimesh distance differs by {error * 1000:.4g} mm"
                )
