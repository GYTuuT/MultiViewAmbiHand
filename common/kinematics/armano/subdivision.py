"""Edge-midpoint subdivision for the ARMANO mesh and UV atlas."""

from typing import cast

import torch
from pytorch3d.ops import taubin_smoothing
from pytorch3d.structures import Meshes
from torch import Tensor

__all__ = ["subdivide_mesh", "subdivide_uv"]


def subdivide_mesh(
    vertices: Tensor,
    faces: Tensor,
    shapedirs: Tensor,
    posedirs: Tensor,
    lbs_weights: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return the subdivided template, faces, shape and pose bases, and weights.

    Edge-midpoint interpolation keeps all vertex-indexed buffers aligned.
    Taubin smoothing applies to the template positions.
    """
    n_old_verts = vertices.shape[0]
    edges, midpoint_idx = _edge_midpoint_map(faces, n_old_verts)

    new_verts = vertices[edges].mean(dim=1)
    new_shapedirs = shapedirs[edges].mean(dim=1)

    n_pose_basis = posedirs.shape[0]
    vertex_posedirs = posedirs.T.reshape(n_old_verts, 3, n_pose_basis)
    new_posedirs = vertex_posedirs[edges].mean(dim=1)

    new_lbs_weights = lbs_weights[edges].mean(dim=1)
    new_faces = _split_faces(faces, midpoint_idx)
    smoothed_mesh = taubin_smoothing(
        Meshes([torch.cat([vertices, new_verts], dim=0)], [new_faces])
    )
    # The packed accessors materialize tensors from the smoothed mesh.
    return (
        cast(Tensor, smoothed_mesh.verts_packed()),
        cast(Tensor, smoothed_mesh.faces_packed()),
        torch.cat([shapedirs, new_shapedirs], dim=0),
        torch.cat([vertex_posedirs, new_posedirs], dim=0)
        .reshape(-1, n_pose_basis)
        .T.contiguous(),
        torch.cat([lbs_weights, new_lbs_weights], dim=0),
    )


def subdivide_uv(vertices_uv: Tensor, faces_uv: Tensor) -> tuple[Tensor, Tensor]:
    """Return the UV vertices and faces in matching child triangle order."""
    edges_uv, midpoint_idx = _edge_midpoint_map(faces_uv, vertices_uv.shape[0])
    new_verts_uv = vertices_uv[edges_uv].mean(dim=1)
    return (
        torch.cat([vertices_uv, new_verts_uv], dim=0),
        _split_faces(faces_uv, midpoint_idx),
    )


def _split_faces(faces: Tensor, midpoint_idx: Tensor) -> Tensor:
    """Emit the three corner triangles and the center in the original winding."""
    return torch.stack(
        (
            torch.stack(
                [midpoint_idx[:, 2], faces[:, 0], midpoint_idx[:, 0]], dim=-1
            ),
            torch.stack(
                [midpoint_idx[:, 0], faces[:, 1], midpoint_idx[:, 1]], dim=-1
            ),
            torch.stack(
                [midpoint_idx[:, 1], faces[:, 2], midpoint_idx[:, 2]], dim=-1
            ),
            midpoint_idx,
        ),
        dim=-2,
    ).reshape(-1, 3)


def _edge_midpoint_map(faces: Tensor, n_old_verts: int) -> tuple[Tensor, Tensor]:
    """Return unique sorted edges and per-face midpoint indices.

    New midpoint vertices are appended after the existing vertices in
    unique-edge lexicographic order.

    Returns
    -------
    edges : Tensor
        Unique undirected edges as sorted vertex-index pairs. Shape: (E, 2).
    midpoint_idx : Tensor
        Midpoint vertex indices along the (v0, v1), (v1, v2), and (v2, v0)
        edges of each face. Shape: (F, 3).
    """
    face_edges = (
        torch.stack(
            [
                torch.stack([faces[..., 0], faces[..., 1]], dim=-1),
                torch.stack([faces[..., 1], faces[..., 2]], dim=-1),
                torch.stack([faces[..., 2], faces[..., 0]], dim=-1),
            ],
            dim=-2,
        )
        .reshape(-1, 2)
        .sort(dim=-1)
        .values
    )
    edges = torch.unique(face_edges, dim=0)

    # Each sorted pair has a unique key. Lexicographic order keeps the keys
    # ascending for searchsorted.
    edge_keys = edges[:, 0] * n_old_verts + edges[:, 1]
    face_edge_keys = face_edges[:, 0] * n_old_verts + face_edges[:, 1]
    midpoint_idx = (
        torch.searchsorted(edge_keys, face_edge_keys).reshape(-1, 3) + n_old_verts
    )
    return edges, midpoint_idx
