"""Explicit, non-differentiable skin/muscle collision correction for NIMBLE."""

import pickle
from pathlib import Path

import numpy as np
import torch
import trimesh
from torch import Tensor, nn

__all__ = ["SkinMuscleCollisionCorrector"]


class SkinMuscleCollisionCorrector(nn.Module):
    """Move penetrating skin nodes outside the muscle surface.

    CPU trimesh containment and ray queries determine the correction. Nearby
    skin nodes receive the upstream geodesic-weighted displacement. This is an
    inference/export postprocess, with no gradients or mutation of input tensors.
    It addresses skin/muscle penetration, not general self or object collision.

    Parameters
    ----------
    model_path : str or Path
        Directory containing ``NIMBLE_COLLISION.pkl``. Distances are in metres.

    Notes
    -----
    Requires trimesh's ray/containment dependencies (``rtree`` for its default
    triangle backend). Outputs follow the input dtype and device. Large or
    grazing intersections can remain after this single correction pass.
    """

    skin_faces: Tensor
    muscle_faces: Tensor
    skin_surface_mask: Tensor
    node_weights: Tensor

    def __init__(self, model_path: str | Path) -> None:
        super().__init__()
        with (Path(model_path) / "NIMBLE_COLLISION.pkl").open("rb") as stream:
            data = pickle.load(stream)
        distances = torch.from_numpy(data["geodesic_distances"])
        # Preserve the upstream distance cutoff and L2 normalization.
        distances = distances.masked_fill(
            (distances == 0) | (distances > 0.030), torch.inf
        )
        weights = torch.exp(-distances / 0.050)
        weights = weights / (weights.norm(dim=1, keepdim=True) + 1e-6)
        self.register_buffer("node_weights", weights.float())
        for name in ("skin_faces", "muscle_faces", "skin_surface_mask"):
            self.register_buffer(name, torch.from_numpy(data[name]))

    @torch.no_grad()
    def forward(self, skin_vertices: Tensor, muscle_vertices: Tensor) -> Tensor:
        """Return corrected skin vertices without modifying the supplied meshes.

        Parameters
        ----------
        skin_vertices : Tensor
            Complete skin nodes in metres. Shape: (B, 5990, 3), or the node
            count of a supplied collision asset.
        muscle_vertices : Tensor
            Muscle nodes in the same frame and metres. Shape: (B, 5635, 3).
            The muscle surface is expected to be watertight with outward faces.

        Returns
        -------
        Tensor
            Detached corrected skin, preserving input shape, dtype, and device.
        """
        # PyTorch3D is needed only by this postprocess for skin vertex normals.
        from pytorch3d.structures import Meshes

        faces = self.skin_faces.to(skin_vertices.device)
        meshes = Meshes(
            skin_vertices, faces.unsqueeze(0).expand(skin_vertices.shape[0], -1, -1)
        )
        normals = meshes.verts_normals_padded()
        result = skin_vertices.detach().clone()
        surface_mask = self.skin_surface_mask.to(skin_vertices.device)
        weights = self.node_weights.to(skin_vertices)
        muscle_faces = self.muscle_faces.cpu().numpy()
        for batch in range(skin_vertices.shape[0]):
            muscle_mesh = trimesh.Trimesh(
                muscle_vertices[batch].detach().cpu().numpy(),
                muscle_faces,
                process=False,
            )
            inside = muscle_mesh.contains(
                skin_vertices[batch].detach().cpu().numpy()
            )
            selected = surface_mask & torch.from_numpy(inside).to(
                surface_mask.device
            )
            inside_vertices = skin_vertices[batch, selected]
            if inside_vertices.shape[0] == 0:
                continue
            inside_normals = normals[batch, selected]
            locations, ray_indices, _ = muscle_mesh.ray.intersects_location(
                inside_vertices.cpu().numpy(),
                inside_normals.cpu().numpy(),
                multiple_hits=False,
            )
            # No intersections produce an empty update; no synthetic targets.
            offsets = torch.zeros_like(inside_vertices)
            indices = torch.as_tensor(
                np.asarray(ray_indices),
                device=skin_vertices.device,
                dtype=torch.long,
            )
            targets = torch.as_tensor(
                np.asarray(locations).reshape(-1, 3),
                device=skin_vertices.device,
                dtype=skin_vertices.dtype,
            )
            offsets[indices] = (
                targets + 0.002 * inside_normals[indices] - inside_vertices[indices]
            )
            displacements = torch.zeros_like(skin_vertices[batch])
            displacements[selected] = offsets
            result[batch] += 0.7 * displacements + 0.3 * (weights @ displacements)
        return result
