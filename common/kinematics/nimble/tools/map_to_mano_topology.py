"""Map NIMBLE skin vertices to MANO surface topology by barycentric sampling."""

import pickle
from pathlib import Path

import torch
from torch import Tensor, nn

__all__ = ["NimbleToManoTopology"]


class NimbleToManoTopology(nn.Module):
    """Sample MANO's 778 vertices using the official NIMBLE correspondence.

    The 20 correspondence sets are interpolated independently and averaged.
    This maps geometry without converting pose/shape parameters or joint
    definitions. Units and coordinate frames are preserved.

    Parameters
    ----------
    model_path : str or Path
        Directory containing ``NIMBLE_MANO_VREG.pkl``.
    """

    vertex_indices: Tensor
    barycentric_weights: Tensor

    def __init__(self, model_path: str | Path) -> None:
        super().__init__()
        with (Path(model_path) / "NIMBLE_MANO_VREG.pkl").open("rb") as stream:
            mapping = pickle.load(stream)
        self.register_buffer(
            "vertex_indices", torch.from_numpy(mapping["vertex_indices"])
        )
        self.register_buffer(
            "barycentric_weights", torch.from_numpy(mapping["barycentric_weights"])
        )

    def forward(self, skin_vertices: Tensor) -> Tensor:
        """Interpolate a MANO-topology surface from all NIMBLE skin nodes.

        Parameters
        ----------
        skin_vertices : Tensor
            Native skin node order. Shape: (B, 5990, 3). Must share the mapping
            buffers' device; interpolation preserves input dtype and gradients.

        Returns
        -------
        Tensor
            MANO-topology vertices in the input frame/units. Shape: (B, 778, 3).
        """
        triangles = skin_vertices[:, self.vertex_indices]
        weights = self.barycentric_weights.to(dtype=skin_vertices.dtype)
        return (triangles * weights[None, ..., None]).sum(-2).mean(1)
