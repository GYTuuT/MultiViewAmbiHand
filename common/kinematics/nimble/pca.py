"""Reconstruct NIMBLE finger rotations from normalized pose coefficients."""

import pickle
from pathlib import Path

import torch
from torch import Tensor, nn

__all__ = ["NimblePcaLayer"]


class NimblePcaLayer(nn.Module):
    """Decode normalized NIMBLE pose PCA codes to 19 non-root axis angles.

    Coefficient de-normalization precedes basis projection and addition of the
    learned axis-angle mean. Root orientation remains a separate layer input.

    Parameters
    ----------
    model_path : str or Path
        Directory containing ``NIMBLE_GEOMETRY.pkl``.
    pose_ncomps : int, default=30
        Number of pose components, from 1 through 57.
    """

    pose_basis: Tensor
    pose_mean: Tensor
    pose_coeff_mean: Tensor
    pose_coeff_std: Tensor

    def __init__(self, model_path: str | Path, pose_ncomps: int = 30) -> None:
        super().__init__()
        with (Path(model_path) / "NIMBLE_GEOMETRY.pkl").open("rb") as stream:
            model = pickle.load(stream)
        if not 1 <= pose_ncomps <= model["pose_basis"].shape[0]:
            raise ValueError(f"Unsupported pose_ncomps: {pose_ncomps}")
        self.pose_ncomps = pose_ncomps
        for name in ("pose_basis", "pose_mean", "pose_coeff_mean", "pose_coeff_std"):
            self.register_buffer(name, torch.from_numpy(model[name]))

    def forward(self, pose_code: Tensor) -> Tensor:
        """Reconstruct native non-root axis angles in radians.

        Parameters
        ----------
        pose_code : Tensor
            Normalized pose coefficients. Shape: (B, pose_ncomps).

        Returns
        -------
        Tensor
            Parent-relative axis angles. Shape: (B, 19, 3). Dtype and device
            follow the module buffers; gradients reach the input coefficients.
        """
        pose_code = pose_code.to(self.pose_basis)
        if pose_code.shape[-1] != self.pose_ncomps:
            raise ValueError(
                f"Expected {self.pose_ncomps} pose coefficients, "
                f"got {pose_code.shape[-1]}"
            )
        coefficients = (
            pose_code * self.pose_coeff_std[: self.pose_ncomps]
            + self.pose_coeff_mean[: self.pose_ncomps]
        )
        return (
            coefficients @ self.pose_basis[: self.pose_ncomps] + self.pose_mean
        ).reshape(-1, 19, 3)
