"""Independent NIMBLE PCA texture generation and skin UV loading."""

import pickle
from pathlib import Path

import torch
from torch import Tensor

__all__ = ["NimbleTextureGenerator", "load_skin_uv"]


class NimbleTextureGenerator(torch.nn.Module):
    """NIMBLE PCA model generating hand-skin texture maps.

    Loads the diffuse / specular / normal PCA bases from the NIMBLE texture
    dictionary and reconstructs ``1024×1024`` maps from a texture code.  This
    model comes from `NIMBLE <https://github.com/reyuwei/NIMBLE_model>`_;
    maps are stored BGR and returned with channels flipped to RGB.

    Parameters
    ----------
    texture_dict_path : str or Path
        Path to ``NIMBLE_TEXTURE.pkl``.
    texture_ncomps : int
        Number of PCA components used per map; at most 10.

    Raises
    ------
    ValueError
        If ``texture_ncomps`` exceeds 10.

    Examples
    --------
    >>> generator = NimbleTextureGenerator(str(PATH_MNG.nimble_model_dir / "NIMBLE_TEXTURE.pkl"))
    >>> diffuse, specular, normal = generator(alpha)  # alpha (B, 10)
    """

    # Type annotations for registered buffers
    diffuse_basis: Tensor
    diffuse_mean: Tensor
    diffuse_std: Tensor
    specular_basis: Tensor
    specular_mean: Tensor
    specular_std: Tensor
    normal_basis: Tensor
    normal_mean: Tensor
    normal_std: Tensor

    def __init__(
        self, texture_dict_path: str | Path, texture_ncomps: int = 10
    ) -> None:
        super().__init__()

        if texture_ncomps > 10:
            raise ValueError(f"texture_ncomps ({texture_ncomps}) cannot exceed 10")
        self.texture_ncomps = texture_ncomps

        with open(texture_dict_path, "rb") as f:
            texture_dict = pickle.load(f)

        # NIMBLE stores each (H, W, C, N) basis flattened to (H*W*C, N) rows.
        image_size = 1024
        for channel, prefix in (
            ("diffuse", "diffuse"),
            ("spec", "specular"),
            ("normal", "normal"),
        ):
            basis = torch.from_numpy(texture_dict[channel]["basis"]).float()
            mean = torch.from_numpy(texture_dict[channel]["mean"]).float()
            std = torch.from_numpy(texture_dict[channel]["std"]).float()
            self.register_buffer(
                f"{prefix}_basis", basis.reshape(image_size, image_size, 3, 10)
            )
            self.register_buffer(
                f"{prefix}_mean", mean.reshape(image_size, image_size, 3, 1)
            )
            self.register_buffer(f"{prefix}_std", std.reshape(10))

    def forward(self, alpha: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Reconstruct diffuse, specular and normal maps from texture codes.

        Parameters
        ----------
        alpha : Tensor
            Texture PCA codes. Shape ``(B, texture_ncomps)``.

        Returns
        -------
        tuple of Tensor
            Diffuse, specular and normal maps in RGB channel order, each of
            shape ``(B, 1024, 1024, 3)`` with values clamped to ``[0, 1]``.
        """
        alpha = alpha.to(
            device=self.diffuse_basis.device, dtype=self.diffuse_basis.dtype
        )

        maps = []
        for prefix in ("diffuse", "specular", "normal"):
            basis: Tensor = getattr(self, f"{prefix}_basis")
            mean: Tensor = getattr(self, f"{prefix}_mean")
            std: Tensor = getattr(self, f"{prefix}_std")
            scaled_alpha = alpha * std[: self.texture_ncomps]
            texture = torch.einsum(
                "bn,hwcn->bhwc", scaled_alpha, basis[..., : self.texture_ncomps]
            )
            texture = texture + mean.reshape(1, *mean.shape[:3])
            maps.append(texture.clamp(0.0, 1.0).flip(-1))

        return maps[0], maps[1], maps[2]


def load_skin_uv(model_path: str | Path) -> tuple[Tensor, Tensor]:
    """Load the NIMBLE skin UV atlas independently of geometry and textures.

    Parameters
    ----------
    model_path : str or Path
        Directory containing ``NIMBLE_SKIN_UV.pkl``.

    Returns
    -------
    verts_uv : Tensor
        CPU float32 UV coordinates. Shape: (5330, 2).
    faces_uv : Tensor
        CPU int64 UV indices in skin-face order. Shape: (9984, 3).
    """
    with (Path(model_path) / "NIMBLE_SKIN_UV.pkl").open("rb") as stream:
        atlas = pickle.load(stream)
    return torch.from_numpy(atlas["verts_uv"]), torch.from_numpy(atlas["faces_uv"])
