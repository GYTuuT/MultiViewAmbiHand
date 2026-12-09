"""Project and reconstruct MANO finger poses in the learned PCA bases."""

import os.path as osp
import pickle

import torch
from torch import Tensor

__all__ = ["ManoPcaLayer"]


class ManoPcaLayer(torch.nn.Module):
    """PCA compression / reconstruction for MANO 45D finger pose vectors.

    Provides bidirectional mapping between full 45D rotation vectors
    (15 finger joints × 3, excluding the root joint) and truncated PCA
    coefficient vectors.

    Parameters
    ----------
    model_path : str
        Directory containing ``MANO_RIGHT.pkl`` and ``MANO_LEFT.pkl``.

    Raises
    ------
    FileNotFoundError
        If either MANO ``.pkl`` file is missing.

    Attributes
    ----------
    r_pca_mat : Tensor
        Right-hand PCA components. Shape ``(45, 45)``.
    l_pca_mat : Tensor
        Left-hand PCA components. Shape ``(45, 45)``.

    Examples
    --------
    >>> pca = ManoPcaLayer(model_path='checkpoints/mano_models/')
    >>> coeffs = pca.rotvec2pca(rotvec_45d, 'right', n_components=6)
    >>> recon = pca.pca2rotvec(coeffs, 'right')
    """

    r_pca_mat: Tensor
    l_pca_mat: Tensor
    r_pca_mat_proj: Tensor
    l_pca_mat_proj: Tensor

    def __init__(self, model_path: str = "mano", **kwargs) -> None:
        """Load PCA components from both MANO ``.pkl`` files.

        Raises
        ------
        FileNotFoundError
            If ``MANO_RIGHT.pkl`` or ``MANO_LEFT.pkl`` is missing.
        """
        super().__init__()

        right_model_path = osp.join(model_path, "MANO_RIGHT.pkl")
        left_model_path = osp.join(model_path, "MANO_LEFT.pkl")

        if not osp.exists(right_model_path) or not osp.exists(left_model_path):
            raise FileNotFoundError(f"MANO model files not found in: {model_path}")

        with open(right_model_path, "rb") as f:
            r_model = pickle.load(f)
        with open(left_model_path, "rb") as f:
            l_model = pickle.load(f)

        r_pca_components = r_model["hands_pca_components"].float()
        l_pca_components = l_model["hands_pca_components"].float()

        self.register_buffer("r_pca_mat", r_pca_components)
        self.register_buffer("l_pca_mat", l_pca_components)
        self.register_buffer("r_pca_mat_proj", r_pca_components.inverse())
        self.register_buffer("l_pca_mat_proj", l_pca_components.inverse())

    def rotvec2pca(
        self, rotation_vector: Tensor, hand_type: str, n_components: int
    ) -> Tensor:
        """Project 45D rotation vectors to truncated PCA coefficients.

        Parameters
        ----------
        rotation_vector : Tensor
            Full finger rotation vectors. Shape ``(N, 45)``.
        hand_type : str
            ``'right'`` or ``'left'``.
        n_components : int
            Number of PCA components to keep (1–45).

        Returns
        -------
        Tensor
            Truncated PCA coefficients. Shape ``(N, n_components)``.

        Raises
        ------
        ValueError
            If ``n_components`` exceeds 45, ``hand_type`` is invalid, or the
            input does not have 45 features.
        """
        if n_components > 45:
            raise ValueError(f"n_components ({n_components}) cannot exceed 45")
        if hand_type not in ["right", "left"]:
            raise ValueError(f"Invalid hand_type: {hand_type}")
        if rotation_vector.shape[1] != 45:
            raise ValueError(
                f"Expected rotation_vector shape [N, 45], got {rotation_vector.shape}"
            )

        pca_proj_matrix = (
            self.r_pca_mat_proj[:, :n_components]
            if hand_type == "right"
            else self.l_pca_mat_proj[:, :n_components]
        )

        return torch.matmul(rotation_vector, pca_proj_matrix)

    def pca2rotvec(self, pca_coefficients: Tensor, hand_type: str) -> Tensor:
        """Reconstruct 45D rotation vectors from PCA coefficients.

        Parameters
        ----------
        pca_coefficients : Tensor
            Truncated PCA coefficients. Shape ``(N, n_components)`` where
            ``1 ≤ n_components ≤ 45``.
        hand_type : str
            ``'right'`` or ``'left'``.

        Returns
        -------
        Tensor
            Reconstructed rotation vectors. Shape ``(N, 45)``.

        Raises
        ------
        ValueError
            If ``n_components`` exceeds 45 or ``hand_type`` is invalid.
        """
        if hand_type not in ["right", "left"]:
            raise ValueError(f"Invalid hand_type: {hand_type}")

        n_components = pca_coefficients.shape[1]
        if n_components > 45:
            raise ValueError(f"n_components ({n_components}) cannot exceed 45")

        pca_matrix = (
            self.r_pca_mat[:n_components, :]
            if hand_type == "right"
            else self.l_pca_mat[:n_components, :]
        )

        return torch.matmul(pca_coefficients, pca_matrix)
