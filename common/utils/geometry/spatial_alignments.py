"""Similarity alignment of batched point sets."""

from typing import Any

import numpy as np
import torch


# --------------------------
def apply_procrustes_alignment(
    src: np.ndarray | torch.Tensor,
    tgt: np.ndarray | torch.Tensor,
    exclude_R: bool = False,
) -> tuple[Any, tuple]:
    """Align source points to target via Procrustes analysis.

    Computes optimal rigid-body transform (R, s, t) minimizing
    ||tgt - (src @ R * s + t)|| via SVD. Supports both NumPy arrays
    and PyTorch tensors. The tensor branch runs with autocast disabled,
    so an ambient mixed-precision context cannot downgrade the
    decomposition below the caller-supplied dtype.

    Parameters
    ----------
    src : Union[np.ndarray, torch.Tensor]
        Source point set. Shape: (B, N, P), where P is 2 or 3 for
        spatial coordinates.
    tgt : Union[np.ndarray, torch.Tensor]
        Target point set. Shape: (B, N, P). Must match src shape and type.
    exclude_R : bool, optional
        Skip rotation and only compute scale + translation. Default: False.

    Returns
    -------
    src_aligned : Union[np.ndarray, torch.Tensor]
        Aligned source points, same type as input. Shape: (B, N, P).
    transforms : tuple
        (R, scale, translation) where R has shape (B, P, P) or None if
        exclude_R is True, scale has shape (B, 1), and translation has
        shape (B, P). Formula: src_aligned = scale * src @ R + translation.

    Raises
    ------
    AssertionError
        If src and tgt differ in type, or if their shapes do not match.
    """
    is_tensor = isinstance(src, torch.Tensor)

    if is_tensor:
        assert isinstance(tgt, torch.Tensor), "Both inputs must be of the same type"

        assert src.shape == tgt.shape
        with torch.autocast(device_type=src.device.type, enabled=False):
            muX = torch.mean(tgt, dim=1, keepdim=True)
            muY = torch.mean(src, dim=1, keepdim=True)

            X0 = tgt - muX
            Y0 = src - muY
            normX = torch.sqrt(torch.sum(X0**2, dim=(1, 2), keepdim=True) + 1e-8)
            normY = torch.sqrt(torch.sum(Y0**2, dim=(1, 2), keepdim=True) + 1e-8)

            X0 /= normX
            Y0 /= normY

            H = torch.matmul(
                X0.transpose(1, 2), Y0
            )  # (B, P, N) @ (B, N, P) -> (B, P, P)
            U, s, Vt = torch.linalg.svd(H)
            V = Vt.transpose(1, 2)
            R = torch.matmul(V, U.transpose(1, 2))

            # Correct reflections to ensure proper rotation (det = +1)
            sign_detR = torch.sign(torch.linalg.det(R).unsqueeze(1))
            V[:, :, -1] *= sign_detR
            s[:, -1] *= sign_detR.flatten()
            R = torch.matmul(V, U.transpose(1, 2))

            tr = torch.sum(s, dim=1, keepdim=True).unsqueeze(2)  # (B, K) -> (B, 1, 1)

            a = tr * normX / normY
            if not exclude_R:
                t = muX - a * torch.matmul(muY, R)
                src_aligned = a * torch.matmul(src, R) + t
                return src_aligned, (R, a.squeeze(1), t.squeeze(1))
            else:
                t = muX - a * muY
                src_aligned = a * src + t
                return src_aligned, (None, a.squeeze(1), t.squeeze(1))
    else:
        assert isinstance(tgt, np.ndarray), "Both inputs must be of the same type"
        assert src.shape == tgt.shape
        muX = np.mean(tgt, axis=1, keepdims=True)
        muY = np.mean(src, axis=1, keepdims=True)

        X0 = tgt - muX
        Y0 = src - muY
        normX = np.sqrt(np.sum(X0**2, axis=(1, 2), keepdims=True) + 1e-8)
        normY = np.sqrt(np.sum(Y0**2, axis=(1, 2), keepdims=True) + 1e-8)

        X0 /= normX
        Y0 /= normY

        H = np.matmul(
            X0.transpose(0, 2, 1), Y0
        )  # (B, P, N) @ (B, N, P) -> (B, P, P)
        U, s, Vt = np.linalg.svd(H)
        V = Vt.transpose(0, 2, 1)
        R = np.matmul(V, U.transpose(0, 2, 1))

        # Correct reflections to ensure proper rotation (det = +1)
        sign_detR = np.sign(np.expand_dims(np.linalg.det(R), axis=1))
        V[:, :, -1] *= sign_detR
        s[:, -1] *= sign_detR.flatten()
        R = np.matmul(V, U.transpose(0, 2, 1))

        tr = np.expand_dims(
            np.sum(s, axis=1, keepdims=True), axis=2
        )  # (B, K) -> (B, 1, 1)

        a = tr * normX / normY
        if not exclude_R:
            t = muX - a * np.matmul(muY, R)
            src_aligned = a * np.matmul(src, R) + t
            return src_aligned, (R, a[:, 0], t[:, 0])
        else:
            t = muX - a * muY
            src_aligned = a * src + t
            return src_aligned, (None, a[:, 0], t[:, 0])


__all__ = ["apply_procrustes_alignment"]
