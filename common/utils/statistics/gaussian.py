"""KL divergence between zero-mean multivariate Gaussian distributions."""

import torch
from torch import Tensor

__all__ = ["compute_gaussian_kl_divergence"]


def compute_gaussian_kl_divergence(
    source_cov: Tensor, target_cov: Tensor, epsilon: float = 1e-6
) -> Tensor:
    """
    Calculate the KL divergence between two multivariate Gaussian distributions
    with zero means, considering only covariance matrices.

    The KL divergence is computed as:
    KL(p||q) = 0.5 * [log|Σ_q|/|Σ_p| + Tr(Σ_q^(-1) Σ_p) - d]

    Args:
        source_cov: Source covariance matrix of shape [B, D, D]
        target_cov: Target covariance matrix of shape [B, D, D] or [1, D, D]
        epsilon: Small value to ensure numerical stability

    Returns:
        Tensor: KL divergence values of shape [B]

    Raises:
        ValueError: If input dimensions are invalid
    """
    # Validate input shapes
    if source_cov.ndim != 3 or target_cov.ndim != 3:
        raise ValueError(
            f"Expected 3D tensors, got shapes {source_cov.shape} and {target_cov.shape}"
        )

    if source_cov.shape[0] != target_cov.shape[0] and target_cov.shape[0] != 1:
        raise ValueError(
            f"Batch dimensions must match or target_cov must have batch size 1. "
            f"Got {source_cov.shape[0]} and {target_cov.shape[0]}"
        )

    if source_cov.shape[1:] != target_cov.shape[1:]:
        raise ValueError(
            f"Matrix dimensions must match. Got {source_cov.shape[1:]} and {target_cov.shape[1:]}"
        )

    # Extract dimensions
    batch_size, dim, _ = source_cov.shape

    # Handle broadcasting if target has batch dimension of 1
    if target_cov.shape[0] == 1 and source_cov.shape[0] > 1:
        target_cov = target_cov.expand(batch_size, dim, dim)

    # For numerical stability, ensure covariance matrices are positive definite
    jitter = torch.eye(dim, dtype=source_cov.dtype, device=source_cov.device) * epsilon
    source_cov_reg = source_cov + jitter.unsqueeze(0)
    target_cov_reg = target_cov + jitter.unsqueeze(0)

    try:
        # Compute log determinant ratio
        # Note: logdet is more numerically stable than computing det and then log
        logdet_target = torch.logdet(target_cov_reg)  # [B]
        logdet_source = torch.logdet(source_cov_reg)  # [B]
        log_det_ratio = logdet_target - logdet_source

        # Compute trace term: tr(Σ_target^(-1) @ Σ_source)
        # Use batch solve instead of direct inverse for better stability
        identity = (
            torch.eye(dim, dtype=source_cov.dtype, device=source_cov.device)
            .unsqueeze(0)
            .expand(batch_size, dim, dim)
        )
        target_inv = torch.linalg.solve(target_cov_reg, identity)  # [B, D, D]
        trace_term = torch.sum(target_inv * source_cov_reg, dim=(1, 2))  # [B]

        # Compute KL divergence
        kl_div = 0.5 * (log_det_ratio + trace_term - dim)

        return kl_div

    except RuntimeError as e:
        raise ValueError(
            f"Error computing KL divergence: {e}. Try increasing epsilon for numerical stability."
        )
