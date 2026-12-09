"""Batched multivariate sample covariance."""

from torch import Tensor

__all__ = ["compute_multivariate_covariance"]


def compute_multivariate_covariance(samples: Tensor) -> Tensor:
    """
    Compute the covariance matrix of multivariate samples.

    Args:
        samples: Tensor of shape [B, N, V], where:
            - B is the batch size
            - N is the number of samples
            - V is the number of variates (dimensions)

    Returns:
        Tensor: Covariance matrices of shape [B, V, V], one for each batch.

    Raises:
        ValueError: If input dimensions are invalid or sample count is insufficient.
    """
    # Validate input shape
    if samples.ndim != 3:
        raise ValueError(f"Expected 3D tensor [B,N,V], got shape {samples.shape}")

    B, N, V = samples.shape

    # Ensure sufficient samples for covariance estimation
    if N <= 1:
        raise ValueError(
            f"Need at least 2 samples for covariance estimation, got {N}"
        )
    if V <= 0:
        raise ValueError(f"Need at least 1 variate dimension, got {V}")

    # Compute sample mean along the sample dimension
    mean = samples.mean(dim=1, keepdim=True)  # Shape: [B, 1, V]

    # Center the data by subtracting the mean
    centered = samples - mean  # Shape: [B, N, V]

    # Reshape for batch matrix multiplication
    centered_expanded = centered.unsqueeze(-1)  # Shape: [B, N, V, 1]
    centered_transposed = centered.unsqueeze(-2)  # Shape: [B, N, 1, V]

    # Compute outer products for all samples
    outer_products = centered_expanded @ centered_transposed  # Shape: [B, N, V, V]

    # Sum over samples and divide by (N-1) for unbiased estimation
    covariance = outer_products.sum(dim=1) / (N - 1)  # Shape: [B, V, V]

    return covariance
