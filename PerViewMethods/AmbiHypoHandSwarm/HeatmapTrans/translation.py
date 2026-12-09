"""Sample root locations in the crop and back-project them at a common depth."""

from typing import cast

import torch
from torch import Tensor

from common.utils.geometry import inverse_perspective_projection


_MIN_COVARIANCE_EIGENVALUE_PX2 = 1e-6


def sample_wrist_uv(
    mean_px: Tensor, covariance_px2: Tensor, num_samples: int
) -> Tensor:
    """Return root positions of shape (B, U, 2) in crop pixels.

    The first sample is the root mean (B, 2). With U>1, the remaining
    positions are Gaussian draws using covariance (B, 2, 2) in px squared
    with a positive eigenvalue floor and the PyTorch RNG on the input device.
    """
    root_mean_px = mean_px.unsqueeze(1)
    if num_samples == 1:
        return root_mean_px
    with torch.autocast(device_type=root_mean_px.device.type, enabled=False):
        eigenvalues_px2, covariance_axes = torch.linalg.eigh(covariance_px2.float())
        # Rounding in FP32 heatmap moments can make covariance slightly indefinite.
        # Sample from the clipped factor to avoid reconstruction and Cholesky.
        principal_std_px = eigenvalues_px2.clamp_min(
            _MIN_COVARIANCE_EIGENVALUE_PX2
        ).sqrt()
        covariance_factor_px = covariance_axes * principal_std_px.unsqueeze(-2)
        standard_normal_samples = torch.randn(
            root_mean_px.shape[0],
            num_samples - 1,
            2,
            device=root_mean_px.device,
            dtype=covariance_factor_px.dtype,
        )
        sampled_root_uv_px = (
            root_mean_px
            + standard_normal_samples @ covariance_factor_px.transpose(-1, -2)
        )
        return torch.cat((root_mean_px, sampled_root_uv_px), dim=1)


def unproject_wrist(wrist_uv_px: Tensor, depth_m: Tensor, proj_K: Tensor) -> Tensor:
    """Return (B, U, 3) root points in canonical camera axes, in metres.

    Crop pixels (B, U, 2) define rays through the matching crop intrinsics
    (B, 3, 3). Every ray for one crop uses the same axial depth (B, 1).
    """
    depth_per_sample_m = depth_m.unsqueeze(1).expand(-1, wrist_uv_px.shape[1], -1)
    return cast(
        Tensor,
        inverse_perspective_projection(
            wrist_uv_px, depth_per_sample_m, proj_K.float()
        ),
    )
