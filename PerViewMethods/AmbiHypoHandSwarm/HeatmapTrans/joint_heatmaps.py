"""Predict natural-order joint heatmaps and decode their crop-pixel moments."""

from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from common.modules import ResidualConvBlock, build_upsample
from common.modules.layers.upsample import UpsampleType

from ._decode import EdgeDecodeMode, native_load_error, try_decode_native


HeatmapDecodeBackend = Literal["auto", "python", "native"]

_NUM_HAND_JOINTS = 21
_MIN_HEATMAP_MASS = 1e-8
_COVARIANCE_DIAGONAL_PX2 = 1e-6
_PEAK_RESPONSE_THRESHOLD = 0.1


def gaussian_sigma_cells(height: int, width: int) -> float:
    """Return the target Gaussian standard deviation in heatmap cells."""
    return max(1.0, 0.04 * max(height, width))


class JointHeatmapHead(nn.Module):
    """Fuse selected ViT maps from deepest to shallowest at increasing resolution.

    Parameters
    ----------
    image_dim : int
        Channel width of the selected backbone maps.
    num_levels : int
        Number of selected feature levels.
    width : int
        Channel width of the lateral projections and fused maps.
    scale : int
        Spatial upsampling factor at each fusion step.
    mode : UpsampleType
        Upsampling method for the fused map. Lateral maps are aligned to its
        new size with bilinear interpolation.
    """

    def __init__(
        self,
        image_dim: int,
        num_levels: int,
        width: int,
        scale: int,
        mode: UpsampleType,
    ):
        super().__init__()
        self.laterals = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(image_dim, width, 1), ResidualConvBlock(width, width)
            )
            for _ in range(num_levels)
        )
        for layer in self.laterals.modules():
            if isinstance(layer, nn.Conv2d) and layer.kernel_size == (1, 1):
                nn.utils.convert_conv2d_weight_memory_format(
                    layer, torch.channels_last
                )
        self.upsample = nn.ModuleList(
            build_upsample(mode, width, width, scale) for _ in range(num_levels - 1)
        )
        self.refine = nn.ModuleList(
            ResidualConvBlock(width, width) for _ in range(num_levels - 1)
        )
        self.readout = nn.Conv2d(width, _NUM_HAND_JOINTS, 1)

    def forward(self, maps: list[Tensor]) -> Tensor:
        """Return raw heatmap responses of shape (B, 21, Ht, Wt).

        All input maps have shape (B, Dv, Hp, Wp) and arrive shallowest first.
        Each deep-to-shallow fusion increases spatial resolution by the
        configured upsampling factor. Channels follow MANO natural joint order.
        """
        lateral_maps = [
            layer(feature)
            for layer, feature in zip(self.laterals, reversed(maps), strict=True)
        ]
        fused = lateral_maps[0]
        for lateral, upsample, refine in zip(
            lateral_maps[1:], self.upsample, self.refine, strict=True
        ):
            upsampled_fused = upsample(fused)
            aligned_lateral = F.interpolate(
                lateral,
                size=upsampled_fused.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            fused = refine(upsampled_fused + aligned_lateral)
        return self.readout(fused)


def _marginal_support(
    profile: Tensor, profile_noise: Tensor
) -> tuple[Tensor, Tensor]:
    peak = profile.amax(-1, keepdim=True).clamp_min(_MIN_HEATMAP_MASS)
    usable = profile > torch.maximum(0.02 * peak, 2.5 * profile_noise.unsqueeze(-1))
    return peak, usable


def _fit_gaussian_marginal(
    profile: Tensor, offset_cells: Tensor, profile_noise: Tensor, sigma_cells: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Fit a visible log marginal with a noise-scaled prior on its curvature."""
    peak, usable = _marginal_support(profile, profile_noise)
    relative_strength = (profile / peak).clamp_min(_MIN_HEATMAP_MASS)
    weights = torch.where(usable, relative_strength.square(), 0.0)
    position = offset_cells / sigma_cells
    design = torch.stack(
        (torch.ones_like(position), position, position.square()), -1
    )
    weighted_design = design.mT * weights.unsqueeze(-2)
    gram = weighted_design @ design
    target = weighted_design @ relative_strength.log().unsqueeze(-1)
    curvature_prior_weight = (4 * profile_noise / peak.squeeze(-1)).square()
    gram[..., 2, 2] += curvature_prior_weight
    target[..., 2, 0] -= 0.5 * curvature_prior_weight
    coefficients, info = torch.linalg.solve_ex(gram, target)
    _, slope, curvature = coefficients.squeeze(-1).unbind(-1)
    variance = -0.5 / curvature
    mean_offset = slope * variance
    usable_fit = (
        (usable.sum(-1) >= 3)
        & (info == 0)
        & (variance >= 0.25)
        & (variance <= 4.0)
        & (mean_offset.abs() <= 3.0)
    )
    return mean_offset * sigma_cells, variance * sigma_cells**2, usable_fit


def _compensate_gaussian_marginal(
    profile: Tensor,
    offset_cells: Tensor,
    window: Tensor,
    profile_noise: Tensor,
    sigma_cells: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Recover a fixed-width Gaussian mean using trapezoidal marginal moments."""
    _, usable = _marginal_support(profile, profile_noise)
    first = window & ~F.pad(window[..., :-1], (1, 0), value=False)
    last = window & ~F.pad(window[..., 1:], (0, 1), value=False)
    weights = 1.0 - 0.5 * first.to(profile.dtype) - 0.5 * last.to(profile.dtype)
    weighted_profile = weights * profile
    mass = weighted_profile.sum(-1)
    boundary_density = torch.where(first, profile, 0.0).sum(-1) - torch.where(
        last, profile, 0.0
    ).sum(-1)
    variance_cells2 = sigma_cells**2
    first_moment_cells = (weighted_profile * offset_cells).sum(-1)
    shift_cells = (first_moment_cells - variance_cells2 * boundary_density) / (
        mass.clamp_min(_MIN_HEATMAP_MASS)
    )
    valid = (
        (usable.sum(-1) >= 3)
        & (mass > _MIN_HEATMAP_MASS)
        & (shift_cells.abs() <= 3 * sigma_cells)
    )
    return shift_cells, torch.full_like(shift_cells, variance_cells2), valid


@torch.no_grad()
def decode_heatmap_moments(
    heatmaps: Tensor,
    image_size: tuple[int, int],
    *,
    edge_mode: EdgeDecodeMode = "analytic",
    backend: HeatmapDecodeBackend = "auto",
) -> dict[str, Tensor]:
    """Decode background-corrected peak moments and extrapolate clipped peaks.

    Parameters
    ----------
    heatmaps : Tensor
        Raw joint responses of shape (B, J, Ht, Wt). The median and median
        absolute deviation estimate the per-map background and noise.
    image_size : tuple of int
        Crop height and width in px. Heatmap cell (x, y) corresponds to
        (x * W/Wt, y * H/Ht) in the crop.
    edge_mode : EdgeDecodeMode, default="analytic"
        Use fixed-width trapezoidal compensation or weighted log Gaussian
        fitting (``fit``) for axes whose significant support reaches an edge.
    backend : HeatmapDecodeBackend, default="auto"
        ``auto`` prefers the installed native kernel, builds it on first use
        when it is missing or cannot be loaded, and falls back to PyTorch when
        the native path is unavailable. ``python`` uses PyTorch directly.
        ``native`` requires a supported eager input and its native kernel.

    Returns
    -------
    dict[str, Tensor]
        ``pred_hm_j2d`` is the (B, J, 2) mean in px and can be outside the
        crop. ``pred_hm_cov`` is the (B, J, 2, 2) covariance in px squared.
        ``pred_hm_cfd`` is a (B, J) score in [0, 1], zero for weak peaks or
        unresolved clipping. Outputs are detached FP32 on the input device.

    Notes
    -----
    Both strategies use the visible moments when there is insufficient evidence
    for recovery. Prebuilt native kernels use the same strategy as the PyTorch
    reference on the input device.
    """
    sigma_cells = gaussian_sigma_cells(*heatmaps.shape[-2:])
    if backend == "python":
        return _decode_heatmaps_reference(
            heatmaps, image_size, sigma_cells, edge_mode
        )
    if backend not in ("auto", "native"):
        raise ValueError(f"Unknown heatmap decode backend {backend!r}")

    outputs = try_decode_native(heatmaps, image_size, sigma_cells, edge_mode)
    if outputs is None:
        if backend == "native":
            reason = native_load_error(heatmaps.device.type)
            detail = f" Build/load error: {reason}." if reason else ""
            raise RuntimeError(
                f"Native heatmap decoding is unavailable for {heatmaps.device} "
                f"input with dtype {heatmaps.dtype} and shape "
                f"{tuple(heatmaps.shape)}.{detail} Use backend='python' or "
                "backend='auto', or see the Swarm README for native build and "
                "input requirements."
            )
        return _decode_heatmaps_reference(
            heatmaps, image_size, sigma_cells, edge_mode
        )
    mean_uv_px, covariance_px2, confidence = outputs
    return {
        "pred_hm_j2d": mean_uv_px,
        "pred_hm_cov": covariance_px2,
        "pred_hm_cfd": confidence,
    }


def _decode_heatmaps_reference(
    heatmaps: Tensor,
    image_size: tuple[int, int],
    sigma_cells: float,
    edge_mode: EdgeDecodeMode,
) -> dict[str, Tensor]:
    heatmap_height, heatmap_width = heatmaps.shape[-2:]
    response = heatmaps.float().flatten(-2)
    background = response.median(-1, keepdim=True).values
    residual = response - background
    noise = 1.4826 * residual.abs().median(-1).values
    peak, peak_index = residual.max(-1)
    peak_x, peak_y = peak_index % heatmap_width, peak_index // heatmap_width

    x_cells = torch.arange(
        heatmap_width, device=response.device, dtype=response.dtype
    )
    y_cells = torch.arange(
        heatmap_height, device=response.device, dtype=response.dtype
    )
    x_offset = x_cells - peak_x.unsqueeze(-1)
    y_offset = y_cells - peak_y.unsqueeze(-1)
    x_window = x_offset.abs() <= 3 * sigma_cells
    y_window = y_offset.abs() <= 3 * sigma_cells
    local_response = torch.where(
        y_window.unsqueeze(-1) & x_window.unsqueeze(-2),
        residual.unflatten(-1, (heatmap_height, heatmap_width)),
        0.0,
    )
    floor = torch.maximum(3 * noise, 0.02 * peak)
    mass = torch.where(local_response > floor[..., None, None], local_response, 0.0)
    total_mass = mass.sum((-2, -1))
    normalizer = total_mass.clamp_min(_MIN_HEATMAP_MASS)
    x_mass, y_mass = mass.sum(-2), mass.sum(-1)
    x_mean_cells = (x_mass * x_cells).sum(-1) / normalizer
    y_mean_cells = (y_mass * y_cells).sum(-1) / normalizer
    x_centered = x_cells - x_mean_cells.unsqueeze(-1)
    y_centered = y_cells - y_mean_cells.unsqueeze(-1)
    x_variance_cells2 = (x_mass * x_centered.square()).sum(-1) / normalizer
    y_variance_cells2 = (y_mass * y_centered.square()).sum(-1) / normalizer
    xy_covariance_cells2 = (
        mass * x_centered.unsqueeze(-2) * y_centered.unsqueeze(-1)
    ).sum((-2, -1)) / normalizer

    x_radius = torch.where(x_mass > 0, x_offset.abs(), 0.0).amax(-1)
    y_radius = torch.where(y_mass > 0, y_offset.abs(), 0.0).amax(-1)
    x_clipped = peak_x.minimum(heatmap_width - 1 - peak_x) <= x_radius
    y_clipped = peak_y.minimum(heatmap_height - 1 - peak_y) <= y_radius
    x_profile, y_profile = local_response.sum(-2), local_response.sum(-1)
    x_profile_noise = noise * y_window.sum(-1).sqrt()
    y_profile_noise = noise * x_window.sum(-1).sqrt()
    if edge_mode == "fit":
        with torch.autocast(device_type=response.device.type, enabled=False):
            x_shift, x_var, x_valid = _fit_gaussian_marginal(
                x_profile, x_offset, x_profile_noise, sigma_cells
            )
            y_shift, y_var, y_valid = _fit_gaussian_marginal(
                y_profile, y_offset, y_profile_noise, sigma_cells
            )
    elif edge_mode == "analytic":
        x_shift, x_var, x_valid = _compensate_gaussian_marginal(
            x_profile, x_offset, x_window, x_profile_noise, sigma_cells
        )
        y_shift, y_var, y_valid = _compensate_gaussian_marginal(
            y_profile, y_offset, y_window, y_profile_noise, sigma_cells
        )
    else:
        raise ValueError(f"Unknown heatmap edge mode {edge_mode!r}")
    x_recovered, y_recovered = x_clipped & x_valid, y_clipped & y_valid
    x_mean_cells = torch.where(x_recovered, peak_x + x_shift, x_mean_cells)
    y_mean_cells = torch.where(y_recovered, peak_y + y_shift, y_mean_cells)
    x_variance_cells2 = torch.where(x_recovered, x_var, x_variance_cells2)
    y_variance_cells2 = torch.where(y_recovered, y_var, y_variance_cells2)
    xy_covariance_cells2 = torch.where(
        x_recovered | y_recovered, 0.0, xy_covariance_cells2
    )

    peak_detected = peak > 5 * noise
    has_support = (total_mass > _MIN_HEATMAP_MASS) & peak_detected
    x_mean_cells = torch.where(has_support, x_mean_cells, (heatmap_width - 1) / 2)
    y_mean_cells = torch.where(has_support, y_mean_cells, (heatmap_height - 1) / 2)
    x_variance_cells2 = torch.where(has_support, x_variance_cells2, sigma_cells**2)
    y_variance_cells2 = torch.where(has_support, y_variance_cells2, sigma_cells**2)
    xy_covariance_cells2 = torch.where(has_support, xy_covariance_cells2, 0.0)
    x_pitch_px = image_size[1] / heatmap_width
    y_pitch_px = image_size[0] / heatmap_height
    mean_uv_px = torch.stack(
        (x_mean_cells * x_pitch_px, y_mean_cells * y_pitch_px), -1
    )
    x_variance_px2 = x_variance_cells2 * x_pitch_px**2
    y_variance_px2 = y_variance_cells2 * y_pitch_px**2
    xy_covariance_px2 = xy_covariance_cells2 * (x_pitch_px * y_pitch_px)
    covariance_px2 = torch.stack(
        (x_variance_px2, xy_covariance_px2, xy_covariance_px2, y_variance_px2), -1
    ).unflatten(-1, (2, 2))
    covariance_px2 = covariance_px2 + _COVARIANCE_DIAGONAL_PX2 * torch.eye(
        2, device=mass.device, dtype=mass.dtype
    )

    spread_cells = (x_variance_cells2 + y_variance_cells2).sqrt()
    reference_spread_cells = 2**0.5 * sigma_cells
    spread_similarity = spread_cells.clamp_max(
        reference_spread_cells
    ) / spread_cells.clamp_min(reference_spread_cells)
    confident = (
        has_support
        & (peak > _PEAK_RESPONSE_THRESHOLD)
        & (~x_clipped | x_valid)
        & (~y_clipped | y_valid)
    )
    confidence = spread_similarity * confident
    return {
        "pred_hm_j2d": mean_uv_px,
        "pred_hm_cov": covariance_px2,
        "pred_hm_cfd": confidence,
    }
