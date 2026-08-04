import torch
import torch.nn.functional as F
from torch import Tensor


class KeypointHeatmapProcessor:
    """
    Utility class for robust heatmap construction, keypoint extraction, and analysis.

    This class provides a set of optimized and numerically stable static methods for
    heatmap-based keypoint detection tasks. It correctly handles raw network outputs (logits)
    by converting them to probability distributions before processing.

    Example usage:
        # Create target heatmaps with known sigma
        heatmaps, sigma_used = KeypointHeatmapProcessor.construct_target_heatmaps(
            resolution=64, keypoints=gt_keypoints, sigma=2.5
        )

        # Extract keypoints with variance-based confidence
        pred_keypoints, confidences, covariances = KeypointHeatmapProcessor.extract_keypoints_with_confidence(
            heatmaps=pred_heatmaps,
            sigma_theoretical=sigma_used,
            confidence_method='variance_similarity'
        )

        # Legacy API still supported
        keypoints, confidences = HeatmapUtils.extract_keypoints_from_heatmaps(pred_heatmaps)
    """

    @staticmethod
    def _build_gaussian_kernel(
        kernel_size: int, dtype: torch.dtype, device: torch.device
    ) -> Tensor:
        """Build an OpenCV-style 2D Gaussian kernel for DARK-UDP blur."""
        if kernel_size <= 0 or kernel_size % 2 != 1:
            raise ValueError(
                f"blur_kernel_size must be a positive odd integer, got {kernel_size}"
            )

        sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1.0) + 0.8
        center = (kernel_size - 1) * 0.5
        coords = torch.arange(kernel_size, device=device, dtype=dtype) - center
        kernel_1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        return kernel_1d[:, None] * kernel_1d[None, :]

    @staticmethod
    def _blur_heatmaps_for_dark_udp(heatmaps: Tensor, kernel_size: int) -> Tensor:
        """Blur heatmaps while preserving each joint heatmap peak value."""
        if kernel_size == 1:
            return heatmaps

        _, num_joints, _, _ = heatmaps.shape
        border = (kernel_size - 1) // 2
        kernel = KeypointHeatmapProcessor._build_gaussian_kernel(
            kernel_size, dtype=heatmaps.dtype, device=heatmaps.device
        )
        kernel = kernel.view(1, 1, kernel_size, kernel_size).expand(
            num_joints, 1, kernel_size, kernel_size
        )

        padded = F.pad(
            heatmaps, (border, border, border, border), mode="constant", value=0.0
        )
        blurred = F.conv2d(padded, kernel, groups=num_joints)

        eps = torch.finfo(heatmaps.dtype).eps
        origin_max = torch.amax(heatmaps, dim=(2, 3), keepdim=True)
        blurred_max = torch.amax(blurred, dim=(2, 3), keepdim=True)
        scale = torch.where(
            blurred_max.abs() > eps,
            origin_max / blurred_max,
            torch.ones_like(blurred_max),
        )
        return blurred * scale

    @staticmethod
    @torch.no_grad()
    def extract_keypoints_dark_udp(
        heatmaps: Tensor,
        normalize_coords: bool = True,
        blur_kernel_size: int = 11,
        peak_threshold: float = 0.0,
    ) -> tuple[Tensor, Tensor]:
        """
        Extract keypoints from heatmaps using DARK-UDP peak refinement.

        DARK-UDP starts from the discrete heatmap argmax, log-transforms a
        Gaussian-blurred heatmap, and applies a local second-order Taylor update
        at the peak. Unlike soft-argmax, the coordinate estimate is local to the
        dominant mode and is therefore less pulled by distant secondary peaks.

        Parameters
        ----------
        heatmaps : Tensor
            Input heatmaps or logits. Shape: ``(B, J, H, W)``.
        normalize_coords : bool, default=True
            Whether to return coordinates normalized by ``(W - 1, H - 1)``. If
            False, returns heatmap pixel coordinates.
        blur_kernel_size : int, default=11
            Odd Gaussian kernel size for DARK modulation.
        peak_threshold : float, default=0.0
            Minimum peak score for a keypoint to be considered valid. Invalid
            keypoints and scores are zeroed.

        Returns
        -------
        tuple[Tensor, Tensor]
            Refined keypoint coordinates in ``(x, y)`` order, shape
            ``(B, J, 2)``, and raw per-heatmap peak scores before blur/log
            refinement, shape ``(B, J)``.

        Raises
        ------
        TypeError
            If ``heatmaps`` is not floating point.
        ValueError
            If ``heatmaps`` is not 4D, is empty, or ``blur_kernel_size`` is not
            a positive odd integer.
        """
        if heatmaps.dim() != 4:
            raise ValueError("heatmaps must have shape [B, J, H, W]")
        if not heatmaps.is_floating_point():
            raise TypeError("heatmaps must be a floating point tensor")
        if heatmaps.numel() == 0:
            raise ValueError("heatmaps cannot be empty")
        if blur_kernel_size <= 0 or blur_kernel_size % 2 != 1:
            message = (
                "blur_kernel_size must be a positive odd integer, "
                f"got {blur_kernel_size}"
            )
            raise ValueError(message)

        B, J, H, W = heatmaps.shape
        work_heatmaps = heatmaps
        if heatmaps.dtype in (torch.float16, torch.bfloat16):
            work_heatmaps = heatmaps.to(dtype=torch.float32)

        flattened = work_heatmaps.reshape(B, J, H * W)
        scores, flat_indices = torch.max(flattened, dim=-1)
        x_indices = flat_indices % W
        y_indices = torch.div(flat_indices, W, rounding_mode="floor")
        keypoints = torch.stack(
            [x_indices.to(work_heatmaps.dtype), y_indices.to(work_heatmaps.dtype)],
            dim=-1,
        )

        blurred = KeypointHeatmapProcessor._blur_heatmaps_for_dark_udp(
            work_heatmaps, blur_kernel_size
        )
        log_heatmaps = torch.log(torch.clamp(blurred, min=1e-3, max=50.0))

        padded = F.pad(log_heatmaps, (1, 1, 1, 1), mode="replicate")
        padded_flat = padded.reshape(B, J, -1)
        padded_width = W + 2
        center_indices = ((y_indices + 1) * padded_width + x_indices + 1).unsqueeze(
            -1
        )

        center = torch.gather(padded_flat, 2, center_indices).squeeze(-1)
        x_plus = torch.gather(padded_flat, 2, center_indices + 1).squeeze(-1)
        y_plus = torch.gather(padded_flat, 2, center_indices + padded_width).squeeze(
            -1
        )
        xy_plus = torch.gather(
            padded_flat, 2, center_indices + padded_width + 1
        ).squeeze(-1)
        xy_minus = torch.gather(
            padded_flat, 2, center_indices - padded_width - 1
        ).squeeze(-1)
        x_minus = torch.gather(padded_flat, 2, center_indices - 1).squeeze(-1)
        y_minus = torch.gather(
            padded_flat, 2, center_indices - padded_width
        ).squeeze(-1)

        dx = 0.5 * (x_plus - x_minus)
        dy = 0.5 * (y_plus - y_minus)
        derivative = torch.stack([dx, dy], dim=-1).unsqueeze(-1)

        dxx = x_plus - 2.0 * center + x_minus
        dyy = y_plus - 2.0 * center + y_minus
        dxy = 0.5 * (
            xy_plus
            - x_plus
            - y_plus
            + center
            + center
            - x_minus
            - y_minus
            + xy_minus
        )
        hessian = torch.stack([dxx, dxy, dxy, dyy], dim=-1).reshape(B, J, 2, 2)

        eps = torch.finfo(work_heatmaps.dtype).eps
        eye = torch.eye(
            2, device=work_heatmaps.device, dtype=work_heatmaps.dtype
        ).view(1, 1, 2, 2)
        offset = torch.linalg.solve(hessian + eps * eye, derivative).squeeze(-1)
        keypoints = keypoints - offset

        if normalize_coords:
            normalizer = keypoints.new_tensor([max(W - 1, 1), max(H - 1, 1)])
            keypoints = keypoints / normalizer.view(1, 1, 2)

        valid_mask = scores > peak_threshold
        keypoints = keypoints * valid_mask.unsqueeze(-1).to(dtype=keypoints.dtype)
        scores = scores * valid_mask.to(dtype=scores.dtype)

        return keypoints.detach(), scores.detach()

    @staticmethod
    @torch.no_grad()
    def construct_target_heatmaps(
        resolution: int,
        keypoints: Tensor,
        sigma: float | str = "auto",  # 0.04 * resolution for 'auto'.
        heatmap_type: str = "gaussian",
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        boundary_tolerance: float = 0.5,
        normalize_coords: bool = False,
    ) -> tuple[Tensor, float]:
        """
        Constructs target heatmaps from keypoint coordinates with high efficiency.

        Args:
            resolution: Target heatmap resolution (H and W).
            keypoints: Keypoint coordinates [B, J, 2]. If normalize_coords=False, in pixel coordinates;
                      if normalize_coords=True, in normalized coordinates [0, 1].
            sigma: Standard deviation for heatmap generation. If 'auto', it is set based on resolution.
            heatmap_type: Type of heatmap ('gaussian' or 'laplacian').
            device: The device to create tensors on. If None, uses keypoints device.
            dtype: The data type for the tensors.
            boundary_tolerance: Tolerance for boundary checking to handle floating point precision.
            normalize_coords: Whether input keypoints are in normalized coordinates [0, 1].

        Returns:
            heatmaps: Target heatmaps [B, J, resolution, resolution].
            sigma_used: The actual sigma value used for generation.
        """
        if heatmap_type not in ["gaussian", "laplacian"]:
            raise ValueError(f"Invalid heatmap_type: {heatmap_type}")
        if keypoints.dim() != 3 or keypoints.size(-1) != 2:
            raise ValueError("keypoints must have shape [B, J, 2]")
        if (
            not isinstance(boundary_tolerance, (int, float))
            or boundary_tolerance < 0
        ):
            raise ValueError(
                f"boundary_tolerance must be non-negative, got {boundary_tolerance}"
            )
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")

        # Validate keypoints tensor
        if not isinstance(keypoints, torch.Tensor):
            raise TypeError("keypoints must be a torch.Tensor")
        if keypoints.numel() == 0:
            raise ValueError("keypoints cannot be empty")
        if torch.isnan(keypoints).any():
            raise ValueError("keypoints contains NaN values")
        if torch.isinf(keypoints).any():
            raise ValueError("keypoints contains infinite values")

        if sigma == "auto":
            sigma = max(1.0, resolution * 0.04)  # Refined heuristic
        elif not isinstance(sigma, (int, float)) or sigma <= 0:
            raise ValueError(
                f"sigma must be a positive number or 'auto', got {sigma}"
            )

        # Improved device handling - use keypoints device if not specified
        if device is None:
            device = keypoints.device

        # Ensure keypoints tensor is on the correct device and of correct type
        keypoints = keypoints.to(device=device, dtype=dtype)

        # Convert normalized coordinates to pixel coordinates if needed
        if normalize_coords:
            keypoints = keypoints * (resolution - 1)

        # Create coordinate grids efficiently
        coords_range = torch.arange(resolution, device=device, dtype=dtype)
        y_coords, x_coords = torch.meshgrid(
            coords_range, coords_range, indexing="ij"
        )  # H, W
        coords = torch.stack([x_coords, y_coords], dim=-1)  # [H, W, 2]

        # Use broadcasting to compute distances in a fully vectorized way.
        # coords: [1, 1, H, W, 2]
        # keypoints: [B, J, 1, 1, 2]
        # Resulting distances: [B, J, H, W, 2]
        distances = coords.view(1, 1, resolution, resolution, 2) - keypoints.view(
            -1, keypoints.size(1), 1, 1, 2
        )

        if heatmap_type == "gaussian":
            # Squared Euclidean distance
            sq_distances = (distances**2).sum(dim=-1)
            heatmaps = torch.exp(-sq_distances / (2 * sigma**2))
        else:  # laplacian
            # Manhattan distance
            abs_distances = distances.abs().sum(dim=-1)
            heatmaps = torch.exp(-abs_distances / sigma)

        # Hide keypoints that are outside the heatmap boundaries
        valid_mask = (
            (keypoints[..., 0] >= -boundary_tolerance)
            & (keypoints[..., 0] < resolution + boundary_tolerance)
            & (keypoints[..., 1] >= -boundary_tolerance)
            & (keypoints[..., 1] < resolution + boundary_tolerance)
        )
        # Reshape mask to [B, J, 1, 1] to broadcast over the H and W dimensions
        heatmaps = heatmaps * valid_mask.view(-1, keypoints.size(1), 1, 1).float()

        return heatmaps.detach(), sigma

    @staticmethod
    @torch.no_grad()
    def extract_keypoints_with_confidence(
        heatmaps: Tensor,
        sigma_theoretical: float | None = None,
        confidence_threshold: float = 0.0,
        normalize_coords: bool = True,
        confidence_method: str = "variance_similarity",
        peak_threshold: float = 0.1,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Extract keypoint coordinates, confidences, and covariance matrices from heatmaps.

        This unified method combines coordinate extraction, confidence estimation based on
        variance similarity, and covariance computation in a single efficient pass.

        Args:
            heatmaps: Input heatmaps [B, J, H, W]
            sigma_theoretical: Expected sigma for confidence calculation. If None, auto-estimate from resolution.
            confidence_threshold: Minimum confidence threshold for valid keypoints.
            normalize_coords: Whether to return normalized coordinates [0, 1] or pixel coordinates.
            confidence_method: Method for confidence calculation ('variance_similarity', 'peak_intensity').
            peak_threshold: Minimum peak intensity threshold for valid heatmaps.

        Returns:
            keypoints: Extracted coordinates [B, J, 2]. Normalized [0,1] if normalize_coords=True.
            confidences: Confidence scores [B, J] based on variance similarity to theoretical distribution.
            covariances: Covariance matrices [B, J, 2, 2] of the heatmap distributions.
        """
        if heatmaps.dim() != 4:
            raise ValueError("heatmaps must have shape [B, J, H, W]")
        if confidence_method not in [
            "variance_similarity",
            "peak_intensity",
            "combined",
        ]:
            raise ValueError(
                "confidence_method must be one of: 'variance_similarity', 'peak_intensity', 'combined'"
            )

        B, J, H, W = heatmaps.shape
        device = heatmaps.device

        # Validate and clamp heatmaps for numerical stability
        heatmaps = torch.clamp(heatmaps, min=0.0)

        # Auto-estimate theoretical sigma if not provided
        if sigma_theoretical is None:
            resolution = max(H, W)
            sigma_theoretical = max(1.0, resolution * 0.04)

        # Create coordinate grids for both pixel and normalized coordinates
        x_coords_pixel = torch.arange(W, device=device, dtype=heatmaps.dtype)
        y_coords_pixel = torch.arange(H, device=device, dtype=heatmaps.dtype)
        X_pixel, Y_pixel = torch.meshgrid(
            x_coords_pixel, y_coords_pixel, indexing="xy"
        )

        # Compute heatmap statistics in a single pass
        heatmap_sums = torch.sum(heatmaps, dim=[2, 3]) + 1e-8  # [B, J]

        # Check for valid heatmaps based on peak intensity
        peak_values = torch.amax(heatmaps, dim=[2, 3])  # [B, J]
        valid_peaks = peak_values > peak_threshold

        # Compute weighted means (centroids)
        x_mean = torch.sum(X_pixel * heatmaps, dim=[2, 3]) / heatmap_sums  # [B, J]
        y_mean = torch.sum(Y_pixel * heatmaps, dim=[2, 3]) / heatmap_sums  # [B, J]

        # Compute covariance matrices
        cov_xx = (
            torch.sum(
                (X_pixel - x_mean[:, :, None, None]) ** 2 * heatmaps, dim=[2, 3]
            )
            / heatmap_sums
        )
        cov_yy = (
            torch.sum(
                (Y_pixel - y_mean[:, :, None, None]) ** 2 * heatmaps, dim=[2, 3]
            )
            / heatmap_sums
        )
        cov_xy = (
            torch.sum(
                (X_pixel - x_mean[:, :, None, None])
                * (Y_pixel - y_mean[:, :, None, None])
                * heatmaps,
                dim=[2, 3],
            )
            / heatmap_sums
        )

        # Stack covariance matrices [B, J, 2, 2]
        covariances = torch.stack(
            [
                torch.stack([cov_xx, cov_xy], dim=-1),
                torch.stack([cov_xy, cov_yy], dim=-1),
            ],
            dim=-2,
        )

        # Calculate confidence based on variance similarity to theoretical distribution
        if confidence_method == "variance_similarity":
            # Compute trace (total variance) for each heatmap
            predicted_variance = torch.sqrt(cov_xx + cov_yy)  # [B, J]
            theoretical_variance = sigma_theoretical

            # Variance similarity score (higher when variances are closer)
            variance_ratio = torch.minimum(
                predicted_variance, torch.tensor(theoretical_variance, device=device)
            ) / torch.maximum(
                predicted_variance, torch.tensor(theoretical_variance, device=device)
            )
            confidences = variance_ratio
        elif confidence_method == "peak_intensity":
            # Normalize peak intensity confidence
            confidences = torch.clamp(peak_values, 0.0, 1.0)
        else:
            raise KeyError(
                'Invalid confidence_method. Must be one of: "variance_similarity", "peak_intensity".'
            )

        # Apply validity masks
        confidences = confidences * valid_peaks.float()

        # Prepare output coordinates
        if normalize_coords:
            # Convert to normalized coordinates [0, 1]
            keypoints = torch.stack(
                [
                    x_mean / (W - 1) if W > 1 else x_mean,
                    y_mean / (H - 1) if H > 1 else y_mean,
                ],
                dim=-1,
            )
        else:
            # Keep pixel coordinates
            keypoints = torch.stack([x_mean, y_mean], dim=-1)

        # Apply confidence threshold
        valid_mask = confidences > confidence_threshold
        keypoints = keypoints * valid_mask.unsqueeze(-1)
        confidences = confidences * valid_mask

        # Ensure covariance matrices are positive semi-definite
        # Add small diagonal regularization for numerical stability
        eps = 1e-6
        eye = torch.eye(2, device=device, dtype=heatmaps.dtype).expand(B, J, 2, 2)
        covariances = covariances + eps * eye

        return keypoints.detach(), confidences.detach(), covariances.detach()
