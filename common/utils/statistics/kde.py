"""Gaussian kernel density estimation with diagonal bandwidths."""

import math

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["HighDimGaussianKDE"]


class HighDimGaussianKDE(nn.Module):
    """
    High-dimensional Gaussian kernel density estimator.
    Uses diagonal bandwidth matrix and log-sum-exp trick for numerical stability.
    """

    DEFAULT_MIN_BW_EPSILON = 1e-5

    def __init__(
        self,
        reference_samples: Tensor,
        bandwidth: str | Tensor | None = "scott_rule",
        min_bw_epsilon: float = DEFAULT_MIN_BW_EPSILON,
        filter_keep_percent: float | None = None,
    ):
        """
        Args:
            reference_samples: Reference samples, shape [B, K, V], where:
                - B is the batch size
                - K is the number of samples
                - V is the number of dimensions
            bandwidth: Bandwidth selection method:
                - 'scott_rule' (default): Scott's rule
                - 'silverman_rule': Silverman's rule
                - Tensor: Precomputed bandwidth, shape [B, V]
                - None: Equivalent to 'scott_rule'
            min_bw_epsilon: Minimum bandwidth value to prevent it from being too small
            filter_keep_percent: Keep the top density percentage of samples, range (0, 1],
                None means no filtering
        """
        super().__init__()

        if not isinstance(reference_samples, Tensor):
            raise TypeError(
                f"reference_samples must be a torch.Tensor, got {type(reference_samples)}"
            )
        if reference_samples.ndim != 3:
            raise ValueError(
                f"reference_samples must be a 3D tensor [B, K, V], got shape {reference_samples.shape}"
            )
        if reference_samples.shape[1] == 0:  # K=0
            raise ValueError(
                "Number of reference samples (K) must be greater than 0."
            )

        self.B, self.K_orig, self.V = reference_samples.shape
        self.device = reference_samples.device
        self.dtype = reference_samples.dtype
        self.min_bw_epsilon = float(min_bw_epsilon)

        # Store bandwidth selection method for dynamic updates
        if isinstance(bandwidth, str) or bandwidth is None:
            self._bandwidth_method = (
                bandwidth if isinstance(bandwidth, str) else "scott_rule"
            )
            self._bandwidth_tensor = None  # Use automatic calculation
        elif isinstance(bandwidth, Tensor):
            self._bandwidth_method = None  # Use fixed bandwidth
            self._bandwidth_tensor = bandwidth.clone().to(
                device=self.device, dtype=self.dtype
            )
        else:
            raise TypeError(
                f"Unsupported bandwidth type: {type(bandwidth)}. "
                "Must be 'scott_rule', 'silverman_rule', a Tensor, or None."
            )

        # Store filtering parameter
        self._filter_keep_percent = filter_keep_percent

        self._reference_samples_data = reference_samples.clone().to(
            device=self.device, dtype=self.dtype
        )

        # Calculate bandwidth (based on original sample count K_orig)
        self._update_bandwidth_and_normalization()

        # Initialize normalization constant (will be updated in _update_bandwidth_and_normalization)
        self._log_sqrt_2pi_V_term = -0.5 * self.V * math.log(2 * math.pi)

        # Apply filtering (if enabled)
        self.K = self.K_orig
        if self._filter_keep_percent is not None:
            if not (0.0 < self._filter_keep_percent <= 1.0):
                raise ValueError(
                    f"filter_keep_percent must be in (0, 1], got {self._filter_keep_percent}"
                )
            if self.K_orig > 1:
                self._filter_reference_points(self._filter_keep_percent)

        if self.K == 0:
            raise ValueError(
                "Number of reference samples (K) became 0 after filtering, which is not allowed."
            )

        self._log_K = math.log(self.K)

    @property
    def reference(self) -> Tensor:
        """Return current reference samples (may be filtered)."""
        return self._reference_samples_data

    @property
    def bandwidth(self) -> Tensor:
        """Return currently used bandwidth."""
        return self._bandwidth_data

    def _update_bandwidth_and_normalization(self):
        """Update bandwidth and normalization constant (internal method)."""
        # Calculate bandwidth
        if self._bandwidth_method is not None:
            # Use automatic bandwidth selection method
            self._bandwidth_data = self._calculate_bandwidth_rules(
                self._reference_samples_data, self._bandwidth_method
            )
        elif self._bandwidth_tensor is not None:
            # Use fixed bandwidth
            if self._bandwidth_tensor.shape != (self.B, self.V):
                raise ValueError(
                    f"Bandwidth tensor shape mismatch. Expected ({self.B}, {self.V}), "
                    f"got {self._bandwidth_tensor.shape}"
                )
            if self._bandwidth_tensor.device != self.device:
                self._bandwidth_tensor = self._bandwidth_tensor.to(
                    device=self.device
                )
            if self._bandwidth_tensor.dtype != self.dtype:
                self._bandwidth_tensor = self._bandwidth_tensor.to(dtype=self.dtype)
            self._bandwidth_data = torch.clamp(
                self._bandwidth_tensor, min=self.min_bw_epsilon
            )
        else:
            raise RuntimeError(
                "Both bandwidth_method and bandwidth_tensor are None. This should not happen."
            )

        # Update normalization constant
        self._sum_log_bw_term = torch.sum(torch.log(self._bandwidth_data), dim=-1)

        # Update bandwidth inverse (performance optimization)
        self._inv_bandwidth = 1.0 / self._bandwidth_data  # [B, V]

    def _calculate_bandwidth_rules(
        self, data_for_bw_calc: Tensor, method: str
    ) -> Tensor:
        """
        Calculate diagonal bandwidth using Scott's or Silverman's rule.

        Args:
            data_for_bw_calc: Data for bandwidth estimation, shape [B, K_calc, V]
            method: 'scott_rule' or 'silverman_rule'

        Returns:
            Calculated bandwidth, shape [B, V]
        """
        B, K_calc, V_dim = data_for_bw_calc.shape

        if K_calc > 1:
            std_dev = torch.std(data_for_bw_calc, dim=1, unbiased=True)
        else:
            std_dev = torch.std(data_for_bw_calc, dim=1, unbiased=False)

        sigma_estimate = std_dev

        # If sample count is sufficient, use IQR as a more robust estimate
        if K_calc >= 4:
            q1_idx = K_calc // 4
            q3_idx = (3 * K_calc) // 4

            if q3_idx > q1_idx:
                sorted_data, _ = torch.sort(data_for_bw_calc, dim=1)
                q1 = sorted_data[:, q1_idx, :]
                q3 = sorted_data[:, q3_idx, :]
                iqr = q3 - q1
                robust_sigma_iqr = iqr / 1.349

                is_robust_sigma_better = (robust_sigma_iqr > self.min_bw_epsilon) & (
                    robust_sigma_iqr < std_dev
                )
                sigma_estimate = torch.where(
                    is_robust_sigma_better, robust_sigma_iqr, std_dev
                )

        sigma_estimate = torch.clamp(sigma_estimate, min=self.min_bw_epsilon)

        power = -1.0 / (V_dim + 4.0)
        n_samples_factor = K_calc**power

        if method == "scott_rule":
            factor = n_samples_factor
        elif method == "silverman_rule":
            silverman_const_factor = (4.0 / (V_dim + 2.0)) ** (1.0 / (V_dim + 4.0))
            factor = n_samples_factor * silverman_const_factor
        else:
            raise ValueError(f"Unknown bandwidth calculation method: {method}")

        calculated_bandwidth = sigma_estimate * factor
        return torch.clamp(calculated_bandwidth, min=self.min_bw_epsilon)

    def _filter_reference_points(self, percent_to_keep: float):
        """
        Keep the top density percent_to_keep proportion of reference points.
        Uses bandwidth calculated before filtering for evaluation.
        """
        num_to_keep = max(1, int(round(self.K_orig * percent_to_keep)))

        if num_to_keep >= self.K_orig:
            return

        # Evaluate self-density of original reference set
        with torch.no_grad():
            log_densities_at_reference = self._evaluate_log_prob_core(
                samples_to_evaluate=self._reference_samples_data,
                current_reference_set=self._reference_samples_data,
                current_k_for_log_avg=self.K_orig,
            )
            densities_at_reference = torch.exp(log_densities_at_reference)

        _, top_indices = torch.topk(
            densities_at_reference, k=num_to_keep, dim=1, sorted=False
        )

        batch_indices = (
            torch.arange(self.B, device=self.device)
            .unsqueeze(1)
            .expand(-1, num_to_keep)
        )
        self._reference_samples_data = self._reference_samples_data[
            batch_indices, top_indices
        ]

        self.K = num_to_keep
        self._log_K = math.log(self.K)

    def _evaluate_log_prob_core(
        self,
        samples_to_evaluate: Tensor,
        current_reference_set: Tensor,
        current_k_for_log_avg: int,
    ) -> Tensor:
        """
        Core logic for computing log probability density.
        """
        # Broadcast to compute difference: [B, N_eval, K_ref, V]
        diff = samples_to_evaluate.unsqueeze(2) - current_reference_set.unsqueeze(1)

        # Use precomputed bandwidth inverse to avoid repeated division (performance optimization)
        # Normalize and compute sum of squared differences: [B, N_eval, K_ref]
        inv_bw_unsqueezed = self._inv_bandwidth.unsqueeze(1).unsqueeze(
            2
        )  # [B, 1, 1, V]
        normalized_diff = diff * inv_bw_unsqueezed  # [B, N_eval, K_ref, V]
        sum_normalized_sq_diff = torch.sum(
            normalized_diff**2, dim=-1
        )  # [B, N_eval, K_ref]

        # Exponential term of Gaussian kernel (in log space)
        log_kernel_exponent_term = -0.5 * sum_normalized_sq_diff

        # Normalization constant (precomputed to avoid repeated calculation)
        log_normalization_constant = (
            self._log_sqrt_2pi_V_term - self._sum_log_bw_term
        )  # [B]

        # Log probability of each kernel (optimized broadcasting)
        log_prob_each_kernel = (
            log_kernel_exponent_term
            + log_normalization_constant.unsqueeze(1).unsqueeze(2)
        )

        # Use log-sum-exp trick to compute average
        log_sum_exp_val = torch.logsumexp(log_prob_each_kernel, dim=2)
        log_density = log_sum_exp_val - math.log(current_k_for_log_avg)

        return log_density

    def evaluate_log_prob(self, samples_to_evaluate: Tensor) -> Tensor:
        """
        Compute log probability density of samples.

        Args:
            samples_to_evaluate: Samples to evaluate, shape [B, N, V]

        Returns:
            Log probability density, shape [B, N]
        """
        if not isinstance(samples_to_evaluate, Tensor):
            raise TypeError(
                f"samples_to_evaluate must be a torch.Tensor, got {type(samples_to_evaluate)}"
            )
        if samples_to_evaluate.ndim != 3:
            raise ValueError(
                f"samples_to_evaluate must be a 3D tensor [B, N, V], got {samples_to_evaluate.shape}"
            )
        if (
            samples_to_evaluate.shape[0] != self.B
            or samples_to_evaluate.shape[2] != self.V
        ):
            raise ValueError(
                f"samples_to_evaluate shape mismatch. Expected [B={self.B}, N, V={self.V}], "
                f"got {samples_to_evaluate.shape}"
            )

        if (
            samples_to_evaluate.device != self.device
            or samples_to_evaluate.dtype != self.dtype
        ):
            samples_to_evaluate = samples_to_evaluate.to(
                device=self.device, dtype=self.dtype
            )

        return self._evaluate_log_prob_core(
            samples_to_evaluate, self._reference_samples_data, self.K
        )

    def forward(self, samples_to_evaluate: Tensor) -> Tensor:
        """
        Compute probability density of samples (main evaluation method).

        Args:
            samples_to_evaluate: Samples to evaluate, shape [B, N, V]

        Returns:
            Probability density, shape [B, N]
        """
        log_density = self.evaluate_log_prob(samples_to_evaluate)
        density = torch.exp(log_density)
        density = torch.nan_to_num(
            density, nan=0.0, posinf=torch.finfo(density.dtype).max, neginf=0.0
        )
        return density
