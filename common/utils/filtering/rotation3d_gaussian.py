"""Gaussian-Markley rotation averaging with SLERP short-gap interpolation.

Inputs are normalizable wxyz (T,J,4) rotations in fixed coordinate frames,
strictly increasing acquisition seconds, and a shared (T,) observation mask.
The Gaussian convolution averages quaternion outer products; a batched 4x4
eigensolve recovers unit rotations independently of quaternion signs. Dtype and
device are retained. Eigensolve gradients require a nondegenerate spectrum.
"""

import torch
from torch import Tensor

from ._gaussian import _GaussianStream, _filter_values, _validate_sigma
from .native import Backend, operator, select_backend
from .rotation3d_kalman import RotationEstimate

__all__ = ["RotationGaussianFilter", "RotationGaussianStream"]


class RotationGaussianFilter:
    """Average rotations with a symmetric or past-half Gaussian kernel.

    Parameters
    ----------
    sigma_s : float
        Nonnegative standard deviation in seconds; support is three sigma.
        Zero bypasses averaging, retaining normalization and gap interpolation.
    backend : {"native", "torch"}, default="native"
        Use lazily built C++/CUDA operators or the PyTorch reference.
    """

    def __init__(
        self, sigma_s: float = 1 / 30, *, backend: Backend = "native"
    ) -> None:
        _validate_sigma(sigma_s)
        self._backend = select_backend(backend)
        self.sigma_s = sigma_s

    def _filter(self, measurements, seconds, observed, max_span, causal):
        if self._backend == "native":
            values, source, endpoints = operator("gaussian", measurements)(
                measurements, seconds, observed, self.sigma_s, max_span, causal, True
            )
        else:
            values, plan = _filter_values(
                measurements, seconds, observed, self.sigma_s, max_span, causal, True
            )
            source = observed.to(values.device).long() if causal else plan.source
            endpoints = torch.stack((plan.left, plan.right), -1)
            if causal:
                endpoints = torch.full_like(endpoints, -1)
        return RotationEstimate(
            values,
            values.new_full((*values.shape[:2], 3, 3), torch.nan),
            source > 0,
            source,
            values.new_full(values.shape[:2], torch.nan),
            endpoints,
            not causal,
        )

    def filter_offline_trajectory(
        self,
        measurements: Tensor,
        seconds: Tensor,
        observed: Tensor,
        *,
        max_interpolation_span_s: float = 0.3,
    ) -> RotationEstimate:
        """SLERP bounded internal gaps, then apply symmetric Markley averaging.

        Returns
        -------
        RotationEstimate
            Unit wxyz, sources 0/1/2 and interpolation endpoints. Covariance and
            measurement variance are NaN: this is not a probabilistic estimator.
        """
        return self._filter(
            measurements, seconds, observed, max_interpolation_span_s, False
        )

    def filter_online_trajectory(
        self,
        measurements: Tensor,
        seconds: Tensor,
        observed: Tensor,
        *,
        max_interpolation_span_s: float = 0.3,
    ) -> RotationEstimate:
        """Apply the causal half-kernel; later endpoints only fill past windows.

        Missing output rows stay unavailable. Real outputs use no observation
        after their own acquisition time, even when the batch contains it.
        """
        return self._filter(
            measurements, seconds, observed, max_interpolation_span_s, True
        )

    def filter_offline_timestamps(
        self, measurements: Tensor, seconds: Tensor
    ) -> Tensor:
        """Return complete-track rotations with actual-time Gaussian weights."""
        observed = torch.ones(
            len(measurements), dtype=torch.bool, device=measurements.device
        )
        return self.filter_offline_trajectory(
            measurements, seconds, observed, max_interpolation_span_s=float("inf")
        ).quaternion

    def filter_online_timestamps(
        self, measurements: Tensor, seconds: Tensor
    ) -> Tensor:
        """Return complete-track rotations using only the past half-kernel."""
        observed = torch.ones(
            len(measurements), dtype=torch.bool, device=measurements.device
        )
        return self.filter_online_trajectory(
            measurements, seconds, observed, max_interpolation_span_s=float("inf")
        ).quaternion


class RotationGaussianStream(_GaussianStream):
    """Finite causal rotation window with SLERP of newly bounded history gaps.

    Parameters
    ----------
    sigma_s, max_interpolation_span_s : float
        Kernel standard deviation and maximum gap endpoint span, in seconds.
        advance accepts real (J,4) wxyz or None and acquisition seconds. Missing
        frames emit None; reset discards samples on identity/reference changes.
    backend : {"native", "torch"}, default="native"
        See `RotationGaussianFilter`.
    """

    def __init__(
        self,
        sigma_s: float = 1 / 30,
        *,
        max_interpolation_span_s: float = 0.3,
        backend: Backend = "native",
    ) -> None:
        super().__init__(sigma_s, max_interpolation_span_s, True, backend=backend)
