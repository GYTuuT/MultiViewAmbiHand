"""Gaussian position averaging, with linear short-gap interpolation.

Inputs are (T,J,3), timestamps are strictly increasing acquisition seconds,
and observed is a shared (T,) mask. Values retain their input dtype/device.
Kernels truncate at three sigma and renormalize at boundaries. No extrapolation
or calibrated uncertainty is supplied. Separate identities before calling.
"""

import torch
from torch import Tensor

from ._gaussian import _GaussianStream, _filter_values, _validate_sigma
from .native import Backend, operator, select_backend
from .position3d_kalman import PositionEstimate

__all__ = ["PositionGaussianFilter", "PositionGaussianStream"]


class PositionGaussianFilter:
    """Smooth position tracks with a symmetric or past-only Gaussian kernel.

    Parameters
    ----------
    sigma_s : float
        Nonnegative standard deviation in seconds. Zero bypasses averaging.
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
                measurements,
                seconds,
                observed,
                self.sigma_s,
                max_span,
                causal,
                False,
            )
        else:
            values, plan = _filter_values(
                measurements,
                seconds,
                observed,
                self.sigma_s,
                max_span,
                causal,
                False,
            )
            source = observed.to(values.device).long() if causal else plan.source
            endpoints = torch.stack((plan.left, plan.right), -1)
            if causal:
                endpoints = torch.full_like(endpoints, -1)
        return PositionEstimate(
            values,
            values.new_full(values.shape[:2], torch.nan),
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
    ) -> PositionEstimate:
        """Interpolate bounded internal gaps, then apply the symmetric kernel.

        Returns
        -------
        PositionEstimate
            Original position units, sources 0/1/2, and interpolation endpoints.
            Variance fields are NaN: Gaussian averaging supplies no posterior.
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
    ) -> PositionEstimate:
        """Apply the past half-kernel with interpolation available at each prefix.

        Missing output rows stay unavailable. Interpolation affects only real
        outputs at or after the gap's right observation; no outputs are revised.
        """
        return self._filter(
            measurements, seconds, observed, max_interpolation_span_s, True
        )

    def filter_offline_timestamps(
        self, measurements: Tensor, seconds: Tensor
    ) -> Tensor:
        """Return complete-track positions; no artificial gap or tail is added."""
        observed = torch.ones(
            len(measurements), dtype=torch.bool, device=measurements.device
        )
        return self.filter_offline_trajectory(
            measurements, seconds, observed, max_interpolation_span_s=float("inf")
        ).position

    def filter_online_timestamps(
        self, measurements: Tensor, seconds: Tensor
    ) -> Tensor:
        """Return past-half-kernel positions for a complete track."""
        observed = torch.ones(
            len(measurements), dtype=torch.bool, device=measurements.device
        )
        return self.filter_online_trajectory(
            measurements, seconds, observed, max_interpolation_span_s=float("inf")
        ).position


class PositionGaussianStream(_GaussianStream):
    """Causal position window; advance(None, seconds) emits no estimate.

    Parameters
    ----------
    sigma_s, max_interpolation_span_s : float
        Kernel standard deviation and maximum endpoint span, in seconds.
        History is bounded by these durations. Call reset on identity changes.
    backend : {"native", "torch"}, default="native"
        See `PositionGaussianFilter`.
    """

    def __init__(
        self,
        sigma_s: float = 1 / 30,
        *,
        max_interpolation_span_s: float = 0.3,
        backend: Backend = "native",
    ) -> None:
        super().__init__(sigma_s, max_interpolation_span_s, False, backend=backend)
