"""
Probability Path Definitions for Flow Matching.

This module defines probability paths used in flow matching generative models.
A probability path p_t(x) describes how the distribution evolves from
noise (t=0) to data (t=1).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
from torch import Tensor

# =============================================================================
# 2. PROBABILITY PATH DEFINITIONS
# =============================================================================


class ProbabilityPath(ABC):
    """Abstract base class for probability paths in flow matching.

    A probability path p_t(x) defines how the distribution evolves from
    t=0 (prior/noise) to t=1 (data). The choice of path impacts training
    stability, sample quality, and computational efficiency.

    Attributes
    ----------
    None
        This is an abstract base class with no concrete attributes.

    Examples
    --------
    >>> path = OptimalTransportPath()
    >>> x_t = path.get_path_sample(x0, x1, t)
    >>> u_t = path.get_conditional_velocity(x0, x1, t)
    """

    @abstractmethod
    def get_path_sample(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """Compute interpolated sample on the probability path at time t.

        Parameters
        ----------
        x0 : Tensor
            Source samples (noise). Shape: (B, D).
        x1 : Tensor
            Target samples (data). Shape: (B, D).
        t : Tensor
            Time values in [0, 1]. Shape: (B, 1).

        Returns
        -------
        Tensor
            Interpolated samples x_t. Shape: (B, D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        ...

    @abstractmethod
    def get_conditional_velocity(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """Compute the conditional velocity field at time t.

        Parameters
        ----------
        x0 : Tensor
            Source samples (noise). Shape: (B, D).
        x1 : Tensor
            Target samples (data). Shape: (B, D).
        t : Tensor
            Time values in [0, 1]. Shape: (B, 1).

        Returns
        -------
        Tensor
            Conditional velocity u_t(x_t | x0, x1). Shape: (B, D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        ...

    def get_path_sample_and_velocity(
        self, x0: Tensor, x1: Tensor, t: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Compute path sample and conditional velocity simultaneously.

        Essential for stochastic paths where velocity depends on the noise
        realization used in the path sample. For deterministic paths,
        defaults to calling get_path_sample and get_conditional_velocity
        separately.

        Parameters
        ----------
        x0 : Tensor
            Source samples (noise). Shape: (B, D).
        x1 : Tensor
            Target samples (data). Shape: (B, D).
        t : Tensor
            Time values in [0, 1]. Shape: (B, 1).

        Returns
        -------
        tuple of Tensor
            x_t: Interpolated samples. Shape: (B, D).
            u_t: Conditional velocity. Shape: (B, D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        x_t = self.get_path_sample(x0, x1, t)
        u_t = self.get_conditional_velocity(x0, x1, t)
        return x_t, u_t


# -----------------------------------------------------------------------------
# Optimal Transport Path
# -----------------------------------------------------------------------------


class OptimalTransportPath(ProbabilityPath):
    """Optimal Transport conditional probability path via linear interpolation.

    Uses linear interpolation x_t = (1 - t) * x0 + t * x1 with constant
    velocity u_t = x1 - x0. Produces straight-line trajectories with fast
    training convergence.

    Attributes
    ----------
    None
        This path has no configurable attributes.

    Examples
    --------
    >>> path = OptimalTransportPath()
    >>> x_t = path.get_path_sample(noise, data, t)
    >>> u_t = path.get_conditional_velocity(noise, data, t)
    """

    def get_path_sample(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """Compute linearly interpolated sample x_t = (1-t)*x0 + t*x1.

        Parameters
        ----------
        x0 : Tensor
            Source samples (noise). Shape: (B, D).
        x1 : Tensor
            Target samples (data). Shape: (B, D).
        t : Tensor
            Time values in [0, 1]. Shape: (B, 1).

        Returns
        -------
        Tensor
            Interpolated samples x_t. Shape: (B, D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return (1 - t) * x0 + t * x1

    def get_conditional_velocity(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """Compute constant velocity field u_t = x1 - x0.

        Parameters
        ----------
        x0 : Tensor
            Source samples (noise). Shape: (B, D).
        x1 : Tensor
            Target samples (data). Shape: (B, D).
        t : Tensor
            Time values in [0, 1]. Shape: (B, 1).

        Returns
        -------
        Tensor
            Constant velocity field. Shape: (B, D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return x1 - x0


# -----------------------------------------------------------------------------
# Variance Preserving Path
# -----------------------------------------------------------------------------


class VariancePreservingPath(ProbabilityPath):
    """Variance Preserving probability path via trigonometric interpolation.

    Maintains approximately unit variance throughout using spherical
    interpolation x_t = cos(pi*t/2) * x0 + sin(pi*t/2) * x1. Produces
    smoother trajectories near endpoints compared to OT path.

    Attributes
    ----------
    None
        This path has no configurable attributes.

    Examples
    --------
    >>> path = VariancePreservingPath()
    >>> x_t = path.get_path_sample(noise, data, t)
    """

    def get_path_sample(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """Compute variance-preserving spherical interpolation sample.

        Parameters
        ----------
        x0 : Tensor
            Source samples (noise). Shape: (B, D).
        x1 : Tensor
            Target samples (data). Shape: (B, D).
        t : Tensor
            Time values in [0, 1]. Shape: (B, 1).

        Returns
        -------
        Tensor
            Interpolated samples x_t. Shape: (B, D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        angle = (math.pi / 2) * t
        return torch.cos(angle) * x0 + torch.sin(angle) * x1

    def get_conditional_velocity(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """Compute VP path velocity field.

        Parameters
        ----------
        x0 : Tensor
            Source samples (noise). Shape: (B, D).
        x1 : Tensor
            Target samples (data). Shape: (B, D).
        t : Tensor
            Time values in [0, 1]. Shape: (B, 1).

        Returns
        -------
        Tensor
            VP path velocity. Shape: (B, D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        angle = (math.pi / 2) * t
        return (math.pi / 2) * (-torch.sin(angle) * x0 + torch.cos(angle) * x1)


# -----------------------------------------------------------------------------
# Stochastic Interpolant Path
# -----------------------------------------------------------------------------


class StochasticInterpolantPath(ProbabilityPath):
    """Stochastic Interpolant path with configurable parabolic noise schedule.

    Adds stochasticity during interpolation:
    x_t = (1 - t) * x0 + t * x1 + sigma(t) * eps, where
    sigma(t) = 4 * sigma_max * t * (1 - t) + sigma_min.

    Attributes
    ----------
    sigma_min : float
        Minimum noise level at t=0 and t=1.
    sigma_max : float
        Maximum noise level at t=0.5.

    Examples
    --------
    >>> path = StochasticInterpolantPath(sigma_min=0.0, sigma_max=0.1)
    >>> x_t, u_t = path.get_path_sample_and_velocity(noise, data, t)
    """

    def __init__(self, sigma_min: float = 0.0, sigma_max: float = 0.1) -> None:
        """Initialize StochasticInterpolantPath.

        Parameters
        ----------
        sigma_min : float, optional
            Minimum noise level at path endpoints. Default: 0.0.
        sigma_max : float, optional
            Maximum noise level at t=0.5. Default: 0.1.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def _get_sigma(self, t: Tensor) -> Tensor:
        """Compute noise level sigma(t) via parabolic schedule."""
        return 4 * self.sigma_max * t * (1 - t) + self.sigma_min

    def _get_sigma_derivative(self, t: Tensor) -> Tensor:
        """Compute time derivative of sigma(t)."""
        return 4 * self.sigma_max * (1 - 2 * t)

    def get_path_sample(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """Compute stochastic interpolated sample with Gaussian noise.

        Parameters
        ----------
        x0 : Tensor
            Source samples (noise). Shape: (B, D).
        x1 : Tensor
            Target samples (data). Shape: (B, D).
        t : Tensor
            Time values in [0, 1]. Shape: (B, 1).

        Returns
        -------
        Tensor
            Stochastic interpolated samples x_t. Shape: (B, D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        sigma_t = self._get_sigma(t)
        noise = torch.randn_like(x0)
        return (1 - t) * x0 + t * x1 + sigma_t * noise

    def get_conditional_velocity(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """Compute deterministic component of velocity for stochastic path.

        Note: This alone is insufficient for stochastic paths; use
        get_path_sample_and_velocity for correct training.

        Parameters
        ----------
        x0 : Tensor
            Source samples (noise). Shape: (B, D).
        x1 : Tensor
            Target samples (data). Shape: (B, D).
        t : Tensor
            Time values in [0, 1]. Shape: (B, 1).

        Returns
        -------
        Tensor
            Deterministic velocity component. Shape: (B, D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return x1 - x0

    def get_path_sample_and_velocity(
        self, x0: Tensor, x1: Tensor, t: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Compute stochastic path sample and full conditional velocity.

        The velocity includes the noise time derivative, which is essential
        for correct flow matching training with stochastic paths.

        Parameters
        ----------
        x0 : Tensor
            Source samples (noise). Shape: (B, D).
        x1 : Tensor
            Target samples (data). Shape: (B, D).
        t : Tensor
            Time values in [0, 1]. Shape: (B, 1).

        Returns
        -------
        tuple of Tensor
            x_t: Stochastic interpolated samples. Shape: (B, D).
            u_t: Full conditional velocity including noise derivative. Shape: (B, D).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        sigma_t = self._get_sigma(t)
        sigma_t_deriv = self._get_sigma_derivative(t)
        noise = torch.randn_like(x0)

        x_t = (1 - t) * x0 + t * x1 + sigma_t * noise
        u_t = (x1 - x0) + sigma_t_deriv * noise

        return x_t, u_t
