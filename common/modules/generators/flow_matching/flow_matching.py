"""Flow Matching generative model for continuous normalizing flows.

This module implements Flow Matching, a generative modeling approach that
learns to transport samples from a simple prior distribution to a complex
target data distribution through continuous normalizing flows. Advantages
over diffusion models include simulation-free training, faster sampling,
more stable training dynamics, and flexible probability path selection.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .dit_predictor import (
    ConditionalDiTVelocityPredictor,
    DiTVelocityPredictorConfig,
)
from .mlp_predictor import (
    MLPVelocityPredictorConfig,
    ResidualMLPVelocityPredictor,
    VelocityFieldPredictor,
)
from .paths import (
    OptimalTransportPath,
    ProbabilityPath,
    StochasticInterpolantPath,
    VariancePreservingPath,
)

# =============================================================================
# Imports
# =============================================================================


# =============================================================================
# Type Aliases
# =============================================================================

IntegrationStepFn = Callable[
    [Tensor, Tensor, float, Tensor | None, float | None], Tensor
]


# =============================================================================
# Constants
# =============================================================================

DEFAULT_NUM_STEPS: int = 100
DEFAULT_TIME_EPS: float = 1e-5


# =============================================================================
# 3. FLOW MATCHING MODEL
# =============================================================================


class FlowMatching(nn.Module):
    """Flow Matching generative model for learning continuous normalizing flows.

    Learns a velocity field v(x, t) that transports samples from a simple
    prior (e.g., Gaussian) to the target data distribution via an ODE:
    dx/dt = v(x, t), t in [0, 1].

    Training minimizes the MSE between predicted and conditional velocities:
    L = E[||v_theta(x_t, t) - u_t(x_t | x0, x1)||^2]. Sampling proceeds by
    solving the ODE forward from t=0 to t=1 using numerical integration.

    Times use at least float32, independently of state/context precision;
    float64 time sources retain float64. Direct step calls promote supplied
    times before substeps, but cannot recover already quantized time values.

    Attributes
    ----------
    data_dimension : int
        Dimension of the data space.
    velocity_predictor : VelocityFieldPredictor
        Neural network predicting the velocity field v(x, t).
    path : ProbabilityPath
        Probability path instance governing interpolation between prior and data.
    prior_distribution : torch.distributions.MultivariateNormal
        Prior (noise) distribution, defaulting to N(0, I).
    INTEGRATION_METHODS : ClassVar[set]
        Supported ODE integration method names.

    Examples
    --------
    >>> model = create_flow_matching_model(data_dimension=64, predictor_type="mlp")
    >>> loss = model.compute_training_loss(data_batch)
    >>> samples = model.generate_samples(num_samples=16, num_steps=50)
    """

    # ─── Supported Integration Methods ───
    INTEGRATION_METHODS = {"euler", "heun", "rk3", "rk4"}

    def __init__(
        self,
        data_dimension: int,
        velocity_predictor: VelocityFieldPredictor,
        path_type: str = "ot",
        prior_mean: Tensor | None = None,
        prior_covariance: Tensor | None = None,
        cond_dropout_prob: float = 0.0,
        guidance_scale: float = 1.0,
    ) -> None:
        """Initialize FlowMatching model.

        Parameters
        ----------
        data_dimension : int
            Dimension of the data space. Must be positive.
        velocity_predictor : VelocityFieldPredictor
            Neural network predicting v(x, t).
        path_type : str, optional
            Probability path type. One of ``'ot'``, ``'vp'``, ``'stochastic'``.
            Default: ``'ot'``.
        prior_mean : Tensor, optional
            Mean of prior distribution. Shape: (data_dimension,). Default: zeros.
        prior_covariance : Tensor, optional
            Covariance matrix of prior. Shape: (data_dimension, data_dimension).
            Default: identity matrix.
        cond_dropout_prob : float, optional
            Probability of dropping context per sample during training for classifier-free
            guidance. 0.0 = no dropout (no CFG capability). Default: 0.0.
        guidance_scale : float, optional
            Classifier-free guidance scale for inference. 1.0 = no guidance (standard
            conditional prediction). Default: 1.0.

        Raises
        ------
        ValueError
            If ``path_type`` is not one of ``'ot'``, ``'vp'``, ``'stochastic'``.
        AssertionError
            If cond_dropout_prob or guidance_scale are out of valid range.
        """
        super().__init__()

        # Classifier-Free Guidance parameters
        assert 0.0 <= cond_dropout_prob <= 1.0, (
            f"cond_dropout_prob must be in [0, 1], got {cond_dropout_prob}"
        )
        assert guidance_scale >= 0.0, (
            f"guidance_scale must be >= 0, got {guidance_scale}"
        )
        self.cond_dropout_prob = cond_dropout_prob
        self.guidance_scale = guidance_scale

        self.data_dimension = data_dimension
        self.velocity_predictor = velocity_predictor

        # ─── Setup Probability Path ───
        self.path: ProbabilityPath
        if path_type == "ot":
            self.path = OptimalTransportPath()
        elif path_type == "vp":
            self.path = VariancePreservingPath()
        elif path_type == "stochastic":
            self.path = StochasticInterpolantPath()
        else:
            raise ValueError(
                f"Unknown path type: '{path_type}'. Choose from 'ot', 'vp', 'stochastic'"
            )

        # ─── Setup Prior Distribution ───
        self._setup_prior_distribution(prior_mean, prior_covariance)

    def _setup_prior_distribution(
        self, mean: Tensor | None, covariance: Tensor | None
    ) -> None:
        """Initialize the prior MultivariateNormal distribution."""
        prior_mean = mean if mean is not None else torch.zeros(self.data_dimension)
        prior_cov = (
            covariance if covariance is not None else torch.eye(self.data_dimension)
        )

        if mean is not None:
            assert mean.shape == (self.data_dimension,), (
                f"Prior mean shape mismatch: {mean.shape}"
            )
        if covariance is not None:
            assert covariance.shape == (self.data_dimension, self.data_dimension), (
                f"Prior covariance shape mismatch: {covariance.shape}"
            )

        self.prior_distribution = torch.distributions.MultivariateNormal(
            prior_mean, prior_cov
        )

    def _predict_velocity_cfg(
        self,
        time: Tensor,
        noisy_data: Tensor,
        context: Tensor | None,
        guidance_scale: float | None = None,
    ) -> Tensor:
        """Predict velocity with Classifier-Free Guidance via batch concatenation.

        Concatenates conditional and unconditional inputs into a single 2B batch,
        runs one forward pass, then linearly combines the results per the CFG
        formula: ``v_cfg = (1 - w) * v_uncond + w * v_cond``.

        Parameters
        ----------
        time : Tensor
            Continuous time in [0, 1]. Shape: (B,) or (B, 1).
        noisy_data : Tensor
            Data points at current time. Shape: (B, data_dim).
        context : Tensor or None
            Conditioning context. Shape: (B, context_dim).
        guidance_scale : float, optional
            CFG scale w. Falls back to ``self.guidance_scale``.

        Returns
        -------
        Tensor
            Guided velocity prediction. Shape: (B, data_dim).
        """
        w = guidance_scale if guidance_scale is not None else self.guidance_scale

        # No context → unconditional prediction (CFG not applicable)
        # w == 1.0 → degenerates to standard conditional prediction
        if context is None or w == 1.0:
            return self.velocity_predictor(time, noisy_data, context)

        B = noisy_data.shape[0]
        device = noisy_data.device

        # Ensure time has shape (B, 1) for concatenation
        t = time.unsqueeze(-1) if time.dim() == 1 else time  # (B, 1)

        # Concatenate [cond, uncond] into a single 2B batch
        x_cat = torch.cat([noisy_data, noisy_data], dim=0)  # (2B, D)
        t_cat = torch.cat([t, t], dim=0)  # (2B, 1)
        ctx_cat = torch.cat([context, context], dim=0)  # (2B, C)

        # cond: mask=True, uncond: mask=False
        context_mask = torch.cat(
            [
                torch.ones(B, dtype=torch.bool, device=device),
                torch.zeros(B, dtype=torch.bool, device=device),
            ],
            dim=0,
        )  # (2B,)

        # Single forward pass
        v_all = self.velocity_predictor(
            t_cat.squeeze(-1), x_cat, ctx_cat, context_mask
        )  # (2B, D)

        # Split and combine
        v_cond, v_uncond = v_all.chunk(2, dim=0)  # each (B, D)
        return (1.0 - w) * v_uncond + w * v_cond

    # =========================================================================
    # Training
    # =========================================================================

    def compute_training_loss(
        self,
        data: Tensor,
        context: Tensor | None = None,
        time_eps: float = DEFAULT_TIME_EPS,
    ) -> Tensor:
        """Compute the flow matching MSE training loss.

        Samples noise x0 from the prior and time t uniformly, then matches
        the predicted velocity to the conditional velocity of the probability
        path.

        Parameters
        ----------
        data : Tensor
            Target data samples (x1). Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning information for conditional generation.
            Shape: (B, context_dim). Default: None.
        time_eps : float, optional
            Small epsilon to avoid boundary issues at t=0 and t=1.
            Default: 1e-5.

        Returns
        -------
        Tensor
            Per-sample MSE loss. Shape: (B,).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        batch_size = data.shape[0]
        device = data.device
        dtype = data.dtype

        # ─── Sample Noise from Prior (x₀) ───
        noise = self.prior_distribution.sample((batch_size,)).to(
            device=device, dtype=dtype
        )

        # ─── Sample Time Uniformly from [ε, 1-ε] ───
        t = torch.rand(
            batch_size,
            1,
            device=device,
            dtype=torch.promote_types(dtype, torch.float32),
        )
        t = t * (1 - 2 * time_eps) + time_eps

        # ─── Get Path Sample x_t and Target Velocity u_t ───
        # Using get_path_sample_and_velocity ensures correct velocity for
        # stochastic paths where velocity depends on the sampled noise
        x_t, target_velocity = self.path.get_path_sample_and_velocity(noise, data, t)

        # ─── Context Dropout for CFG Training ───
        context_mask = None
        if context is not None and self.cond_dropout_prob > 0.0:
            context_mask = (
                torch.rand(batch_size, device=device) >= self.cond_dropout_prob
            )
            # True = keep context, False = drop context

        # ─── Predict Velocity ───
        predicted_velocity = self.velocity_predictor(
            t.squeeze(-1), x_t, context, context_mask
        )

        # ─── Compute MSE Loss ───
        loss = F.mse_loss(predicted_velocity, target_velocity, reduction="none")
        loss = loss.mean(dim=-1)  # (B, D) -> (B,)

        return loss

    # =========================================================================
    # ODE Integration Steps
    # =========================================================================

    def ode_step_euler(
        self,
        x: Tensor,
        t: Tensor,
        dt: float,
        context: Tensor | None = None,
        guidance_scale: float | None = None,
    ) -> Tensor:
        """Perform a single Euler integration step for the flow ODE.

        Parameters
        ----------
        x : Tensor
            Current samples. Shape: (B, data_dim).
        t : Tensor
            Current time. Shape: (B,) or scalar.
        dt : float
            Time step size.
        context : Tensor, optional
            Conditioning information. Shape: (B, context_dim). Default: None.
        guidance_scale : float, optional
            CFG scale for guided sampling. Falls back to ``self.guidance_scale``.

        Returns
        -------
        Tensor
            Updated samples at time t + dt. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        t = t.to(dtype=torch.promote_types(t.dtype, torch.float32))
        velocity = self._predict_velocity_cfg(t, x, context, guidance_scale)
        return x + dt * velocity

    def ode_step_heun(
        self,
        x: Tensor,
        t: Tensor,
        dt: float,
        context: Tensor | None = None,
        guidance_scale: float | None = None,
    ) -> Tensor:
        """Perform a single Heun (RK2) integration step.

        Second-order accurate with 2 function evaluations per step.

        Parameters
        ----------
        x : Tensor
            Current samples. Shape: (B, data_dim).
        t : Tensor
            Current time. Shape: (B,) or scalar.
        dt : float
            Time step size.
        context : Tensor, optional
            Conditioning information. Shape: (B, context_dim). Default: None.
        guidance_scale : float, optional
            CFG scale for guided sampling. Falls back to ``self.guidance_scale``.

        Returns
        -------
        Tensor
            Updated samples at time t + dt. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        t = t.to(dtype=torch.promote_types(t.dtype, torch.float32))
        k1 = self._predict_velocity_cfg(t, x, context, guidance_scale)
        k2 = self._predict_velocity_cfg(t + dt, x + dt * k1, context, guidance_scale)

        return x + (dt / 2) * (k1 + k2)

    def ode_step_rk3(
        self,
        x: Tensor,
        t: Tensor,
        dt: float,
        context: Tensor | None = None,
        guidance_scale: float | None = None,
    ) -> Tensor:
        """Perform a single Runge-Kutta 3rd order (Kutta) integration step.

        Third-order accurate with 3 function evaluations per step.

        Parameters
        ----------
        x : Tensor
            Current samples. Shape: (B, data_dim).
        t : Tensor
            Current time. Shape: (B,) or scalar.
        dt : float
            Time step size.
        context : Tensor, optional
            Conditioning information. Shape: (B, context_dim). Default: None.
        guidance_scale : float, optional
            CFG scale for guided sampling. Falls back to ``self.guidance_scale``.

        Returns
        -------
        Tensor
            Updated samples at time t + dt. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        t = t.to(dtype=torch.promote_types(t.dtype, torch.float32))
        k1 = self._predict_velocity_cfg(t, x, context, guidance_scale)
        k2 = self._predict_velocity_cfg(
            t + dt / 2, x + dt / 2 * k1, context, guidance_scale
        )
        k3 = self._predict_velocity_cfg(
            t + dt, x - dt * k1 + 2 * dt * k2, context, guidance_scale
        )

        return x + (dt / 6) * (k1 + 4 * k2 + k3)

    def ode_step_rk4(
        self,
        x: Tensor,
        t: Tensor,
        dt: float,
        context: Tensor | None = None,
        guidance_scale: float | None = None,
    ) -> Tensor:
        """Perform a single Runge-Kutta 4th order integration step.

        Parameters
        ----------
        x : Tensor
            Current samples. Shape: (B, data_dim).
        t : Tensor
            Current time. Shape: (B,) or scalar.
        dt : float
            Time step size.
        context : Tensor, optional
            Conditioning information. Shape: (B, context_dim). Default: None.
        guidance_scale : float, optional
            CFG scale for guided sampling. Falls back to ``self.guidance_scale``.

        Returns
        -------
        Tensor
            Updated samples at time t + dt. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        t = t.to(dtype=torch.promote_types(t.dtype, torch.float32))
        k1 = self._predict_velocity_cfg(t, x, context, guidance_scale)
        k2 = self._predict_velocity_cfg(
            t + dt / 2, x + dt / 2 * k1, context, guidance_scale
        )
        k3 = self._predict_velocity_cfg(
            t + dt / 2, x + dt / 2 * k2, context, guidance_scale
        )
        k4 = self._predict_velocity_cfg(t + dt, x + dt * k3, context, guidance_scale)

        return x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    def _get_integration_step_fn(self, method: str) -> IntegrationStepFn:
        """Resolve integration method name to callable step function."""
        if method == "euler":
            return self.ode_step_euler
        elif method == "heun":
            return self.ode_step_heun
        elif method == "rk3":
            return self.ode_step_rk3
        elif method == "rk4":
            return self.ode_step_rk4
        else:
            raise ValueError(
                f"Unknown integration method: '{method}'. "
                f"Choose from {self.INTEGRATION_METHODS}"
            )

    # =========================================================================
    # Sampling
    # =========================================================================

    def generate_samples(
        self,
        num_samples: int,
        context: Tensor | None = None,
        num_steps: int = DEFAULT_NUM_STEPS,
        method: str = "euler",
        initial_noise: Tensor | None = None,
        guidance_scale: float | None = None,
    ) -> Tensor:
        """Generate samples by solving the flow ODE from t=0 to t=1.

        Parameters
        ----------
        num_samples : int
            Number of samples to generate.
        context : Tensor, optional
            Context for conditional generation. Shape: (num_samples, ctx_dim).
            Default: None.
        num_steps : int, optional
            Number of integration steps. Default: 100.
        method : str, optional
            Integration method. One of ``'euler'``, ``'heun'``, ``'rk3'``,
            ``'rk4'``. Default: ``'euler'``.
        initial_noise : Tensor, optional
            Pre-specified initial noise instead of sampling from prior.
            Shape: (num_samples, data_dim). Default: None.
        guidance_scale : float, optional
            CFG scale for guided sampling. Falls back to ``self.guidance_scale``.

        Returns
        -------
        Tensor
            Generated samples. Shape: (num_samples, data_dim).

        Raises
        ------
        AssertionError
            If context batch size does not match num_samples.
        ValueError
            If method is not a supported integration method.
        """
        # ─── Determine Device and Dtype ───
        if context is not None:
            device = context.device
            dtype = context.dtype
            assert context.shape[0] == num_samples, (
                f"Context batch size {context.shape[0]} != num_samples {num_samples}"
            )
        else:
            device = next(self.parameters()).device
            dtype = next(self.parameters()).dtype

        # ─── Initialize from Prior ───
        if initial_noise is not None:
            x = initial_noise.to(device=device, dtype=dtype)
        else:
            x = self.prior_distribution.sample((num_samples,)).to(
                device=device, dtype=dtype
            )

        # ─── Get Integration Function ───
        step_fn = self._get_integration_step_fn(method)
        dt = 1.0 / num_steps

        # ─── Integrate from t=0 to t=1 ───
        for i in range(num_steps):
            t = torch.full(
                (num_samples,),
                i * dt,
                device=device,
                dtype=torch.promote_types(dtype, torch.float32),
            )
            x = step_fn(x, t, dt, context, guidance_scale)

        return x

    def generate_samples_with_trajectory(
        self,
        num_samples: int,
        context: Tensor | None = None,
        num_steps: int = DEFAULT_NUM_STEPS,
        method: str = "euler",
        initial_noise: Tensor | None = None,
        guidance_scale: float | None = None,
    ) -> list[Tensor]:
        """Generate samples while recording the full ODE trajectory.

        Parameters
        ----------
        num_samples : int
            Number of samples to generate.
        context : Tensor, optional
            Context for conditional generation. Shape: (num_samples, ctx_dim).
            Default: None.
        num_steps : int, optional
            Number of integration steps. Default: 100.
        method : str, optional
            Integration method. One of ``'euler'``, ``'heun'``, ``'rk3'``,
            ``'rk4'``. Default: ``'euler'``.
        initial_noise : Tensor, optional
            Pre-specified initial noise. Shape: (num_samples, data_dim).
            Default: None.
        guidance_scale : float, optional
            CFG scale for guided sampling. Falls back to ``self.guidance_scale``.

        Returns
        -------
        list of Tensor
            Trajectory tensors at each step. Length = num_steps + 1
            (including initial state). Each tensor has shape (num_samples, data_dim).

        Raises
        ------
        ValueError
            If method is not a supported integration method.
        """
        # ─── Determine Device and Dtype ───
        if context is not None:
            device = context.device
            dtype = context.dtype
        else:
            device = next(self.parameters()).device
            dtype = next(self.parameters()).dtype

        # ─── Initialize from Prior ───
        if initial_noise is not None:
            x = initial_noise.to(device=device, dtype=dtype)
        else:
            x = self.prior_distribution.sample((num_samples,)).to(
                device=device, dtype=dtype
            )

        # ─── Setup ───
        trajectory: list[Tensor] = [x.clone()]
        step_fn = self._get_integration_step_fn(method)
        dt = 1.0 / num_steps

        # ─── Integrate and Record ───
        for i in range(num_steps):
            t = torch.full(
                (num_samples,),
                i * dt,
                device=device,
                dtype=torch.promote_types(dtype, torch.float32),
            )
            x = step_fn(x, t, dt, context, guidance_scale)
            trajectory.append(x.clone())

        return trajectory

    def set_guidance_scale(self, scale: float) -> None:
        """Set default guidance scale for subsequent sampling calls.

        This modifies the instance's default ``guidance_scale``. Per-call
        ``guidance_scale`` parameter takes precedence when provided.

        Parameters
        ----------
        scale : float
            New guidance scale value. Must be >= 0.

        Raises
        ------
        AssertionError
            If scale is negative.
        """
        assert scale >= 0.0, f"guidance_scale must be >= 0, got {scale}"
        self.guidance_scale = scale

    # =========================================================================
    # Density Estimation
    # =========================================================================

    def log_prob(
        self,
        data: Tensor,
        context: Tensor | None = None,
        num_steps: int = DEFAULT_NUM_STEPS,
        method: str = "euler",
    ) -> Tensor:
        """Compute log probability via backward ODE integration.

        Uses the instantaneous change of variables formula:
        log p1(x1) = log p0(x0) - integral_0^1 div(v)(x_t, t) dt.
        Employs the Hutchinson trace estimator for efficient divergence
        computation.

        Parameters
        ----------
        data : Tensor
            Data samples to evaluate. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning information. Shape: (B, context_dim). Default: None.
        num_steps : int, optional
            Number of integration steps. Default: 100.
        method : str, optional
            Integration method. Currently only ``'euler'`` is used for
            backward integration. Default: ``'euler'``.

        Returns
        -------
        Tensor
            Log probability for each sample. Shape: (B,).

        Raises
        ------
        None
            This method does not raise any exceptions.

        Notes
        -----
        Computing exact divergence requires O(D) network evaluations.
        The Hutchinson trace estimator reduces this to O(1) at the cost
        of variance in the estimate.
        """
        batch_size = data.shape[0]
        device = data.device
        dtype = data.dtype

        # ─── Integrate Backward from t=1 to t=0 ───
        x = data.clone()
        log_det = torch.zeros(batch_size, device=device, dtype=dtype)
        dt = -1.0 / num_steps  # Negative for backward integration

        for i in range(num_steps):
            t = torch.full(
                (batch_size,),
                1.0 - i / num_steps,
                device=device,
                dtype=torch.promote_types(dtype, torch.float32),
            )

            # ─── Compute Velocity and Divergence ───
            x = x.requires_grad_(True)
            velocity = self.velocity_predictor(t, x, context)

            # ─── Hutchinson Trace Estimator for Divergence ───
            noise = torch.randn_like(x)
            grad_outputs = torch.autograd.grad(
                outputs=velocity,
                inputs=x,
                grad_outputs=noise,
                create_graph=False,
                retain_graph=False,
            )[0]
            divergence = (grad_outputs * noise).sum(dim=-1)

            # ─── Update Log Determinant ───
            log_det = log_det + (-dt) * divergence

            # ─── Euler Step Backward ───
            x = x.detach() + dt * velocity.detach()

        # ─── Compute Log Prob at t=0 (Prior) ───
        log_prior = self.prior_distribution.log_prob(x)

        return log_prior + log_det


# =============================================================================
# 4. FACTORY FUNCTIONS
# =============================================================================


def create_flow_matching_model(
    data_dimension: int,
    predictor_type: str = "mlp",
    predictor_config: MLPVelocityPredictorConfig
    | DiTVelocityPredictorConfig
    | None = None,
    context_dimension: int | None = None,
    path_type: str = "ot",
    prior_mean: Tensor | None = None,
    prior_covariance: Tensor | None = None,
    cond_dropout_prob: float = 0.0,
    guidance_scale: float = 1.0,
) -> FlowMatching:
    """Create a FlowMatching model with the specified velocity predictor.

    The predictor type and hyper-parameters are controlled through a
    dedicated config object (``MLPVelocityPredictorConfig`` or
    ``DiTVelocityPredictorConfig``). When *predictor_config* is ``None``,
    default configs are used.

    Parameters
    ----------
    data_dimension : int
        Dimension of the data space.
    predictor_type : str, optional
        Velocity predictor architecture. One of ``'mlp'``, ``'dit'``.
        Default: ``'mlp'``.
    predictor_config : MLPVelocityPredictorConfig or DiTVelocityPredictorConfig, optional
        Predictor hyper-parameter config. Must match predictor_type.
        Default: None (uses default config).
    context_dimension : int, optional
        Dimension of optional context features. Default: None.
    path_type : str, optional
        Probability path type. One of ``'ot'``, ``'vp'``, ``'stochastic'``.
        Default: ``'ot'``.
    prior_mean : Tensor, optional
        Mean of prior distribution. Shape: (data_dimension,). Default: zeros.
    prior_covariance : Tensor, optional
        Covariance of prior. Shape: (data_dimension, data_dimension).
        Default: identity.
    cond_dropout_prob : float, optional
        Probability of dropping context per sample during training for CFG. Default: 0.0.
    guidance_scale : float, optional
        CFG scale for inference. 1.0 = no guidance. Default: 1.0.

    Returns
    -------
    FlowMatching
        Configured FlowMatching model instance.

    Raises
    ------
    ValueError
        If predictor_type is not ``'mlp'`` or ``'dit'``, or if predictor_config
        type does not match predictor_type.
    AssertionError
        If predictor_config type is incompatible with predictor_type.
    """
    if predictor_type == "mlp":
        cfg = (
            predictor_config
            if predictor_config is not None
            else MLPVelocityPredictorConfig()
        )
        assert isinstance(cfg, MLPVelocityPredictorConfig), (
            f"predictor_config must be MLPVelocityPredictorConfig for predictor_type='mlp', "
            f"got {type(cfg).__name__}"
        )
        velocity_predictor = ResidualMLPVelocityPredictor(
            data_dimension=data_dimension,
            context_dimension=context_dimension,
            hidden_dimension=cfg.hidden_dimension,
            embedding_dimension=cfg.embedding_dimension,
            num_layers=cfg.num_layers,
            time_embed_dim=cfg.time_embed_dim,
            sinusoidal_time_scale=cfg.sinusoidal_time_scale,
            sinusoidal_freq_base=cfg.sinusoidal_freq_base,
            activation=cfg.activation,
            norm_layer=cfg.norm_layer,
            dropout=cfg.dropout,
        )
    elif predictor_type == "dit":
        cfg = (
            predictor_config
            if predictor_config is not None
            else DiTVelocityPredictorConfig()
        )
        assert isinstance(cfg, DiTVelocityPredictorConfig), (
            f"predictor_config must be DiTVelocityPredictorConfig for predictor_type='dit', "
            f"got {type(cfg).__name__}"
        )
        velocity_predictor = ConditionalDiTVelocityPredictor(
            data_dimension=data_dimension,
            context_dimension=context_dimension,
            num_data_tokens=cfg.num_data_tokens,
            num_condition_tokens=cfg.num_condition_tokens,
            d_model=cfg.d_model,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
            bias=cfg.bias,
        )
    else:
        raise ValueError(
            f"Unknown predictor_type: '{predictor_type}'. Choose from 'mlp', 'dit'"
        )

    return FlowMatching(
        data_dimension=data_dimension,
        velocity_predictor=velocity_predictor,
        path_type=path_type,
        prior_mean=prior_mean,
        prior_covariance=prior_covariance,
        cond_dropout_prob=cond_dropout_prob,
        guidance_scale=guidance_scale,
    )
