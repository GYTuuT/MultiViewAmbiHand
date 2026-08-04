import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .dit_predictor import ConditionalDiTNoisePredictor, DitNoisePredictorConfig
from .mlp_predictor import (
    MLPNoisePredictorConfig,
    NoisePredictor,
    ResidualMLPNoisePredictor,
)


def extract_timestep_values(
    schedule_tensor: Tensor, timesteps: Tensor, target_shape: tuple[int, ...]
) -> Tensor:
    """Extract values from schedule tensor at given timesteps and reshape for broadcasting.

    Parameters
    ----------
    schedule_tensor : Tensor
        Schedule values for all timesteps. Shape: (T,).
    timesteps : Tensor
        Timestep indices to extract. Shape: (B,).
    target_shape : Tuple[int, ...]
        Target shape for broadcasting, used to determine output dimensions.

    Returns
    -------
    Tensor
        Extracted values reshaped for broadcasting. Shape: (B, 1, 1, ...).

    Raises
    ------
    None
        This method does not raise any exceptions.
    """
    batch_size = timesteps.shape[0]
    extracted = schedule_tensor.gather(-1, timesteps)
    return extracted.reshape(
        batch_size, *((1,) * (len(target_shape) - 1))
    )  # (B,) -> (B, 1, ...)


def create_noise_schedule(
    schedule_type: str,
    num_timesteps: int,
    linear_start: float = 1e-4,
    linear_end: float = 2e-2,
    cosine_offset: float = 8e-3,
) -> Tensor:
    """Create beta schedule for diffusion forward process.

    Parameters
    ----------
    schedule_type : str
        Type of schedule. Supported values: 'linear', 'cosine', 'sqrt_linear', 'sqrt'.
    num_timesteps : int
        Number of diffusion timesteps. Must be positive.
    linear_start : float, optional
        Starting value for linear-based schedules. Default: 1e-4.
    linear_end : float, optional
        Ending value for linear-based schedules. Default: 2e-2.
    cosine_offset : float, optional
        Offset parameter for cosine schedule to prevent zero beta at t=0. Default: 8e-3.

    Returns
    -------
    Tensor
        Beta values for each timestep. Shape: (num_timesteps,).

    Raises
    ------
    ValueError
        If schedule_type is not one of the supported types.

    Notes
    -----
    Cosine schedule follows Improved DDPM paper for smoother noise addition.
    """
    if schedule_type == "linear":
        betas = (
            torch.linspace(
                linear_start**0.5,
                linear_end**0.5,
                num_timesteps,
                dtype=torch.float32,
            )
            ** 2
        )
    elif schedule_type == "cosine":
        timesteps = (
            torch.arange(num_timesteps + 1, dtype=torch.float32) / num_timesteps
            + cosine_offset
        )
        alphas = timesteps / (1 + cosine_offset) * torch.pi / 2
        alphas = torch.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = torch.clamp(betas, min=0, max=0.999)
    elif schedule_type == "sqrt_linear":
        betas = torch.linspace(
            linear_start, linear_end, num_timesteps, dtype=torch.float32
        )
    elif schedule_type == "sqrt":
        betas = (
            torch.linspace(
                linear_start, linear_end, num_timesteps, dtype=torch.float32
            )
            ** 0.5
        )
    else:
        raise ValueError(
            f"Unknown schedule '{schedule_type}'. Supported: 'linear', 'cosine', 'sqrt_linear', 'sqrt'"
        )

    return betas


class DiffusionProcess(nn.Module):
    """Diffusion model implementing DDPM and DDIM sampling algorithms.

    Supports custom noise distributions and various sampling strategies
    for generative modeling via denoising.

    Attributes
    ----------
    data_dimension : int
        Dimension of the data space being diffused, default=N/A
    noise_predictor : NoisePredictor
        Network for predicting noise from noisy data and timesteps
    num_timesteps : int
        Total number of diffusion timesteps, default=100
    betas : Tensor
        Per-timestep noise variance, shape=(num_timesteps,)
    alphas : Tensor
        Per-timestep retention factor (1 - beta), shape=(num_timesteps,)
    alphas_cumprod : Tensor
        Cumulative product of alphas, shape=(num_timesteps,)
    sqrt_alphas_cumprod : Tensor
        Square root of cumulative alphas for signal scaling, shape=(num_timesteps,)
    sqrt_one_minus_alphas_cumprod : Tensor
        Square root of (1 - cumulative alphas) for noise scaling, shape=(num_timesteps,)
    sqrt_recip_alphas_cumprod : Tensor
        Square root of reciprocal cumulative alphas for denoising, shape=(num_timesteps,)

    Examples
    --------
    >>> predictor = ResidualMLPNoisePredictor(data_dimension=96)
    >>> diffusion = DiffusionProcess(96, predictor, num_timesteps=100)
    >>> samples = diffusion.generate_samples_ddim(initial_noise)
    """

    # Diffusion schedule buffers
    betas: Tensor
    alphas: Tensor
    alphas_cumprod: Tensor
    sqrt_alphas_cumprod: Tensor
    sqrt_one_minus_alphas_cumprod: Tensor
    sqrt_recip_alphas_cumprod: Tensor
    posterior_mean_coef1: Tensor
    posterior_mean_coef2: Tensor

    def __init__(
        self,
        data_dimension: int,
        noise_predictor: NoisePredictor,
        num_timesteps: int = 100,
        beta_schedule: str = "cosine",
        noise_mean: Tensor | None = None,
        noise_covariance: Tensor | None = None,
        cond_dropout_prob: float = 0.0,
        guidance_scale: float = 1.0,
        clamp_x0_range: float | None = None,
    ) -> None:
        """Initialize DiffusionProcess with noise predictor and schedule.

        Parameters
        ----------
        data_dimension : int
            Dimension of the data space. Must be positive.
        noise_predictor : NoisePredictor
            Model that predicts noise from noisy data and timesteps.
        num_timesteps : int, optional
            Number of diffusion timesteps. Default: 100.
        beta_schedule : str, optional
            Type of beta schedule. Default: 'cosine'.
        noise_mean : Tensor, optional
            Mean of noise distribution. Shape: (data_dimension,). Default: zero vector.
        noise_covariance : Tensor, optional
            Covariance matrix of noise distribution. Shape: (data_dimension, data_dimension).
            Default: identity matrix.
        cond_dropout_prob : float, optional
            Probability of dropping context per sample during training for classifier-free
            guidance. 0.0 = no dropout (no CFG capability). Default: 0.0.
        guidance_scale : float, optional
            Classifier-free guidance scale for inference. 1.0 = no guidance (standard
            conditional prediction). Default: 1.0.
        clamp_x0_range : float, optional
            Clamping range for predicted x_0 during DDPM reverse steps. When set, predicted
            clean data is clamped to [-clamp_x0_range, +clamp_x0_range] before computing
            the posterior mean. Prevents numerical instability with schedules producing
            large betas (e.g., cosine schedule). None = no clamping. Default: None.

        Raises
        ------
        AssertionError
            If noise_mean or noise_covariance shapes do not match data_dimension,
            or if cond_dropout_prob / guidance_scale / clamp_x0_range are out of valid range.
        """
        super().__init__()

        self.data_dimension = data_dimension
        self.noise_predictor = noise_predictor
        self.num_timesteps = num_timesteps

        # Classifier-Free Guidance parameters
        assert 0.0 <= cond_dropout_prob <= 1.0, (
            f"cond_dropout_prob must be in [0, 1], got {cond_dropout_prob}"
        )
        assert guidance_scale >= 0.0, (
            f"guidance_scale must be >= 0, got {guidance_scale}"
        )
        self.cond_dropout_prob = cond_dropout_prob
        self.guidance_scale = guidance_scale

        assert clamp_x0_range is None or clamp_x0_range > 0.0, (
            f"clamp_x0_range must be None or positive, got {clamp_x0_range}"
        )
        self.clamp_x0_range = clamp_x0_range

        # Initialize diffusion schedule
        self._setup_diffusion_schedule(beta_schedule, num_timesteps)

        # Setup noise distribution
        self._setup_noise_distribution(noise_mean, noise_covariance)

    def _setup_diffusion_schedule(
        self, schedule_type: str, num_timesteps: int
    ) -> None:
        """Compute and register diffusion schedule tensors as buffers."""
        betas = create_noise_schedule(schedule_type, num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        # Register all schedule tensors as buffers for proper device handling
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )
        self.register_buffer(
            "sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod)
        )

        # Posterior q(x_{t-1}|x_t, x_0) coefficients
        posterior_mean_coef1 = (
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        posterior_mean_coef2 = (
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        )
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2)

    def _setup_noise_distribution(
        self, mean: Tensor | None, covariance: Tensor | None
    ) -> None:
        """Initialize multivariate normal noise distribution."""
        if mean is not None:
            assert mean.shape == (self.data_dimension,), (
                f"noise_mean shape mismatch: {mean.shape} != ({self.data_dimension},)"
            )
        if covariance is not None:
            assert covariance.shape == (self.data_dimension, self.data_dimension), (
                f"noise_covariance shape mismatch: {covariance.shape} != ({self.data_dimension}, {self.data_dimension})"
            )

        noise_mean = mean if mean is not None else torch.zeros(self.data_dimension)
        noise_cov = (
            covariance if covariance is not None else torch.eye(self.data_dimension)
        )
        self.noise_distribution = torch.distributions.MultivariateNormal(
            noise_mean, noise_cov
        )

    def _predict_noise_cfg(
        self,
        timesteps: Tensor,
        noisy_data: Tensor,
        context: Tensor | None,
        guidance_scale: float | None = None,
    ) -> Tensor:
        """Predict noise with Classifier-Free Guidance via batch concatenation.

        Concatenates conditional and unconditional inputs into a single 2B batch,
        runs one forward pass, then linearly combines the results per the CFG
        formula: ``eps_cfg = (1 - w) * eps_uncond + w * eps_cond``.

        Parameters
        ----------
        timesteps : Tensor
            Current timestep indices. Shape: (B,).
        noisy_data : Tensor
            Noisy data. Shape: (B, data_dim).
        context : Tensor or None
            Conditioning context. Shape: (B, context_dim).
        guidance_scale : float, optional
            CFG scale w. Falls back to ``self.guidance_scale``.

        Returns
        -------
        Tensor
            Guided noise prediction. Shape: (B, data_dim).
        """
        w = guidance_scale if guidance_scale is not None else self.guidance_scale

        # No context → unconditional prediction (CFG not applicable)
        # w == 1.0 → degenerates to standard conditional prediction
        if context is None or w == 1.0:
            return self.predict_noise(timesteps, noisy_data, context)

        B = noisy_data.shape[0]
        device = noisy_data.device

        # Concatenate [cond, uncond] into a single 2B batch
        x_cat = torch.cat([noisy_data, noisy_data], dim=0)  # (2B, D)
        t_cat = torch.cat([timesteps, timesteps], dim=0)  # (2B,)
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
        eps_all = self.noise_predictor(
            t_cat, x_cat, ctx_cat, context_mask
        )  # (2B, D)

        # Split and combine
        eps_cond, eps_uncond = eps_all.chunk(2, dim=0)  # each (B, D)
        return (1.0 - w) * eps_uncond + w * eps_cond

    def predict_noise(
        self,
        timesteps: Tensor,
        noisy_data: Tensor,
        context: Tensor | None = None,
        context_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict noise using the noise predictor model.

        Parameters
        ----------
        timesteps : Tensor
            Timestep indices. Shape: (B,).
        noisy_data : Tensor
            Noisy data at given timesteps. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning context for conditional generation. Shape: (B, context_dim).
        context_mask : Tensor, optional
            Boolean mask for classifier-free guidance. Shape: (B,).
            True = use context, False = ignore context. None = no masking.

        Returns
        -------
        Tensor
            Predicted noise. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return self.noise_predictor(timesteps, noisy_data, context, context_mask)

    def add_noise_to_clean_data(
        self, timesteps: Tensor, clean_data: Tensor, noise: Tensor | None = None
    ) -> Tensor:
        """Add noise to clean data according to diffusion schedule (forward process).

        Implements the closed-form forward diffusion: q(x_t|x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1-alpha_bar_t) * I)

        Parameters
        ----------
        timesteps : Tensor
            Timestep indices indicating noise level. Shape: (B,).
        clean_data : Tensor
            Clean data at timestep 0. Shape: (B, data_dim).
        noise : Tensor, optional
            Pre-generated noise to add. Shape: (B, data_dim). If None, samples from noise distribution.

        Returns
        -------
        Tensor
            Noisy data at specified timesteps. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        batch_size = clean_data.shape[0]

        sqrt_alpha_cumprod = extract_timestep_values(
            self.sqrt_alphas_cumprod, timesteps, clean_data.shape
        )
        sqrt_one_minus_alpha_cumprod = extract_timestep_values(
            self.sqrt_one_minus_alphas_cumprod, timesteps, clean_data.shape
        )

        if noise is None:
            noise = self.noise_distribution.sample((batch_size,))
        noise = noise.to(device=clean_data.device, dtype=clean_data.dtype)

        return (
            sqrt_alpha_cumprod * clean_data + sqrt_one_minus_alpha_cumprod * noise
        )  # (B, D) + (B, D) -> (B, D)

    def compute_training_loss(
        self, clean_data: Tensor, context: Tensor | None = None
    ) -> Tensor:
        """Compute training loss as MSE between predicted and actual noise.

        Parameters
        ----------
        clean_data : Tensor
            Clean data samples from training distribution. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning context for conditional generation. Shape: (B, context_dim).

        Returns
        -------
        Tensor
            Per-sample MSE loss. Shape: (B,).

        Raises
        ------
        None
            This method does not raise any exceptions.

        Notes
        -----
        Samples random timesteps uniformly and applies the standard DDPM training objective.
        """
        batch_size = clean_data.shape[0]

        # Generate context dropout mask for classifier-free guidance training
        context_mask = None
        if context is not None and self.cond_dropout_prob > 0.0:
            context_mask = (
                torch.rand(batch_size, device=clean_data.device)
                >= self.cond_dropout_prob
            )
            # True = keep context, False = drop context

        # Sample random timesteps uniformly
        timesteps = torch.randint(
            0, self.num_timesteps, (batch_size,), device=clean_data.device
        )

        # Generate noise and create noisy samples
        actual_noise = self.noise_distribution.sample((batch_size,)).to(
            device=clean_data.device, dtype=clean_data.dtype
        )
        noisy_data = self.add_noise_to_clean_data(
            timesteps, clean_data, actual_noise
        )

        # Predict noise and compute loss
        predicted_noise = self.predict_noise(
            timesteps, noisy_data, context, context_mask
        )
        loss_per_sample = F.mse_loss(
            predicted_noise, actual_noise, reduction="none"
        ).mean(dim=-1)  # (B, D) -> (B,)

        return loss_per_sample

    def reverse_diffusion_step_ddpm(
        self,
        timesteps: Tensor,
        noisy_data: Tensor,
        context: Tensor | None = None,
        guidance_scale: float | None = None,
    ) -> Tensor:
        """Perform single DDPM reverse diffusion step from current to previous timestep.

        Parameters
        ----------
        timesteps : Tensor
            Current timestep indices. Shape: (B,).
        noisy_data : Tensor
            Noisy data at current timesteps. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning context. Shape: (B, context_dim).
        guidance_scale : float, optional
            CFG scale for guided sampling. Falls back to ``self.guidance_scale``.

        Returns
        -------
        Tensor
            Data at previous timestep (t-1). Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.

        Notes
        -----
        Adds stochastic noise for t > 0; final step (t=0) is deterministic.
        Uses the posterior coefficient form with optional x_0 clamping for
        numerical stability with aggressive noise schedules (e.g., cosine).
        """
        batch_size = noisy_data.shape[0]

        # Extract schedule values for current timestep
        sqrt_alpha_cumprod = extract_timestep_values(
            self.sqrt_alphas_cumprod, timesteps, noisy_data.shape
        )
        sqrt_one_minus_alpha_cumprod = extract_timestep_values(
            self.sqrt_one_minus_alphas_cumprod, timesteps, noisy_data.shape
        )
        coef1 = extract_timestep_values(
            self.posterior_mean_coef1, timesteps, noisy_data.shape
        )
        coef2 = extract_timestep_values(
            self.posterior_mean_coef2, timesteps, noisy_data.shape
        )
        beta = extract_timestep_values(self.betas, timesteps, noisy_data.shape)

        # Predict noise
        predicted_noise = self._predict_noise_cfg(
            timesteps, noisy_data, context, guidance_scale
        )

        # Predict x_0 (clean data estimate)
        predicted_x0 = (
            noisy_data - sqrt_one_minus_alpha_cumprod * predicted_noise
        ) / sqrt_alpha_cumprod

        # Clamp predicted x_0 for numerical stability
        if self.clamp_x0_range is not None:
            predicted_x0 = predicted_x0.clamp(
                -self.clamp_x0_range, self.clamp_x0_range
            )

        # Compute posterior mean: mu = coef1 * x_0_pred + coef2 * x_t
        posterior_mean = coef1 * predicted_x0 + coef2 * noisy_data

        # Add noise for non-final timesteps (stochastic sampling)
        noise_scale = beta.sqrt()
        random_noise = self.noise_distribution.sample((batch_size,)).to(
            device=noisy_data.device, dtype=noisy_data.dtype
        )

        # Only add noise where timestep > 0
        is_not_final_step = (
            (timesteps > 0).float().view(-1, *([1] * (len(noisy_data.shape) - 1)))
        )  # (B,) -> (B, 1, ...)
        previous_data = (
            posterior_mean + noise_scale * random_noise * is_not_final_step
        )

        return previous_data

    def reverse_diffusion_step_ddim(
        self,
        current_timesteps: Tensor,
        previous_timesteps: Tensor,
        noisy_data: Tensor,
        context: Tensor | None = None,
        eta: float = 0.0,
        guidance_scale: float | None = None,
    ) -> Tensor:
        """Perform single DDIM reverse diffusion step with controllable stochasticity.

        Parameters
        ----------
        current_timesteps : Tensor
            Current timestep indices. Shape: (B,).
        previous_timesteps : Tensor
            Target previous timestep indices (can skip steps). Shape: (B,).
        noisy_data : Tensor
            Noisy data at current timesteps. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning context. Shape: (B, context_dim).
        eta : float, optional
            Stochasticity parameter in [0, 1]. Default: 0.0.
            eta=0 gives deterministic sampling; eta=1 recovers DDPM.
        guidance_scale : float, optional
            CFG scale for guided sampling. Falls back to ``self.guidance_scale``.

        Returns
        -------
        Tensor
            Data at previous timestep. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.

        Notes
        -----
        DDIM enables accelerated sampling by skipping timesteps while maintaining sample quality.
        """
        batch_size = noisy_data.shape[0]

        # Extract schedule values
        alpha_cumprod_current = extract_timestep_values(
            self.alphas_cumprod, current_timesteps, noisy_data.shape
        )
        sqrt_alpha_cumprod_current = extract_timestep_values(
            self.sqrt_alphas_cumprod, current_timesteps, noisy_data.shape
        )
        sqrt_one_minus_alpha_cumprod_current = extract_timestep_values(
            self.sqrt_one_minus_alphas_cumprod, current_timesteps, noisy_data.shape
        )

        alpha_cumprod_previous = extract_timestep_values(
            self.alphas_cumprod, previous_timesteps, noisy_data.shape
        )
        sqrt_alpha_cumprod_previous = extract_timestep_values(
            self.sqrt_alphas_cumprod, previous_timesteps, noisy_data.shape
        )

        # Calculate variance for stochastic sampling
        variance = (
            eta
            * (
                (1.0 - alpha_cumprod_previous)
                / (1.0 - alpha_cumprod_current)
                * (1.0 - alpha_cumprod_current / alpha_cumprod_previous)
            ).sqrt()
        )  # (B, 1, ...)

        # Predict noise and estimate clean data
        predicted_noise = self._predict_noise_cfg(
            current_timesteps, noisy_data, context, guidance_scale
        )
        predicted_clean_data = (
            noisy_data - sqrt_one_minus_alpha_cumprod_current * predicted_noise
        ) / sqrt_alpha_cumprod_current  # (B, D)

        # Compute direction pointing towards noisy data
        direction_to_noise = (
            1.0 - alpha_cumprod_previous - variance**2
        ).sqrt() * predicted_noise

        # Add stochastic noise if eta > 0
        random_noise = (
            self.noise_distribution.sample((batch_size,)).to(
                device=noisy_data.device, dtype=noisy_data.dtype
            )
            if eta > 0
            else 0.0
        )

        previous_data = (
            sqrt_alpha_cumprod_previous * predicted_clean_data
            + direction_to_noise
            + variance * random_noise
        )

        return previous_data

    def generate_samples_ddpm(
        self,
        initial_noise: Tensor,
        context: Tensor | None = None,
        guidance_scale: float | None = None,
    ) -> Tensor:
        """Generate samples using full DDPM reverse diffusion process.

        Parameters
        ----------
        initial_noise : Tensor
            Random noise to start generation. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning context for conditional generation. Shape: (B, context_dim).
        guidance_scale : float, optional
            CFG scale for guided sampling. Falls back to ``self.guidance_scale``.

        Returns
        -------
        Tensor
            Generated clean samples. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.

        Notes
        -----
        Runs all num_timesteps reverse steps; use DDIM for faster sampling.
        """
        batch_size = initial_noise.shape[0]
        device = initial_noise.device

        current_data = initial_noise
        for timestep_idx in reversed(range(self.num_timesteps)):
            timesteps = torch.full(
                (batch_size,), timestep_idx, dtype=torch.long, device=device
            )
            current_data = self.reverse_diffusion_step_ddpm(
                timesteps, current_data, context, guidance_scale
            )

        return current_data

    def generate_samples_ddim(
        self,
        initial_noise: Tensor,
        context: Tensor | None = None,
        step_size: int = 10,
        eta: float = 0.0,
        guidance_scale: float | None = None,
    ) -> Tensor:
        """Generate samples using accelerated DDIM sampling with step skipping.

        Parameters
        ----------
        initial_noise : Tensor
            Random noise to start generation. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning context for conditional generation. Shape: (B, context_dim).
        step_size : int, optional
            Number of timesteps to skip between reverse steps. Default: 10.
            Larger values = faster but potentially lower quality.
        eta : float, optional
            Stochasticity parameter. Default: 0.0 (deterministic).
        guidance_scale : float, optional
            CFG scale for guided sampling. Falls back to ``self.guidance_scale``.

        Returns
        -------
        Tensor
            Generated clean samples. Shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        batch_size = initial_noise.shape[0]
        device = initial_noise.device

        # Create sampling schedule
        sampling_timesteps = list(range(0, self.num_timesteps, step_size))[::-1]
        if sampling_timesteps[-1] != 0:
            sampling_timesteps.append(0)  # Ensure we end at timestep 0

        current_data = initial_noise
        for i in range(len(sampling_timesteps) - 1):
            current_t = torch.full(
                (batch_size,), sampling_timesteps[i], dtype=torch.long, device=device
            )
            previous_t = torch.full(
                (batch_size,),
                sampling_timesteps[i + 1],
                dtype=torch.long,
                device=device,
            )
            current_data = self.reverse_diffusion_step_ddim(
                current_t,
                previous_t,
                current_data,
                context,
                eta,
                guidance_scale=guidance_scale,
            )

        return current_data

    def generate_samples_ddpm_with_trajectory(
        self,
        initial_noise: Tensor,
        context: Tensor | None = None,
        guidance_scale: float | None = None,
    ) -> list[Tensor]:
        """Generate samples with DDPM while recording the complete denoising trajectory.

        Parameters
        ----------
        initial_noise : Tensor
            Random noise to start generation. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning context for conditional generation. Shape: (B, context_dim).
        guidance_scale : float, optional
            CFG scale for guided sampling. Falls back to ``self.guidance_scale``.

        Returns
        -------
        List[Tensor]
            List of tensors from initial noise to final sample.
            Length: num_timesteps + 1, each tensor shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        batch_size = initial_noise.shape[0]
        device = initial_noise.device

        current_data = initial_noise
        trajectory = [current_data.clone()]

        for timestep_idx in reversed(range(self.num_timesteps)):
            timesteps = torch.full(
                (batch_size,), timestep_idx, dtype=torch.long, device=device
            )
            current_data = self.reverse_diffusion_step_ddpm(
                timesteps, current_data, context, guidance_scale
            )
            trajectory.append(current_data.clone())

        return trajectory

    def generate_samples_ddim_with_trajectory(
        self,
        initial_noise: Tensor,
        context: Tensor | None = None,
        step_size: int = 10,
        eta: float = 0.0,
        guidance_scale: float | None = None,
    ) -> list[Tensor]:
        """Generate samples with DDIM while recording the denoising trajectory.

        Parameters
        ----------
        initial_noise : Tensor
            Random noise to start generation. Shape: (B, data_dim).
        context : Tensor, optional
            Conditioning context for conditional generation. Shape: (B, context_dim).
        step_size : int, optional
            Number of timesteps to skip between reverse steps. Default: 10.
        eta : float, optional
            Stochasticity parameter. Default: 0.0 (deterministic).
        guidance_scale : float, optional
            CFG scale for guided sampling. Falls back to ``self.guidance_scale``.

        Returns
        -------
        List[Tensor]
            List of tensors from initial noise to final sample.
            Length depends on step_size, each tensor shape: (B, data_dim).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        batch_size = initial_noise.shape[0]
        device = initial_noise.device

        sampling_timesteps = list(range(0, self.num_timesteps, step_size))[::-1]
        if sampling_timesteps[-1] != 0:
            sampling_timesteps.append(0)

        current_data = initial_noise
        trajectory = [current_data.clone()]

        for i in range(len(sampling_timesteps) - 1):
            current_t = torch.full(
                (batch_size,), sampling_timesteps[i], dtype=torch.long, device=device
            )
            previous_t = torch.full(
                (batch_size,),
                sampling_timesteps[i + 1],
                dtype=torch.long,
                device=device,
            )
            current_data = self.reverse_diffusion_step_ddim(
                current_t,
                previous_t,
                current_data,
                context,
                eta,
                guidance_scale=guidance_scale,
            )
            trajectory.append(current_data.clone())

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
    # Factory Function
    # =========================================================================


def create_diffusion_model(
    data_dimension: int,
    predictor_type: str = "mlp",
    predictor_config: MLPNoisePredictorConfig
    | DitNoisePredictorConfig
    | None = None,
    context_dimension: int | None = None,
    num_timesteps: int = 100,
    beta_schedule: str = "cosine",
    noise_mean: Tensor | None = None,
    noise_covariance: Tensor | None = None,
    cond_dropout_prob: float = 0.0,
    guidance_scale: float = 1.0,
    clamp_x0_range: float | None = None,
) -> DiffusionProcess:
    """Factory function to create a DiffusionProcess model.

    The predictor type and its hyper-parameters are controlled through
    a dedicated config object (:class:`MLPNoisePredictorConfig` or
    :class:`DitNoisePredictorConfig`).  When *predictor_config* is ``None``,
    default configs are used.

    Parameters
    ----------
    data_dimension : int
        Dimension of the data space.
    predictor_type : str
        Type of noise predictor – ``'mlp'`` or ``'dit'``.
    predictor_config : MLPNoisePredictorConfig or DitNoisePredictorConfig, optional
        Predictor hyper-parameter config.  ``None`` => defaults.
    context_dimension : int, optional
        Dimension of optional context features.
    num_timesteps : int
        Number of diffusion timesteps.
    beta_schedule : str
        Type of beta schedule (``'linear'``, ``'cosine'``, ``'sqrt_linear'``, ``'sqrt'``).
    noise_mean : Tensor, optional
        Mean of noise distribution. Shape: (data_dimension,). Default: zero vector.
    noise_covariance : Tensor, optional
        Covariance of noise distribution. Shape: (data_dimension, data_dimension). Default: identity matrix.
    cond_dropout_prob : float, optional
        Probability of dropping context per sample during training for CFG. Default: 0.0.
    guidance_scale : float, optional
        CFG scale for inference. 1.0 = no guidance. Default: 1.0.
    clamp_x0_range : float, optional
        Clamping range for predicted x_0 during DDPM reverse steps. None = no clamping.
        Recommended when using cosine schedule. Default: None.

    Returns
    -------
    DiffusionProcess
        Configured DiffusionProcess model.

    Raises
    ------
    AssertionError
        If predictor_config type does not match predictor_type.
    ValueError
        If predictor_type is not 'mlp' or 'dit'.
    """

    if predictor_type == "mlp":
        cfg = (
            predictor_config
            if predictor_config is not None
            else MLPNoisePredictorConfig()
        )
        assert isinstance(cfg, MLPNoisePredictorConfig), (
            f"predictor_config must be MLPNoisePredictorConfig for predictor_type='mlp', "
            f"got {type(cfg).__name__}"
        )
        noise_predictor = ResidualMLPNoisePredictor(
            data_dimension=data_dimension,
            context_dimension=context_dimension,
            hidden_dimension=cfg.hidden_dimension,
            embedding_dimension=cfg.embedding_dimension,
            num_layers=cfg.num_layers,
            num_timesteps=cfg.num_timesteps,
            time_embed_dim=cfg.time_embed_dim,
            sinusoidal_freq_base=cfg.sinusoidal_freq_base,
            activation=cfg.activation,
            norm_layer=cfg.norm_layer,
            dropout=cfg.dropout,
        )
    elif predictor_type == "dit":
        cfg = (
            predictor_config
            if predictor_config is not None
            else DitNoisePredictorConfig()
        )
        assert isinstance(cfg, DitNoisePredictorConfig), (
            f"predictor_config must be DitNoisePredictorConfig for predictor_type='dit', "
            f"got {type(cfg).__name__}"
        )
        noise_predictor = ConditionalDiTNoisePredictor(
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
            num_timesteps=cfg.num_timesteps,
        )
    else:
        raise ValueError(
            f"Unknown predictor_type: '{predictor_type}'. Choose from 'mlp', 'dit'"
        )

    return DiffusionProcess(
        data_dimension=data_dimension,
        noise_predictor=noise_predictor,
        num_timesteps=num_timesteps,
        beta_schedule=beta_schedule,
        noise_mean=noise_mean,
        noise_covariance=noise_covariance,
        cond_dropout_prob=cond_dropout_prob,
        guidance_scale=guidance_scale,
        clamp_x0_range=clamp_x0_range,
    )
