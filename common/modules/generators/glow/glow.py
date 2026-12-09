"""
Flow-level distributions and Glow model assembly.
"""

from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .base import (
    Distribution,
    Transform,
    merge_leading_dims,
    repeat_rows,
    split_leading_dim,
    sum_except_batch,
)
from .transforms import (
    ActNorm,
    AdditiveCouplingTransform,
    AffineCouplingTransform,
    CompositeTransform,
    LULinear,
    ResidualNet,
)


class Gaussian(Distribution):
    """Standard multivariate Gaussian with diagonal covariance.

    Attributes
    ----------
    _shape : torch.Size
        Event shape of random variables, shape=N/A, default=N/A
    _mu : Tensor
        Mean scalar parameter, shape=(), default=0.0
    _sigma : Tensor
        Standard deviation scalar parameter, shape=(), default=1.0
    _log_p_const : Tensor
        Precomputed log probability constant, shape=(), default=N/A

    Examples
    --------
    >>> dist = Gaussian(shape=[4], mu=0.0, sigma=1.0)
    >>> samples = dist.sample(2)
    """

    _shape: torch.Size
    _mu: Tensor
    _sigma: Tensor
    _log_p_const: Tensor

    def __init__(
        self, shape: list[int] | tuple[int, ...], mu: float = 0.0, sigma: float = 1.0
    ) -> None:
        """Initialize Gaussian.

        Parameters
        ----------
        shape : Union[List[int], Tuple[int, ...]]
            Event shape of the distribution.
        mu : float, optional
            Mean of the Gaussian. Default: 0.0.
        sigma : float, optional
            Standard deviation. Must be positive. Default: 1.0.

        Raises
        ------
        ValueError
            If sigma is not positive.
        """
        super().__init__()
        self._shape = torch.Size(shape)
        if not (sigma > 0):
            raise ValueError("Standard deviation (sigma) must be positive.")

        self.register_buffer("_mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("_sigma", torch.tensor(sigma, dtype=torch.float32))
        self.register_buffer(
            "_log_p_const",
            torch.tensor(-0.5 * np.log(2 * np.pi), dtype=torch.float32),
        )

    def _event_shape(self, context: Tensor | None = None) -> torch.Size:
        """Return the event shape of this distribution."""
        return self._shape

    def _sample(self, num_samples: int, context: Tensor | None = None) -> Tensor:
        """Draw random samples from the Gaussian."""
        device = self._mu.device

        if context is None:
            samples_shape = (num_samples,) + self._shape
        else:
            samples_shape = (context.shape[0], num_samples) + self._shape

        return (
            torch.randn(samples_shape, device=device, dtype=self._mu.dtype)
            * self.std_val
            + self.mean_val
        )

    def _log_prob(self, inputs: Tensor, context: Tensor | None = None) -> Tensor:
        """Evaluate log probability density of inputs."""
        if inputs.shape[1:] != self._shape:
            raise ValueError(
                f"Expected input event shape {self._shape}, got {inputs.shape[1:]} "
                f"from overall input shape {inputs.shape}"
            )

        log_prob_val_per_dim = (
            self._log_p_const
            - torch.log(self.std_val)
            - 0.5 * (((inputs - self.mean_val) / self.std_val) ** 2)
        )
        return sum_except_batch(log_prob_val_per_dim, num_batch_dims=1)

    def _mean(self, context: Tensor | None = None) -> Tensor:
        """Compute mean tensor, optionally batched."""
        mean_tensor = torch.full(
            self._shape, self.mean_val.item(), device=self._mu.device
        )
        if context is None:
            return mean_tensor
        return mean_tensor.unsqueeze(0).expand(context.shape[0], *self._shape)
        # Shape: (batch, *event_shape)

    @property
    def mean_val(self) -> Tensor:
        """Return the scalar mean parameter.

        Parameters
        ----------
        None
            This property takes no parameters.

        Returns
        -------
        Tensor
            Mean value. Shape: ().

        Raises
        ------
        None
            This property does not raise any exceptions.
        """
        return self._mu

    @property
    def std_val(self) -> Tensor:
        """Return the scalar standard deviation parameter.

        Parameters
        ----------
        None
            This property takes no parameters.

        Returns
        -------
        Tensor
            Standard deviation value. Shape: ().

        Raises
        ------
        None
            This property does not raise any exceptions.
        """
        return self._sigma

    @property
    def std(self) -> Tensor:
        """Return a tensor filled with the standard deviation.

        Parameters
        ----------
        None
            This property takes no parameters.

        Returns
        -------
        Tensor
            Standard deviation broadcastable to event shape. Shape: (*event_shape,).

        Raises
        ------
        None
            This property does not raise any exceptions.
        """
        return torch.full(
            self._shape, self.std_val.item(), device=self._sigma.device
        )


class Flow(Distribution):
    """Generic normalizing flow distribution.

    Attributes
    ----------
    _transform : Transform
        Composed invertible transformation, shape=N/A, default=N/A
    _distribution : Distribution
        Base latent distribution, shape=N/A, default=N/A
    _embedding_net : nn.Module
        Optional context embedding network, shape=N/A, default=nn.Identity()

    Examples
    --------
    >>> flow = Flow(transform=CompositeTransform([]), distribution=Gaussian([2]))
    >>> samples = flow.sample(4)
    """

    _transform: Transform
    _distribution: Distribution
    _embedding_net: nn.Module

    def __init__(
        self,
        transform: Transform,
        distribution: Distribution,
        embedding_net: nn.Module | None = None,
    ) -> None:
        """Initialize Flow.

        Parameters
        ----------
        transform : Transform
            Invertible transformation composing the flow.
        distribution : Distribution
            Base distribution in the latent space.
        embedding_net : nn.Module, optional
            Optional network to embed context vectors. Default: None.

        Raises
        ------
        None
            This constructor does not raise any exceptions.
        """
        super().__init__()
        self._transform = transform
        self._distribution = distribution
        self._embedding_net = (
            embedding_net if embedding_net is not None else nn.Identity()
        )

    def _event_shape(self, context: Tensor | None = None) -> torch.Size:
        """Delegate event shape to the base distribution."""
        return self._distribution._event_shape(context)

    def _log_prob(self, inputs: Tensor, context: Tensor | None = None) -> Tensor:
        """Compute log probability under the flow model."""
        embedded_context = (
            self._embedding_net(context) if context is not None else None
        )
        noise, logabsdet_transform = self._transform.forward(
            inputs, context=embedded_context
        )
        log_prob_noise = self._distribution.log_prob(noise, context=embedded_context)
        return log_prob_noise + logabsdet_transform

    def _sample(self, num_samples: int, context: Tensor | None = None) -> Tensor:
        """Draw noise and invert through the transform."""
        embedded_context = (
            self._embedding_net(context) if context is not None else None
        )
        noise = self._distribution.sample(num_samples, context=embedded_context)

        if embedded_context is not None:
            noise_for_transform = merge_leading_dims(noise, num_dims=2)
            # (batch, num_samples, *event_shape) -> (batch*num_samples, *event_shape)
            context_for_transform = repeat_rows(
                embedded_context, num_reps=num_samples
            )
            # (batch, context_features) -> (batch*num_samples, context_features)
        else:
            noise_for_transform = noise
            context_for_transform = None

        samples, _ = self._transform.inverse(
            noise_for_transform, context=context_for_transform
        )

        if embedded_context is not None:
            samples = split_leading_dim(
                samples, shape=(embedded_context.shape[0], num_samples)
            )
            # (batch*num_samples, *event_shape) -> (batch, num_samples, *event_shape)

        return samples

    def sample_and_log_prob(  # type: ignore[override]
        self,
        num_samples: int,
        noise: Tensor | None = None,
        context: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Generate samples and their log probabilities under an explicit noise-shape contract.

        If context is None, noise must be None or have shape
        (num_samples, *event_shape). If context has batch size B,
        noise must be None or have shape (B, num_samples, *event_shape).

        Parameters
        ----------
        num_samples : int
            Number of samples to generate. Must be positive.
        noise : Optional[Tensor], optional
            Predefined noise to invert instead of sampling. Default: None.
        context : Optional[Tensor], optional
            Conditioning context for conditional generation. Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor, Tensor]
            Generated samples, log probabilities, and the noise tensor.
            Samples shape: (num_samples, *event_shape) or (batch, num_samples, *event_shape).
            Log probabilities shape: (num_samples,) or (batch, num_samples).
            Noise shape: (num_samples, *event_shape) or (batch, num_samples, *event_shape).

        Raises
        ------
        TypeError
            If num_samples is not a positive integer.
        ValueError
            If the provided noise shape does not match the expected contract.
        """
        if not (isinstance(num_samples, int) and num_samples > 0):
            raise TypeError("Number of samples must be a positive integer.")

        embedded_context = (
            self._embedding_net(context) if context is not None else None
        )
        event_shape = self._event_shape(embedded_context)

        if noise is None:
            current_noise, log_prob_noise = self._distribution.sample_and_log_prob(
                num_samples, context=embedded_context
            )
        else:
            current_noise = torch.as_tensor(
                noise,
                device=self._get_device(),
                dtype=torch.get_default_dtype()
                if not noise.is_floating_point()
                else noise.dtype,
            )
            self._validate_noise_shape(
                current_noise, num_samples, event_shape, embedded_context
            )

            if embedded_context is None:
                log_prob_noise = self._distribution.log_prob(
                    current_noise, context=None
                )
            else:
                noise_flat = merge_leading_dims(current_noise, num_dims=2)
                # (batch, num_samples, *event_shape) -> (batch*num_samples, *event_shape)
                context_flat = repeat_rows(embedded_context, num_reps=num_samples)
                # (batch, context_features) -> (batch*num_samples, context_features)
                log_prob_noise_flat = self._distribution.log_prob(
                    noise_flat, context=context_flat
                )
                log_prob_noise = split_leading_dim(
                    log_prob_noise_flat,
                    shape=(embedded_context.shape[0], num_samples),
                )
                # (batch*num_samples,) -> (batch, num_samples)

        if embedded_context is None:
            samples, logabsdet_inverse_transform = self._transform.inverse(
                current_noise, context=None
            )
            final_log_prob = log_prob_noise - logabsdet_inverse_transform
            return samples, final_log_prob, current_noise

        noise_flat = merge_leading_dims(current_noise, num_dims=2)
        # (batch, num_samples, *event_shape) -> (batch*num_samples, *event_shape)
        context_flat = repeat_rows(embedded_context, num_reps=num_samples)
        # (batch, context_features) -> (batch*num_samples, context_features)
        samples_flat, logabsdet_inverse_transform_flat = self._transform.inverse(
            noise_flat, context=context_flat
        )

        samples = split_leading_dim(
            samples_flat, shape=(embedded_context.shape[0], num_samples)
        )
        # (batch*num_samples, *event_shape) -> (batch, num_samples, *event_shape)
        logabsdet_inverse_transform = split_leading_dim(
            logabsdet_inverse_transform_flat,
            shape=(embedded_context.shape[0], num_samples),
        )
        # (batch*num_samples,) -> (batch, num_samples)
        final_log_prob = log_prob_noise - logabsdet_inverse_transform
        return samples, final_log_prob, current_noise

    @staticmethod
    def _validate_noise_shape(
        noise: Tensor,
        num_samples: int,
        event_shape: torch.Size,
        context: Tensor | None,
    ) -> None:
        """Validate noise shape against sampling contract."""
        if context is None:
            expected_shape = (num_samples,) + tuple(event_shape)
        else:
            expected_shape = (context.shape[0], num_samples) + tuple(event_shape)

        if tuple(noise.shape) != expected_shape:
            raise ValueError(
                f"Invalid noise shape {tuple(noise.shape)}. Expected {expected_shape}."
            )

    def transform_to_noise(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> Tensor:
        """Encode data into latent noise via the forward transform.

        Parameters
        ----------
        inputs : Tensor
            Data to encode into noise space. Shape: (batch, *event_shape).
        context : Optional[Tensor], optional
            Conditioning context. Default: None.

        Returns
        -------
        Tensor
            Latent noise tensor. Shape: (batch, *event_shape).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        embedded_context = (
            self._embedding_net(context) if context is not None else None
        )
        noise, _ = self._transform.forward(inputs, context=embedded_context)
        return noise

    def _get_device(self) -> torch.device:
        """Infer device from transform parameters."""
        if self._transform is not None and hasattr(self._transform, "dummy_buffer"):
            try:
                return next(self._transform.parameters()).device
            except StopIteration:
                try:
                    return next(self._transform.buffers()).device
                except StopIteration:
                    pass

        if self._distribution is not None:
            return self._distribution._get_device()

        return super()._get_device()


class Glow(Flow):
    """Glow model assembled from ActNorm, LULinear and coupling transforms.

    Attributes
    ----------
    _transform : CompositeTransform
        Stacked invertible flow layers, shape=N/A, default=N/A
    _distribution : Gaussian
        Isotropic Gaussian base distribution, shape=N/A, default=N/A
    _embedding_net : nn.Module
        Context embedding network, shape=N/A, default=nn.Identity()

    Examples
    --------
    >>> glow = Glow(features=8, hidden_features=64, num_layers=4)
    >>> samples = glow.sample(10)
    """

    def __init__(
        self,
        features: int,
        hidden_features: int,
        context_features: int | None = None,
        num_layers: int = 4,
        num_blocks_per_layer: int = 2,
        activation: Callable[[Tensor], Tensor] = F.leaky_relu,
        dropout_probability: float = 0.25,
        batch_norm_within_layers: bool = True,
        coupling_type: str = "affine",
        coupling_shift_clamp_val: float | None = 5.0,
        coupling_scale_clamp_val: float | None = 5.0,
    ) -> None:
        """Initialize Glow.

        Parameters
        ----------
        features : int
            Dimensionality of input and output vectors. Must be greater than 1.
        hidden_features : int
            Width of residual blocks inside coupling networks.
        context_features : Optional[int], optional
            Dimensionality of conditioning context vectors. Default: None.
        num_layers : int, optional
            Number of flow layers to stack. Default: 4.
        num_blocks_per_layer : int, optional
            Number of residual blocks per coupling network. Default: 2.
        activation : Callable[[Tensor], Tensor], optional
            Element-wise activation function for residual blocks. Default: F.leaky_relu.
        dropout_probability : float, optional
            Dropout probability inside residual blocks. Default: 0.25.
        batch_norm_within_layers : bool, optional
            Whether to apply batch normalization in residual blocks. Default: True.
        coupling_type : str, optional
            Coupling transform type, either 'additive' or 'affine'. Default: 'affine'.
        coupling_shift_clamp_val : Optional[float], optional
            Absolute clamp bound for shift predictions. Default: 5.0.
        coupling_scale_clamp_val : Optional[float], optional
            Absolute clamp bound for unconstrained scale predictions. Default: 5.0.

        Raises
        ------
        AssertionError
            If features is not greater than 1.
        ValueError
            If coupling_type is not 'additive' or 'affine'.
        """
        assert features > 1, (
            "The features must be greater than 1 to construct coupling layers in Glow."
        )

        coupling_constructor: (
            Callable[..., AdditiveCouplingTransform]
            | Callable[..., AffineCouplingTransform]
        )
        if coupling_type.lower() == "additive":
            coupling_constructor = AdditiveCouplingTransform
        elif coupling_type.lower() == "affine":
            coupling_constructor = AffineCouplingTransform
        else:
            raise ValueError(
                f"Unknown coupling_type: {coupling_type}. Choose 'additive' or 'affine'."
            )

        mask = torch.ones(features, dtype=torch.long)
        mask[::2] = -1

        def create_resnet_fn_for_coupling(
            in_identity_features_dim: int, out_transform_params_dim: int
        ) -> ResidualNet:
            return ResidualNet(
                in_features=in_identity_features_dim,
                out_features=out_transform_params_dim,
                hidden_features=hidden_features,
                context_features=context_features,
                num_blocks=num_blocks_per_layer,
                activation=activation,
                dropout_probability=dropout_probability,
                use_batch_norm=batch_norm_within_layers,
            )

        flow_transforms: list[Transform] = []
        for _ in range(num_layers):
            flow_transforms.append(ActNorm(features=features))
            flow_transforms.append(LULinear(features=features, identity_init=True))

            current_coupling_transform = coupling_constructor(
                mask=mask,
                transform_net_create_fn=create_resnet_fn_for_coupling,
                shift_clamp_val=coupling_shift_clamp_val,
                unconstrained_scale_clamp_val=coupling_scale_clamp_val,
            )
            flow_transforms.append(current_coupling_transform)
            mask *= -1

        base_distribution = Gaussian(shape=[features], mu=0.0, sigma=1.0)

        super().__init__(
            transform=CompositeTransform(flow_transforms),
            distribution=base_distribution,
            embedding_net=None,
        )

        self.initialize_actnorm_layers(features, context_features)

    def initialize_actnorm_layers(
        self,
        features: int,
        context_features: int | None = None,
        num_init_batches: int = 1,
        init_batch_size: int = 32,
    ) -> None:
        """Initialize ActNorm layers with data-dependent statistics.

        Runs dummy forward passes to set ActNorm scale and shift
        from batch statistics before training begins.

        Parameters
        ----------
        features : int
            Feature dimensionality of dummy inputs.
        context_features : Optional[int], optional
            Dimensionality of dummy context. Default: None.
        num_init_batches : int, optional
            Number of dummy batches to run. Default: 1.
        init_batch_size : int, optional
            Batch size for dummy inputs. Default: 32.

        Returns
        -------
        None
            Parameters are updated in place.

        Raises
        ------
        None
            Exceptions are caught internally and printed as warnings.
        """
        current_training_mode = self.training
        self.train()  # Force training mode for ActNorm initialization

        device = self._get_device()

        with torch.no_grad():
            for _ in range(num_init_batches):
                dummy_inputs = torch.randn(init_batch_size, features, device=device)
                # Shape: (init_batch_size, features)
                dummy_context: Tensor | None = None
                if context_features is not None:
                    dummy_context = torch.randn(
                        init_batch_size, context_features, device=device
                    )
                    # Shape: (init_batch_size, context_features)

                try:
                    _ = self.log_prob(inputs=dummy_inputs, context=dummy_context)
                except Exception as e:
                    print(
                        f"Warning: Error during ActNorm initialization pass: {e}. "
                        "ActNorm layers might not be properly initialized."
                    )
                    import traceback

                    traceback.print_exc()
                    break

        self.train(current_training_mode)  # Restore original training mode

    def _get_device(self) -> torch.device:
        """Infer device from the first transform layer."""
        if (
            isinstance(self._transform, CompositeTransform)
            and self._transform._transforms
        ):
            first_actual_transform = self._transform._transforms[0]
            try:
                return next(first_actual_transform.parameters()).device
            except StopIteration:
                try:
                    return next(first_actual_transform.buffers()).device
                except StopIteration:
                    pass

        return super()._get_device()


__all__ = ["Gaussian", "Flow", "Glow"]
