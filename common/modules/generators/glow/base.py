"""Core helpers and abstract interfaces for Glow/normalizing-flow components."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor


def split_leading_dim(x: Tensor, shape: tuple[int, ...]) -> Tensor:
    """Reshape the leading dimension of ``x`` into the provided multi-dimensional shape.

    Parameters
    ----------
    x : Tensor
        Input tensor whose first dimension will be split. Shape: (D, ...).
    shape : Tuple[int, ...]
        Target shape to replace the leading dimension. Product must equal ``D``.

    Returns
    -------
    Tensor
        Reshaped tensor. Shape: (*shape, ...).

    Raises
    ------
    None
        This method does not raise any exceptions beyond PyTorch reshape errors.
    """
    new_shape = torch.Size(shape) + x.shape[1:]
    return torch.reshape(x, new_shape)


def merge_leading_dims(x: Tensor, num_dims: int) -> Tensor:
    """Merge the first ``num_dims`` dimensions of ``x`` into a single dimension.

    Parameters
    ----------
    x : Tensor
        Input tensor. Shape: (D0, D1, ..., Dn, ...).
    num_dims : int
        Number of leading dimensions to merge. Must be positive and <= x.dim().

    Returns
    -------
    Tensor
        Tensor with the leading dimensions flattened. Shape: (D0*D1*...*D{k}, ...).

    Raises
    ------
    TypeError
        If ``num_dims`` is not a positive integer.
    ValueError
        If ``num_dims`` exceeds the total number of dimensions in ``x``.
    """
    if not (isinstance(num_dims, int) and num_dims > 0):
        raise TypeError("Number of leading dims must be a positive integer.")
    if num_dims > x.dim():
        raise ValueError(
            "Number of leading dims can't be greater than total number of dims."
        )
    new_shape = torch.Size([-1]) + x.shape[num_dims:]
    return torch.reshape(x, new_shape)


def repeat_rows(x: Tensor, num_reps: int) -> Tensor:
    """Repeat each row of ``x`` ``num_reps`` times along the leading dimension.

    Parameters
    ----------
    x : Tensor
        Input tensor. Shape: (N, ...).
    num_reps : int
        Number of times each row is repeated. Must be positive.

    Returns
    -------
    Tensor
        Tensor with repeated rows. Shape: (N * num_reps, ...).

    Raises
    ------
    TypeError
        If ``num_reps`` is not a positive integer.
    """
    if not (isinstance(num_reps, int) and num_reps > 0):
        raise TypeError("Number of repetitions must be a positive integer.")
    original_shape = x.shape
    x_expanded = x.unsqueeze(1)
    x_expanded = x_expanded.expand(original_shape[0], num_reps, *original_shape[1:])
    return merge_leading_dims(x_expanded, num_dims=2)


def sum_except_batch(x: Tensor, num_batch_dims: int = 1) -> Tensor:
    """Sum all elements of ``x`` except for the first ``num_batch_dims`` dimensions.

    Parameters
    ----------
    x : Tensor
        Input tensor. Shape: (B0, B1, ..., D0, D1, ...) where leading dims are batch.
    num_batch_dims : int, optional
        Number of leading dimensions to treat as batch. Default: 1. Must be >= 0.

    Returns
    -------
    Tensor
        Summed tensor with only batch dimensions remaining. Shape: (B0, B1, ...).

    Raises
    ------
    TypeError
        If ``num_batch_dims`` is not a non-negative integer.
    """
    if not (isinstance(num_batch_dims, int) and num_batch_dims >= 0):
        raise TypeError("Number of batch dimensions must be a non-negative integer.")
    reduce_dims = list(range(num_batch_dims, x.dim()))
    return torch.sum(x, dim=reduce_dims)


class InverseNotAvailable(Exception):
    """Raised when a transform has no implemented inverse.

    Examples
    --------
    >>> raise InverseNotAvailable("Inverse not implemented")
    """


class NoMeanException(Exception):
    """Raised when a distribution has no defined mean.

    Examples
    --------
    >>> raise NoMeanException("Mean is undefined")
    """


class Transform(nn.Module):
    """Base class for invertible transforms in normalizing-flow models.

    Every concrete subclass must implement ``forward`` so that the flow can
    compute both the transformed output and the log-absolute-determinant of
    the Jacobian in a single pass.

    Attributes
    ----------
    dummy_buffer : Tensor
        Placeholder buffer for device inference, shape=(), default=1.0

    Examples
    --------
    >>> class MyTransform(Transform):
    ...     def forward(self, inputs, context=None):
    ...         return inputs, torch.zeros(inputs.shape[0])
    >>> t = MyTransform()
    >>> out, log_det = t(torch.randn(4, 8))
    """

    dummy_buffer: Tensor

    def __init__(self) -> None:
        """Initialize Transform and register a dummy buffer for device inference.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        self.register_buffer("dummy_buffer", torch.tensor(1.0, dtype=torch.float32))

    def forward(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Compute transformed outputs and log-abs-determinant of Jacobian.

        Parameters
        ----------
        inputs : Tensor
            Input tensor to transform. Shape: (B, D).
        context : Tensor, optional
            Conditioning vector. Shape: (B, C). Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Transformed output. Shape: (B, D).
            Log-absolute-determinant of the Jacobian. Shape: (B,).

        Raises
        ------
        NotImplementedError
            Always raised; subclasses must override this method.
        """
        raise NotImplementedError()

    def inverse(
        self, inputs: Tensor, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Compute inverse transform outputs and log-abs-determinant of inverse Jacobian.

        Parameters
        ----------
        inputs : Tensor
            Input tensor to inverse-transform. Shape: (B, D).
        context : Tensor, optional
            Conditioning vector. Shape: (B, C). Default: None.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Inverse-transformed output. Shape: (B, D).
            Log-absolute-determinant of the inverse Jacobian. Shape: (B,).

        Raises
        ------
        InverseNotAvailable
            Always raised in the base class; subclasses with a valid inverse
            must override this method.
        """
        raise InverseNotAvailable(
            "Inverse transformation is not implemented for this class."
        )


class Distribution(nn.Module):
    """Base class for probability distributions used by normalizing-flow models.

    Provides automatic device inference, type conversion, batched sampling,
    and a unified public API (``log_prob``, ``sample``, ``mean``).  Concrete
    subclasses must implement the underscore-prefixed internal methods
    (``_log_prob``, ``_sample``, ``_mean``).

    Attributes
    ----------
    dummy_buffer_dist : Tensor
        Placeholder buffer for device inference when no other parameters or
        buffers exist, shape=(), default=0.0

    Examples
    --------
    Subclasses override the underscore methods::
        >>> class MyDist(Distribution):
        ...     def _log_prob(self, inputs, context=None):
        ...         return torch.zeros(inputs.shape[0])
    """

    def __init__(self) -> None:
        """Initialize Distribution and register a fallback buffer for device inference.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()
        # Register a dummy buffer for device inference if no parameters/buffers exist.
        if not hasattr(self, "dummy_buffer"):
            self.register_buffer("dummy_buffer_dist", torch.tensor(0.0))

    def forward(self, *args: Any, **kwargs: Any) -> None:
        """Prevent accidental use of ``forward``; use ``log_prob`` or ``sample`` instead.

        Raises
        ------
        RuntimeError
            Always raised to redirect users to the proper API methods.
        """
        raise RuntimeError(
            "Forward method cannot be called for a Distribution object. "
            "Use log_prob() or sample() instead."
        )

    def log_prob(self, inputs: Tensor, context: Tensor | None = None) -> Tensor:
        """Compute log-probability for the given inputs.

        Automatically converts inputs and context to tensors on the correct
        device and validates batch-size consistency before delegating to
        ``_log_prob``.

        Parameters
        ----------
        inputs : Tensor
            Points at which to evaluate the density. Shape: (B, D).
        context : Tensor, optional
            Conditioning vector. Shape: (B, C). Default: None.

        Returns
        -------
        Tensor
            Log-probability for each input. Shape: (B,).

        Raises
        ------
        ValueError
            If the batch size of ``inputs`` does not match that of ``context``.
        """
        device = self._get_device()
        inputs = torch.as_tensor(
            inputs,
            device=device,
            dtype=torch.get_default_dtype()
            if not inputs.is_floating_point()
            else inputs.dtype,
        )
        if context is not None:
            context = torch.as_tensor(
                context,
                device=device,
                dtype=torch.get_default_dtype()
                if not context.is_floating_point()
                else context.dtype,
            )
            if inputs.shape[0] != context.shape[0]:
                raise ValueError(
                    "Number of input items must be equal to number of context items. "
                    f"Got inputs: {inputs.shape[0]} and context: {context.shape[0]}"
                )
        return self._log_prob(inputs, context)

    def _log_prob(self, inputs: Tensor, context: Tensor | None = None) -> Tensor:
        """Compute log-probability; override in subclasses."""
        raise NotImplementedError()

    def sample(
        self,
        num_samples: int,
        context: Tensor | None = None,
        batch_size: int | None = None,
    ) -> Tensor:
        """Generate samples from the distribution, optionally in mini-batches.

        Parameters
        ----------
        num_samples : int
            Number of samples to draw. Must be positive.
        context : Tensor, optional
            Conditioning vector. Shape: (B, C). Default: None.
        batch_size : int, optional
            Mini-batch size for memory-efficient sampling. Default: None
            (draw all samples at once).

        Returns
        -------
        Tensor
            Sampled tensors. Shape: (B, num_samples, ...) with context, or
            (num_samples, ...) without context.

        Raises
        ------
        TypeError
            If ``num_samples`` or ``batch_size`` is not a positive integer.
        """
        if not (isinstance(num_samples, int) and num_samples > 0):
            raise TypeError("Number of samples must be a positive integer.")
        if context is not None:
            context = torch.as_tensor(
                context,
                device=self._get_device(),
                dtype=torch.get_default_dtype()
                if not context.is_floating_point()
                else context.dtype,
            )

        if batch_size is None:
            return self._sample(num_samples, context)

        if not (isinstance(batch_size, int) and batch_size > 0):
            raise TypeError("Batch size must be a positive integer.")

        num_full_batches = num_samples // batch_size
        num_leftover = num_samples % batch_size

        samples_list = []
        for _ in range(num_full_batches):
            samples_list.append(self._sample(batch_size, context))
        if num_leftover > 0:
            samples_list.append(self._sample(num_leftover, context))

        # Concatenate along dim=1 for context-conditioned samples [B, N, ...],
        # or dim=0 for unconditional samples [N, ...].
        cat_dim = (
            1
            if context is not None
            and samples_list[0].dim() > len(self._event_shape(context)) + 1
            else 0
        )
        return torch.cat(samples_list, dim=cat_dim)

    def _sample(self, num_samples: int, context: Tensor | None = None) -> Tensor:
        """Draw samples; override in subclasses."""
        raise NotImplementedError()

    def sample_and_log_prob(
        self, num_samples: int, context: Tensor | None = None, **kwargs: Any
    ) -> tuple[Tensor, Tensor]:
        """Generate samples and return their log-probabilities.

        When ``context`` is provided, the method flattens the
        ``(B, num_samples, ...)`` layout into ``(B * num_samples, ...)``
        before computing log-probs, then restores the original layout.

        Parameters
        ----------
        num_samples : int
            Number of samples to draw. Must be positive.
        context : Tensor, optional
            Conditioning vector. Shape: (B, C). Default: None.
        **kwargs : Any
            Forwarded to ``sample``.

        Returns
        -------
        Tuple[Tensor, Tensor]
            samples — sampled tensors. Shape: (B, num_samples, ...) with
            context, or (num_samples, ...) without context.
            log_prob_val — log-probabilities matching the sample layout.

        Raises
        ------
        None
            This method does not raise any exceptions beyond those from
            ``sample`` or ``log_prob``.
        """
        samples = self.sample(num_samples, context=context, **kwargs)

        if context is not None:
            # (B, N, ...) -> (B*N, ...) for log_prob computation
            samples_for_log_prob = merge_leading_dims(samples, num_dims=2)
            context_for_log_prob = repeat_rows(context, num_reps=num_samples)
        else:
            samples_for_log_prob = samples
            context_for_log_prob = None

        log_prob_val = self.log_prob(
            samples_for_log_prob, context=context_for_log_prob
        )

        if context is not None:
            # (B*N,) -> (B, N) to match sample layout
            log_prob_val = split_leading_dim(
                log_prob_val, shape=(context.shape[0], num_samples)
            )

        return samples, log_prob_val

    def mean(self, context: Tensor | None = None) -> Tensor:
        """Compute distribution mean, optionally conditioned on context.

        Parameters
        ----------
        context : Tensor, optional
            Conditioning vector. Shape: (B, C). Default: None.

        Returns
        -------
        Tensor
            Distribution mean. Shape depends on the concrete subclass.

        Raises
        ------
        NoMeanException
            If the subclass has not overridden ``_mean``.
        """
        if context is not None:
            context = torch.as_tensor(
                context,
                device=self._get_device(),
                dtype=torch.get_default_dtype()
                if not context.is_floating_point()
                else context.dtype,
            )
        return self._mean(context)

    def _mean(self, context: Tensor | None = None) -> Tensor:
        """Compute distribution mean; override in subclasses."""
        raise NoMeanException("Mean is not defined for this distribution.")

    def _get_device(self) -> torch.device:
        """Infer device from parameters, buffers, or dummy buffers."""
        try:
            return next(self.parameters()).device
        except StopIteration:
            try:
                return next(self.buffers()).device
            except StopIteration:
                if hasattr(self, "dummy_buffer") and isinstance(
                    self.dummy_buffer, Tensor
                ):
                    return self.dummy_buffer.device
                if hasattr(self, "dummy_buffer_dist") and isinstance(
                    self.dummy_buffer_dist, Tensor
                ):
                    return self.dummy_buffer_dist.device
                return torch.device("cpu")

    def _event_shape(self, context: Tensor | None = None) -> torch.Size:
        """Return the event (non-batch) shape of a single sample; override in subclasses."""
        raise NotImplementedError("Subclasses must implement _event_shape.")


__all__ = [
    "Distribution",
    "InverseNotAvailable",
    "NoMeanException",
    "Transform",
    "merge_leading_dims",
    "repeat_rows",
    "split_leading_dim",
    "sum_except_batch",
]
