"""Quaternion algebra and SO(3) Lie group operations with batch-aware numerics.

Exposes the :class:`QuaternionOperations` utility class, which provides
Hamilton products, logarithmic / exponential maps, hemisphere alignment,
quaternion averaging (Markley and log-space), geodesic distances, and
left-Jacobian helpers for Kalman filtering on manifolds.

All public routines accept tensors with arbitrary leading batch dimensions
and expect quaternion components ordered as ``(w, x, y, z)`` in the last axis.
"""

import torch


class QuaternionOperations:
    """Quaternion operators with batch-aware numerical safeguards.

    Covers quaternion algebra (Hamilton product, log/exp maps, averaging),
    hemisphere alignment, and SO(3) Jacobians for Kalman filtering.
    All routines accept tensors with arbitrary leading batch dimensions and
    expect the quaternion component axis to have length four arranged as
    ``(w, x, y, z)``.  Public tensor inputs must use ``torch.float32`` or
    ``torch.float64``.

    Parameters
    ----------
    epsilon : float, default=1e-8
        Base tolerance used whenever small denominators appear.
    """

    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = epsilon

    # ------------------------------------------------------------------
    # Internal validation helpers
    # ------------------------------------------------------------------

    def _validate_supported_dtype(self, tensor: torch.Tensor, name: str) -> None:
        """Validate that a public-API tensor uses float32 or float64."""
        if tensor.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"{name} must use float32 or float64 tensors, got {tensor.dtype}"
            )

    def _eps(self, tensor: torch.Tensor) -> float:
        """Return a dtype-aware epsilon for numerical safeguards.

        Parameters
        ----------
        tensor : torch.Tensor
            Tensor providing the floating-point dtype context.  Shape is
            arbitrary.

        Returns
        -------
        float
            Scalar tolerance compatible with *tensor*'s dtype.
        """
        if tensor.is_floating_point():
            return max(self.epsilon, torch.finfo(tensor.dtype).eps)
        return self.epsilon

    def _small_angle_threshold(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return the Taylor-branch threshold for SO(3) small-angle terms."""
        return torch.sqrt(tensor.new_tensor(torch.finfo(tensor.dtype).eps))

    def _canonicalize_dim(self, dim: int, ndim: int) -> int:
        """Normalize possibly-negative dimension indices and validate bounds.

        Parameters
        ----------
        dim : int
            Possibly negative axis index.
        ndim : int
            Total number of axes in the tensor the index refers to.

        Returns
        -------
        int
            Non-negative axis index within ``[0, ndim)``.

        Raises
        ------
        ValueError
            If *dim* is out of range after normalization.
        """
        if dim < 0:
            dim += ndim
        if dim < 0 or dim >= ndim:
            raise ValueError(
                f"Dimension index {dim} is out of bounds for tensor with {ndim} dims"
            )
        return dim

    # ------------------------------------------------------------------
    # Weight / input preparation helpers
    # ------------------------------------------------------------------

    def _prepare_weights(
        self,
        weights: torch.Tensor | None,
        canonical_dim: int,
        quaternion_ndim: int,
        target_length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Broadcast and validate weight tensors to match quaternion batches.

        Parameters
        ----------
        weights : torch.Tensor or None
            Optional tensor whose trailing averaging dimension has length
            *target_length*.  Supported layouts are ``(..., target_length)``
            or ``(..., target_length, 1)`` where the ellipsis matches the
            quaternion batch shape after moving *canonical_dim* to the
            second-to-last axis.
        canonical_dim : int
            Dimension index in the original quaternion tensor that contains
            the elements to be averaged.
        quaternion_ndim : int
            Rank of the quaternion tensor prior to any dimension moves.
        target_length : int
            Size of the averaging axis after canonicalization.
        device : torch.device
            Target device for the returned tensor.
        dtype : torch.dtype
            Target dtype for the returned tensor.

        Returns
        -------
        torch.Tensor or None
            Tensor broadcast to shape ``(..., target_length, 1)`` on the
            requested device/dtype, or ``None`` if *weights* is ``None``.
        """
        if weights is None:
            return None

        self._validate_supported_dtype(weights, "weights")

        if weights.dim() not in {quaternion_ndim, quaternion_ndim - 1}:
            raise ValueError(
                "Weights must have either the same rank as quaternions or one fewer (missing the quaternion component)"
            )

        weight_dim = self._canonicalize_dim(canonical_dim, weights.dim())

        if weights.dim() == quaternion_ndim:
            weights = torch.movedim(weights, weight_dim, weights.dim() - 2)
            if weights.shape[-1] != 1:
                raise ValueError(
                    "Weights with the same rank as quaternions must have a trailing dimension of size 1"
                )
        else:
            weights = torch.movedim(weights, weight_dim, weights.dim() - 1)
            weights = weights.unsqueeze(-1)

        if weights.shape[-2] != target_length:
            raise ValueError(
                f"Weights length {weights.shape[-2]} does not match quaternion batch length {target_length}"
            )

        return weights.to(device=device, dtype=dtype)

    def _prepare_mean_inputs(
        self, quaternions: torch.Tensor, weights: torch.Tensor | None, dim: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Normalize and broadcast quaternions (and weights) for averaging.

        Parameters
        ----------
        quaternions : torch.Tensor
            Tensor with shape ``(..., N, 4)`` once *dim* is moved to the
            second-to-last axis.  The last dimension always stores
            ``(w, x, y, z)`` components.
        weights : torch.Tensor or None
            Optional tensor aligned with the averaging axis *N*.  See
            :meth:`_prepare_weights` for accepted layouts.
        dim : int
            Dimension index of *quaternions* that enumerates the samples to
            be averaged.

        Returns
        -------
        quats : torch.Tensor
            Normalized quaternions with shape ``(..., N, 4)``.
        weights : torch.Tensor or None
            Broadcast weights with shape ``(..., N, 1)``, or ``None``.
        """
        if quaternions.numel() == 0:
            raise ValueError("Input quaternion tensor cannot be empty")

        self.validate_quaternion(quaternions)

        canonical_dim = self._canonicalize_dim(dim, quaternions.dim())
        if canonical_dim == quaternions.dim() - 1:
            raise ValueError(
                "Averaging dimension cannot be the last quaternion component axis"
            )

        quats = torch.movedim(quaternions, canonical_dim, quaternions.dim() - 2)
        quats = self.normalize(quats)

        broadcast_weights = self._prepare_weights(
            weights,
            canonical_dim,
            quaternions.dim(),
            quats.shape[-2],
            quats.device,
            quats.dtype,
        )

        return quats, broadcast_weights

    # ------------------------------------------------------------------
    # Public validation
    # ------------------------------------------------------------------

    def validate_quaternion(self, quaternion: torch.Tensor) -> None:
        """Validate that the input tensor has the correct shape for a quaternion.

        Parameters
        ----------
        quaternion : torch.Tensor
            Tensor whose last axis is expected to encode ``(w, x, y, z)``.

        Raises
        ------
        ValueError
            If ``quaternion.shape[-1]`` is not equal to four.
        """
        if quaternion.dim() == 0 or quaternion.shape[-1] != 4:
            raise ValueError(
                f"Quaternion tensor must have last dimension of size 4, got {quaternion.shape}"
            )
        self._validate_supported_dtype(quaternion, "quaternion")

    def _validate_vector(
        self, vector: torch.Tensor, last_dim: int, name: str
    ) -> None:
        """Validate vector-valued public-API tensors."""
        if vector.dim() == 0 or vector.shape[-1] != last_dim:
            raise ValueError(
                f"{name} tensor must have last dimension of size {last_dim}, got {vector.shape}"
            )
        self._validate_supported_dtype(vector, name)

    # ------------------------------------------------------------------
    # Basic quaternion algebra
    # ------------------------------------------------------------------

    def conjugate(self, quaternion: torch.Tensor) -> torch.Tensor:
        """Compute the conjugate of a quaternion.

        For a quaternion :math:`q = (w, x, y, z)`, the conjugate is
        :math:`q^* = (w, -x, -y, -z)`.  For unit quaternions the conjugate
        equals the inverse.

        Parameters
        ----------
        quaternion : torch.Tensor
            Tensor ``(..., 4)`` with quaternions in ``(w, x, y, z)`` order.

        Returns
        -------
        torch.Tensor
            Conjugated quaternions, shape ``(..., 4)``.
        """
        self.validate_quaternion(quaternion)
        return torch.stack(
            (
                quaternion[..., 0],
                -quaternion[..., 1],
                -quaternion[..., 2],
                -quaternion[..., 3],
            ),
            dim=-1,
        )

    def hamilton_product(self, q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
        """Compute the Hamilton product of two quaternions with broadcasting.

        The Hamilton product is defined as

        .. math::
            q_1 \\otimes q_2 = (w_1 w_2 - \\mathbf{v}_1\\!\\cdot\\!\\mathbf{v}_2,
            \\; w_1\\mathbf{v}_2 + w_2\\mathbf{v}_1 + \\mathbf{v}_1\\!\\times\\!\\mathbf{v}_2)

        where :math:`q_1 = (w_1, \\mathbf{v}_1)` and
        :math:`q_2 = (w_2, \\mathbf{v}_2)`.

        Parameters
        ----------
        q1 : torch.Tensor
            Left factors, shape ``(..., 4)`` in ``(w, x, y, z)`` order.
        q2 : torch.Tensor
            Right factors.  Broadcast with *q1* following PyTorch rules.

        Returns
        -------
        torch.Tensor
            ``q1 ⊗ q2`` after broadcasting, shape ``(..., 4)``.
        """
        self.validate_quaternion(q1)
        self.validate_quaternion(q2)

        # Broadcast tensors to compatible shapes
        q1, q2 = torch.broadcast_tensors(q1, q2)

        # Extract components
        w1, x1, y1, z1 = q1.unbind(dim=-1)
        w2, x2, y2, z2 = q2.unbind(dim=-1)

        # Compute Hamilton product
        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

        return torch.stack((w, x, y, z), dim=-1)

    def normalize(self, quaternion: torch.Tensor) -> torch.Tensor:
        """Normalize quaternions to unit length with numerical stability.

        Parameters
        ----------
        quaternion : torch.Tensor
            Arbitrary quaternions, shape ``(..., 4)``.

        Returns
        -------
        torch.Tensor
            Unit-norm quaternions, shape ``(..., 4)``.  Non-finite or
            zero-norm inputs fall back to the identity quaternion
            ``(1, 0, 0, 0)``.
        """
        self.validate_quaternion(quaternion)
        finite_mask = torch.isfinite(quaternion).all(dim=-1, keepdim=True)
        safe_quaternion = torch.where(
            torch.isfinite(quaternion), quaternion, torch.zeros_like(quaternion)
        )
        norm = safe_quaternion.norm(dim=-1, keepdim=True)
        eps = self._eps(quaternion)
        normalized = safe_quaternion / norm.clamp_min(eps)
        identity = torch.zeros_like(quaternion)
        identity[..., 0] = 1.0
        return torch.where(finite_mask & (norm > eps), normalized, identity)

    # ------------------------------------------------------------------
    # Logarithmic / exponential maps
    # ------------------------------------------------------------------

    def quaternion_logarithm(
        self, quaternion: torch.Tensor, handle_pi: bool
    ) -> torch.Tensor:
        """Quaternion logarithm with optional stability near π rotations.

        Parameters
        ----------
        quaternion : torch.Tensor
            Unit (or normalizable) quaternions, shape ``(..., 4)``.
        handle_pi : bool
            When ``True``, forces a stable axis selection for 180° rotations.

        Returns
        -------
        torch.Tensor
            Pure quaternion, shape ``(..., 4)``, whose scalar component is
            zero and whose vector component encodes half-angle rotation
            vectors :math:`\\boldsymbol{\\phi} = \\theta/2 \\cdot \\mathbf{u}`.
        """
        q_normalized = self.normalize(quaternion)

        w = q_normalized[..., 0].clamp(-1.0, 1.0)
        xyz = q_normalized[..., 1:]
        xyz_norm = xyz.norm(dim=-1, keepdim=True)

        angle = torch.atan2(xyz_norm, w.unsqueeze(-1))
        eps = self._eps(q_normalized)
        axis = xyz / xyz_norm.clamp_min(eps)
        log_xyz = axis * angle

        small_rotation_mask = (xyz_norm < eps).expand_as(log_xyz)
        log_xyz = torch.where(small_rotation_mask, xyz, log_xyz)

        if handle_pi:
            near_pi_mask = (w.abs() < eps) & (xyz_norm.squeeze(-1) > 1.0 - eps)
            if near_pi_mask.any():
                abs_xyz = xyz.abs()
                max_component_idx = abs_xyz.argmax(dim=-1, keepdim=True)
                gathered = xyz.gather(-1, max_component_idx)
                axis_sign = torch.where(
                    gathered >= 0.0,
                    torch.ones_like(gathered),
                    -torch.ones_like(gathered),
                )
                # Flip the entire axis based on the dominant component's sign for stability
                stabilized_axis = axis * axis_sign
                stabilized_log = stabilized_axis * angle
                log_xyz = torch.where(
                    near_pi_mask.unsqueeze(-1), stabilized_log, log_xyz
                )

        zeros = torch.zeros_like(angle)
        return torch.cat((zeros, log_xyz), dim=-1)

    def quaternion_exponential(self, pure_quaternion: torch.Tensor) -> torch.Tensor:
        """Apply the exponential map to pure quaternions, returning unit quaternions.

        The exponential map converts a rotation vector to a unit quaternion.
        For :math:`v_q = (0, \\mathbf{v})`,

        .. math::
            \\exp(v_q) = (\\cos\\|\\mathbf{v}\\|,
            \\; \\mathbf{v}/\\|\\mathbf{v}\\| \\cdot \\sin\\|\\mathbf{v}\\|).

        Parameters
        ----------
        pure_quaternion : torch.Tensor
            Tensor ``(..., 4)`` whose scalar component is zero and whose
            vector component stores half-angle rotation vectors
            :math:`\\boldsymbol{\\phi}`.

        Returns
        -------
        torch.Tensor
            Unit quaternions :math:`\\exp(\\text{pure_quaternion})`, shape
            ``(..., 4)``.
        """
        self.validate_quaternion(pure_quaternion)

        # Extract vector part
        v = pure_quaternion[..., 1:]
        angle = v.norm(dim=-1, keepdim=True)
        angle_sq = angle.pow(2)

        # Compute sine and cosine of the angle
        sin_angle = torch.sin(angle)
        cos_angle = torch.cos(angle)

        # Handle small angle case using Taylor series approximation
        eps = self._eps(angle)
        small_angle_mask = angle < eps

        # For small angles: sin(angle)/angle ≈ 1 - angle²/6
        sin_scale = torch.where(
            small_angle_mask, 1.0 - angle_sq / 6.0, sin_angle / angle.clamp_min(eps)
        )

        # For small angles: cos(angle) ≈ 1 - angle²/2
        w = torch.where(small_angle_mask, 1.0 - angle_sq / 2.0, cos_angle)

        # Compute vector part
        xyz = v * sin_scale

        # Combine into quaternion
        quaternion = torch.cat((w, xyz), dim=-1)
        return self.normalize(quaternion)

    # ------------------------------------------------------------------
    # Hemisphere consistency & alignment
    # ------------------------------------------------------------------

    def ensure_hemisphere_consistency(
        self, quaternion_sequence: torch.Tensor
    ) -> torch.Tensor:
        """Ensure a quaternion sequence stays in the same hemisphere.

        Since :math:`q` and :math:`-q` represent the same rotation, this
        function enforces continuity by flipping signs whenever the dot
        product between consecutive quaternions is negative.

        Parameters
        ----------
        quaternion_sequence : torch.Tensor
            Quaternions over time (or any ordered axis), shape
            ``(..., T, 4)`` with ``(w, x, y, z)`` components.

        Returns
        -------
        torch.Tensor
            Hemisphere-consistent unit quaternions, shape ``(..., T, 4)``.
        """
        self.validate_quaternion(quaternion_sequence)

        # Normalize all quaternions and compute sign corrections in a vectorized fashion
        normalized_sequence = self.normalize(quaternion_sequence)

        if normalized_sequence.shape[-2] <= 1:
            return normalized_sequence

        dot_products = (
            normalized_sequence[..., 1:, :] * normalized_sequence[..., :-1, :]
        ).sum(dim=-1)
        one = torch.ones_like(dot_products)
        flip_indicator = torch.where(dot_products < 0.0, -one, one)

        leading = torch.ones(
            *normalized_sequence.shape[:-2],
            1,
            device=normalized_sequence.device,
            dtype=normalized_sequence.dtype,
        )
        signs = torch.cumprod(torch.cat((leading, flip_indicator), dim=-1), dim=-1)

        return normalized_sequence * signs.unsqueeze(-1)

    def align_with_reference(
        self, quaternion: torch.Tensor, reference: torch.Tensor
    ) -> torch.Tensor:
        """Align a quaternion with a reference to ensure the same hemisphere.

        Parameters
        ----------
        quaternion : torch.Tensor
            Quaternions to align, shape ``(..., 4)``.
        reference : torch.Tensor
            Reference quaternions broadcastable to *quaternion* that specify
            the desired hemisphere.

        Returns
        -------
        torch.Tensor
            *quaternion* or its negation, shape ``(..., 4)``, chosen so the
            dot product with *reference* is non-negative.
        """
        self.validate_quaternion(quaternion)
        self.validate_quaternion(reference)

        quaternion, reference = torch.broadcast_tensors(quaternion, reference)
        dot_product = (quaternion * reference).sum(dim=-1, keepdim=True)
        one = torch.ones_like(dot_product)
        sign = torch.where(dot_product < 0.0, -one, one)
        return quaternion * sign

    def to_pure_quaternion(self, quaternion: torch.Tensor) -> torch.Tensor:
        """Convert a quaternion to a pure quaternion by zeroing the scalar part.

        Parameters
        ----------
        quaternion : torch.Tensor
            Tensor ``(..., 4)`` with ``(w, x, y, z)`` ordering.

        Returns
        -------
        torch.Tensor
            Pure quaternion, shape ``(..., 4)``, with scalar component zero
            and vector part unchanged.
        """
        self.validate_quaternion(quaternion)
        zeros = torch.zeros_like(quaternion[..., :1])
        return torch.cat((zeros, quaternion[..., 1:]), dim=-1)

    # ------------------------------------------------------------------
    # Quaternion averaging methods
    # ------------------------------------------------------------------
    def _prepare_average_weights(
        self, tensors: torch.Tensor, weights: torch.Tensor | None, dim: int
    ) -> torch.Tensor:
        """Return normalized non-negative weights for averaging.

        When *weights* is ``None``, returns uniform weights summing to 1.
        Otherwise clamps negatives/NaNs/infs to zero and re-normalizes,
        falling back to uniform weights if the sum underflows.

        Parameters
        ----------
        tensors : torch.Tensor
            Tensor whose *dim*-th axis holds the samples.
        weights : torch.Tensor or None
            Raw (possibly unnormalized) weights, or ``None`` for uniform.
        dim : int
            Axis along which weights are normalized.

        Returns
        -------
        torch.Tensor
            Normalized weights broadcastable to *tensors*, summing to 1
            along *dim*.
        """
        if weights is None:
            weight_shape = tensors.shape[:-1] + (1,)
            return tensors.new_full(weight_shape, 1.0 / tensors.shape[dim])

        weights = torch.nan_to_num(
            weights, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        weight_sum = torch.sum(weights, dim=dim, keepdim=True)
        eps = self._eps(weights)
        uniform = torch.full_like(weights, 1.0 / weights.shape[dim])
        return torch.where(
            weight_sum > eps, weights / weight_sum.clamp_min(eps), uniform
        )

    def _compute_weighted_average(
        self,
        tensors: torch.Tensor,
        weights: torch.Tensor | None = None,
        dim: int = -2,
    ) -> torch.Tensor:
        """Compute weighted average along a specified dimension.

        This is a generic weighted averaging helper usable with any tensor.
        It normalizes weights and broadcasts them across the feature
        dimension.

        Parameters
        ----------
        tensors : torch.Tensor
            Tensor ``(..., N, D)`` after moving the averaging axis to
            position *dim*.
        weights : torch.Tensor or None, default=None
            Optional tensor ``(..., N, 1)`` providing per-sample weights.
            The final dimension ``1`` is broadcast across *D*.
        dim : int, default=-2
            Dimension index holding the *N* samples.

        Returns
        -------
        torch.Tensor
            Weighted averages, shape ``(..., D)``.
        """
        normalized_weights = self._prepare_average_weights(tensors, weights, dim)
        return torch.sum(tensors * normalized_weights, dim=dim)

    def _markley_mean(
        self, quats: torch.Tensor, weights: torch.Tensor | None
    ) -> torch.Tensor:
        """Compute an order-independent Markley quaternion mean.

        Builds the weighted 4×4 scatter matrix of outer products, solves the
        dominant eigenvector, and aligns the result with the first sample to
        resolve the :math:`q / -q` ambiguity.

        Parameters
        ----------
        quats : torch.Tensor
            Unit quaternions, shape ``(..., N, 4)``.
        weights : torch.Tensor or None
            Averaging weights broadcastable to ``(..., N, 1)``.

        Returns
        -------
        torch.Tensor
            Normalized mean quaternion, shape ``(..., 4)``.
        """
        normalized_weights = self._prepare_average_weights(quats, weights, -2)
        outer = quats.unsqueeze(-1) * quats.unsqueeze(-2)
        scatter = torch.sum(normalized_weights.unsqueeze(-1) * outer, dim=-3)
        _eigvals, eigvecs = torch.linalg.eigh(scatter)
        mean_quaternion = eigvecs[..., :, -1]
        reference = quats[..., 0, :]
        return self.normalize(self.align_with_reference(mean_quaternion, reference))

    def quaternion_to_log_space_vector(
        self, quaternions: torch.Tensor
    ) -> torch.Tensor:
        """Map quaternions to log-space (tangent-space) 3-D vectors.

        Applies the logarithm map and returns only the vector part,
        producing half-angle rotation vectors :math:`\\boldsymbol{\\phi}`.

        Parameters
        ----------
        quaternions : torch.Tensor
            Unit (or normalizable) quaternions, shape ``(..., 4)``.

        Returns
        -------
        torch.Tensor
            Half-angle rotation vectors, shape ``(..., 3)``.
        """
        # Apply logarithm map to get pure quaternion
        log_quaternions = self.quaternion_logarithm(quaternions, handle_pi=True)

        # Extract vector part (rotation vector)
        return log_quaternions[..., 1:]

    def log_space_vector_to_quaternion(
        self, log_vectors: torch.Tensor
    ) -> torch.Tensor:
        """Map log-space vectors back to quaternion space.

        Converts a 3-D rotation vector to a pure quaternion, then applies
        the exponential map.

        Parameters
        ----------
        log_vectors : torch.Tensor
            Half-angle rotation vectors :math:`\\boldsymbol{\\phi}`, shape
            ``(..., 3)``.

        Returns
        -------
        torch.Tensor
            Unit quaternions reconstructed via the exponential map, shape
            ``(..., 4)``.
        """
        self._validate_vector(log_vectors, 3, "log_vectors")

        # Create pure quaternion by adding zero scalar part
        zeros = torch.zeros_like(log_vectors[..., :1])
        pure_quaternions = torch.cat((zeros, log_vectors), dim=-1)

        # Apply exponential map to get unit quaternion
        return self.quaternion_exponential(pure_quaternions)

    def arithmetic_mean(
        self,
        quaternions: torch.Tensor,
        weights: torch.Tensor | None = None,
        dim: int = -2,
    ) -> torch.Tensor:
        """Compute the arithmetic (Markley) mean of quaternions.

        Uses a weighted 4×4 scatter-matrix eigensolve, which avoids
        sequence-order dependence and handles the :math:`q / -q` double-cover
        ambiguity without chain alignment.

        Notes
        -----
        - Order-independent.
        - Numerically stable for the :math:`q / -q` ambiguity.
        - Supports weighted averaging.

        Parameters
        ----------
        quaternions : torch.Tensor
            Tensor whose *dim*-th axis enumerates *N* quaternions; after
            internal reordering the data has shape ``(..., N, 4)``.
        weights : torch.Tensor or None, default=None
            Optional tensor broadcastable to ``(..., N, 1)`` providing
            averaging weights.
        dim : int, default=-2
            Axis that lists the samples being averaged (must not be the
            component axis).

        Returns
        -------
        torch.Tensor
            Normalized arithmetic mean, shape ``(..., 4)``.

        Raises
        ------
        ValueError
            If *quaternions* is empty or the component axis is mis-specified.
        """
        processed_quaternions, processed_weights = self._prepare_mean_inputs(
            quaternions, weights, dim
        )

        return self._markley_mean(processed_quaternions, processed_weights)

    def log_space_mean(
        self,
        quaternions: torch.Tensor,
        weights: torch.Tensor | None = None,
        dim: int = -2,
    ) -> torch.Tensor:
        """Compute the log-space (geometric) mean of quaternions.

        Aligns quaternions to an order-independent Markley reference, maps
        them to log space, performs weighted averaging, then maps back to
        quaternion space.

        Notes
        -----
        - Order-independent.
        - Stable for locally clustered rotations.
        - Supports weighted averaging.
        - Slightly higher computational cost than :meth:`arithmetic_mean`.

        Parameters
        ----------
        quaternions : torch.Tensor
            Tensor whose *dim*-th axis enumerates *N* quaternions; internally
            moved to ``(..., N, 4)``.
        weights : torch.Tensor or None, default=None
            Optional tensor broadcastable to ``(..., N, 1)`` providing
            averaging weights.
        dim : int, default=-2
            Axis that lists the samples being averaged (must not be the
            component axis).

        Returns
        -------
        torch.Tensor
            Log-space (geometric) mean, shape ``(..., 4)``.

        Raises
        ------
        ValueError
            If *quaternions* is empty or the component axis is mis-specified.
        """
        processed_quaternions, processed_weights = self._prepare_mean_inputs(
            quaternions, weights, dim
        )

        reference = self._markley_mean(
            processed_quaternions, processed_weights
        ).unsqueeze(-2)
        aligned_quaternions = self.align_with_reference(
            processed_quaternions, reference
        )

        # Map to log space as 3D vectors
        log_vectors = self.quaternion_to_log_space_vector(aligned_quaternions)

        # Compute weighted mean in log space
        mean_log = self._compute_weighted_average(log_vectors, processed_weights, -2)

        # Map back to quaternion space
        mean_quaternion = self.log_space_vector_to_quaternion(mean_log)

        # Normalize result
        return self.normalize(mean_quaternion)

    def compute_mean(
        self,
        quaternions: torch.Tensor,
        weights: torch.Tensor | None = None,
        method: str = "arithmetic",
        dim: int = -2,
    ) -> torch.Tensor:
        """Generic quaternion averaging interface with weight support.

        Parameters
        ----------
        quaternions : torch.Tensor
            Tensor whose *dim*-th axis enumerates *N* quaternions.
        weights : torch.Tensor or None, default=None
            Optional tensor broadcastable to ``(..., N, 1)`` containing
            sample weights.
        method : str, default='arithmetic'
            Averaging strategy: ``'arithmetic'`` or ``'log_space'``.
        dim : int, default=-2
            Axis that lists the samples being averaged.

        Returns
        -------
        torch.Tensor
            Mean quaternion, shape ``(..., 4)``.

        Raises
        ------
        ValueError
            If *method* is not one of the supported values.
        """
        if method == "arithmetic":
            return self.arithmetic_mean(quaternions, weights, dim)
        elif method == "log_space":
            return self.log_space_mean(quaternions, weights, dim)
        else:
            raise ValueError(
                f"Unsupported averaging method: {method}. Supported methods: 'arithmetic', 'log_space'"
            )

    # ------------------------------------------------------------------
    # Geodesic distance
    # ------------------------------------------------------------------

    def geodesic_distance(
        self,
        quaternion_a: torch.Tensor,
        quaternion_b: torch.Tensor,
        method: str = "log_space",
    ) -> torch.Tensor:
        """Compute geodesic distance between pairs of quaternions.

        The geodesic distance is the angle of the relative rotation between
        two orientations.

        Two methods are available:

        1. **Log-space** (default):

           .. math::
               d(q_1, q_2) = 2 \\, \\|\\log(q_2^{-1} \\otimes q_1)\\|

           where :math:`\\otimes` is the Hamilton product, :math:`^{-1}` the
           quaternion inverse, and :math:`\\log` the quaternion logarithm map.

        2. **Arithmetic**:

           .. math::
               d(q_1, q_2) = 4 \\, \\operatorname{atan2}(\\|q_1 - q_2\\|, \\|q_1 + q_2\\|)

           where :math:`q_1` is hemisphere-aligned with :math:`q_2` before
           the distance is computed.

        Parameters
        ----------
        quaternion_a : torch.Tensor
            First set of quaternions, shape ``(..., 4)``.
        quaternion_b : torch.Tensor
            Second set of quaternions, shape ``(..., 4)``.
        method : str, default='log_space'
            Distance method: ``'log_space'`` or ``'arithmetic'``.

        Returns
        -------
        torch.Tensor
            Geodesic distances in radians, shape ``(...)``.
        """

        quaternion_a = self.normalize(quaternion_a)
        quaternion_b = self.normalize(quaternion_b)
        quaternion_a_aligned = self.align_with_reference(
            quaternion_a, quaternion_b
        )  # (..., 4)

        if method == "log_space":
            # Compute conjugate of quaternion_b: q_b^*
            quaternion_b_conjugate = self.conjugate(quaternion_b)  # (..., 4)

            # Compute relative rotation: q_rel = q_b^* ⊗ q_a_aligned
            relative_rotation = self.hamilton_product(
                quaternion_b_conjugate, quaternion_a_aligned
            )  # (..., 4)

            # Map to tangent space to extract rotation vector using logarithm map
            log_relative = self.quaternion_logarithm(
                relative_rotation, handle_pi=True
            )  # (..., 4)

            # Extract vector part (rotation vector φ), ignoring scalar component
            rotation_vector = log_relative[..., 1:]

            # Compute geodesic distance as ||φ|| * 2
            distance = rotation_vector.norm(dim=-1) * 2

        elif method == "arithmetic":
            numerator = (quaternion_a_aligned - quaternion_b).norm(dim=-1)
            denominator = (
                (quaternion_a_aligned + quaternion_b)
                .norm(dim=-1)
                .clamp_min(self._eps(quaternion_b))
            )
            distance = 4.0 * torch.atan2(numerator, denominator)

        else:
            raise ValueError(
                f"Unsupported distance computation method: {method}. Supported methods: 'log_space', 'arithmetic'"
            )

        return distance

    # ------------------------------------------------------------------
    # Lie group operations for Kalman filtering
    # ------------------------------------------------------------------

    def _skew_symmetric(self, vector: torch.Tensor) -> torch.Tensor:
        """Create a skew-symmetric matrix from a 3-D vector.

        For :math:`\\mathbf{v} = [x, y, z]`,

        .. math::
            [\\mathbf{v}]_\\times = \\begin{bmatrix}
            0 & -z & y \\\\ z & 0 & -x \\\\ -y & x & 0
            \\end{bmatrix}.

        Parameters
        ----------
        vector : torch.Tensor
            Tensor ``(..., 3)`` containing 3-D vectors.

        Returns
        -------
        torch.Tensor
            Skew-symmetric matrices, shape ``(..., 3, 3)``.
        """
        x, y, z = vector.unbind(dim=-1)
        zeros = torch.zeros_like(x)

        skew = torch.stack(
            [
                torch.stack([zeros, -z, y], dim=-1),
                torch.stack([z, zeros, -x], dim=-1),
                torch.stack([-y, x, zeros], dim=-1),
            ],
            dim=-2,
        )

        return skew

    def left_jacobian(self, phi: torch.Tensor) -> torch.Tensor:
        """Compute the left Jacobian :math:`J_l(\\boldsymbol{\\phi})` for SO(3).

        The left Jacobian maps from the tangent space to the Lie group and is
        used for proper linearization in extended Kalman filters on manifolds.

        Parameters
        ----------
        phi : torch.Tensor
            Rotation vectors in the tangent space, shape ``(..., 3)``.

        Returns
        -------
        torch.Tensor
            Left Jacobian matrices, shape ``(..., 3, 3)``.
        """
        self._validate_vector(phi, 3, "phi")

        I3 = torch.eye(3, device=phi.device, dtype=phi.dtype)
        Phi_x = self._skew_symmetric(phi)
        Phi_x2 = torch.matmul(Phi_x, Phi_x)

        theta2 = (phi * phi).sum(dim=-1, keepdim=True)
        small_angle_threshold = self._small_angle_threshold(phi)
        small_angle_mask = theta2 < small_angle_threshold * small_angle_threshold
        theta_safe = torch.sqrt(
            torch.where(small_angle_mask, torch.ones_like(theta2), theta2)
        )

        theta4 = theta2 * theta2
        A_small = 0.5 - theta2 / 24.0 + theta4 / 720.0
        B_small = 1.0 / 6.0 - theta2 / 120.0 + theta4 / 5040.0
        A_large = (1.0 - torch.cos(theta_safe)) / (theta_safe * theta_safe)
        B_large = (theta_safe - torch.sin(theta_safe)) / (theta_safe**3)

        A = torch.where(small_angle_mask, A_small, A_large).unsqueeze(-1)
        B = torch.where(small_angle_mask, B_small, B_large).unsqueeze(-1)
        return I3 + A * Phi_x + B * Phi_x2

    def left_jacobian_inverse(self, phi: torch.Tensor) -> torch.Tensor:
        """Compute the inverse left Jacobian :math:`J_l^{-1}(\\boldsymbol{\\phi})` for SO(3).

        Parameters
        ----------
        phi : torch.Tensor
            Rotation vectors in the tangent space, shape ``(..., 3)``.

        Returns
        -------
        torch.Tensor
            Inverse left Jacobian matrices, shape ``(..., 3, 3)``.
        """
        self._validate_vector(phi, 3, "phi")

        I3 = torch.eye(3, device=phi.device, dtype=phi.dtype)
        Phi_x = self._skew_symmetric(phi)
        Phi_x2 = torch.matmul(Phi_x, Phi_x)
        theta2 = (phi * phi).sum(dim=-1, keepdim=True)
        small_angle_threshold = self._small_angle_threshold(phi)
        small_angle_mask = theta2 < small_angle_threshold * small_angle_threshold
        theta_safe = torch.sqrt(
            torch.where(small_angle_mask, torch.ones_like(theta2), theta2)
        )

        theta4 = theta2 * theta2
        C_small = 1.0 / 12.0 + theta2 / 720.0 + theta4 / 30240.0
        tan_half = torch.tan(0.5 * theta_safe)
        eps = theta_safe.new_tensor(self._eps(theta_safe))
        tan_half_safe = torch.where(
            tan_half.abs() > eps, tan_half, torch.where(tan_half >= 0.0, eps, -eps)
        )
        C_large = (1.0 - 0.5 * theta_safe / tan_half_safe) / (
            theta_safe * theta_safe
        )
        C = torch.where(small_angle_mask, C_small, C_large).unsqueeze(-1)
        return I3 - 0.5 * Phi_x + C * Phi_x2

    def quaternion_to_rotation_matrix(
        self, quaternion: torch.Tensor
    ) -> torch.Tensor:
        """Convert a unit quaternion to a rotation matrix.

        Parameters
        ----------
        quaternion : torch.Tensor
            Unit (or normalizable) quaternions in ``(w, x, y, z)`` order,
            shape ``(..., 4)``.

        Returns
        -------
        torch.Tensor
            Rotation matrices, shape ``(..., 3, 3)``.
        """
        q = self.normalize(quaternion)
        w, x, y, z = q.unbind(dim=-1)

        # Compute rotation matrix elements
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z

        # Construct rotation matrix
        R = torch.stack(
            [
                torch.stack(
                    [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], dim=-1
                ),
                torch.stack(
                    [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], dim=-1
                ),
                torch.stack(
                    [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], dim=-1
                ),
            ],
            dim=-2,
        )

        return R

    # ------------------------------------------------------------------
    # Rotation arithmetic operations
    # ------------------------------------------------------------------

    def rotation_add(
        self, rotation_a: torch.Tensor, rotation_b: torch.Tensor
    ) -> torch.Tensor:
        """Compose two rotations: apply *rotation_a* then *rotation_b*.

        For quaternions this is the Hamilton product
        :math:`q_{\\text{add}} = q_b \\otimes q_a`.

        Parameters
        ----------
        rotation_a : torch.Tensor
            First rotation, shape ``(..., 4)``.
        rotation_b : torch.Tensor
            Second rotation (applied after *rotation_a*), shape ``(..., 4)``.

        Returns
        -------
        torch.Tensor
            Composed rotation, shape ``(..., 4)``.
        """
        composed = self.hamilton_product(rotation_b, rotation_a)
        return self.normalize(composed)

    def rotation_subtract(
        self, rotation_a: torch.Tensor, rotation_b: torch.Tensor
    ) -> torch.Tensor:
        """Apply *rotation_b*'s inverse then *rotation_a*.

        For quaternions this is
        :math:`q_{\\text{sub}} = q_a \\otimes q_b^*`.

        Parameters
        ----------
        rotation_a : torch.Tensor
            Rotation to apply after inverting *rotation_b*, shape
            ``(..., 4)``.
        rotation_b : torch.Tensor
            Rotation to invert, shape ``(..., 4)``.

        Returns
        -------
        torch.Tensor
            Result of applying :math:`b^{-1}` then :math:`a`, shape
            ``(..., 4)``.
        """
        q_b_conjugate = self.conjugate(rotation_b)
        relative = self.hamilton_product(rotation_a, q_b_conjugate)
        return self.normalize(relative)


"""
======================================================================================================
The below code is copied from:
https://github.com/facebookresearch/pytorch3d/blob/master/pytorch3d/transforms/rotation_conversions.py
======================================================================================================
"""

"""
The transformation matrices returned from the functions in this file assume
the points on which the transformation will be applied are column vectors.
i.e. the R matrix is structured as

    R = [
            [Rxx, Rxy, Rxz],
            [Ryx, Ryy, Ryz],
            [Rzx, Rzy, Rzz],
        ]  # (3, 3)

This matrix can be applied to column vectors by post multiplication
by the points e.g.

    points = [[0], [1], [2]]  # (3 x 1) xyz coordinates of a point
    transformed_points = R * points

To apply the same matrix to points which are row vectors, the R matrix
can be transposed and pre multiplied by the points:

e.g.
    points = [[0, 1, 2]]  # (1 x 3) xyz coordinates of a point
    transformed_points = points * R.transpose(1, 0)
"""


def standardize_quaternion(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert a unit quaternion to a standard form: one in which the real
    part is non negative.

    Args:
        quaternions: Quaternions with real part first,
            as tensor of shape (..., 4).

    Returns:
        Standardized quaternions as tensor of shape (..., 4).
    """
    return torch.where(quaternions[..., 0:1] < 0, -quaternions, quaternions)


def quaternion_raw_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Multiply two quaternions.
    Usual torch rules for broadcasting apply.

    Args:
        a: Quaternions as tensor of shape (..., 4), real part first.
        b: Quaternions as tensor of shape (..., 4), real part first.

    Returns:
        The product of a and b, a tensor of quaternions shape (..., 4).
    """
    aw, ax, ay, az = torch.unbind(a, -1)
    bw, bx, by, bz = torch.unbind(b, -1)
    ow = aw * bw - ax * bx - ay * by - az * bz
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    return torch.stack((ow, ox, oy, oz), -1)


def quaternion_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Multiply two quaternions representing rotations, returning the quaternion
    representing their composition, i.e. the versor with nonnegative real part.
    Usual torch rules for broadcasting apply.

    Args:
        a: Quaternions as tensor of shape (..., 4), real part first.
        b: Quaternions as tensor of shape (..., 4), real part first.

    Returns:
        The product of a and b, a tensor of quaternions of shape (..., 4).
    """
    ab = quaternion_raw_multiply(a, b)
    return standardize_quaternion(ab)


def quaternion_invert(quaternion: torch.Tensor) -> torch.Tensor:
    """
    Given a quaternion representing rotation, get the quaternion representing
    its inverse.

    Args:
        quaternion: Quaternions as tensor of shape (..., 4), with real part
            first, which must be versors (unit quaternions).

    Returns:
        The inverse, a tensor of quaternions of shape (..., 4).
    """

    scaling = torch.tensor([1, -1, -1, -1], device=quaternion.device)
    return quaternion * scaling


def quaternion_apply(quaternion: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    """
    Apply the rotation given by a quaternion to a 3D point.
    Usual torch rules for broadcasting apply.

    Args:
        quaternion: Tensor of quaternions, real part first, of shape (..., 4).
        point: Tensor of 3D points of shape (..., 3).

    Returns:
        Tensor of rotated points of shape (..., 3).
    """
    if point.size(-1) != 3:
        raise ValueError(f"Points are not in 3D, {point.shape}.")
    real_parts = point.new_zeros(point.shape[:-1] + (1,))
    point_as_quaternion = torch.cat((real_parts, point), -1)
    out = quaternion_raw_multiply(
        quaternion_raw_multiply(quaternion, point_as_quaternion),
        quaternion_invert(quaternion),
    )
    return out[..., 1:]

__all__ = [
    "QuaternionOperations",
    "standardize_quaternion",
    "quaternion_raw_multiply",
    "quaternion_multiply",
    "quaternion_invert",
    "quaternion_apply",
]
