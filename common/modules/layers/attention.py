import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# =============================================================================
#     Traditional Attention Modules
# =============================================================================


class PositionalEmbedding:
    """Generate sinusoidal positional encodings for transformer models.

    Provides static methods for creating 1D and 2D positional encodings using
    sine and cosine functions, following the original Transformer architecture.

    Examples
    --------
    >>> pos_1d = PositionalEmbedding.SinCos1D(num_token=196, dim_token=256)
    >>> pos_2d = PositionalEmbedding.SinCos2D(num_token=196, dim_token=256)
    """

    @staticmethod
    def SinCos1D(num_token: int, dim_token: int, cls_token: bool = True) -> Tensor:
        """Generate 1D sinusoidal positional encoding for sequential tokens.

        Parameters
        ----------
        num_token : int
            Number of tokens in the sequence. Must be positive.
        dim_token : int
            Feature dimension per token. Must be positive.
        cls_token : bool, optional
            Whether to prepend a zero CLS token position. Default: True.

        Returns
        -------
        Tensor
            Positional encoding tensor. Shape: (num_token + cls_offset, dim_token),
            where cls_offset is 1 if cls_token=True, else 0.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        # Generate position indices
        pos = torch.arange(0, num_token, dtype=torch.float32).unsqueeze(1)  # (N, 1)
        pos = pos.repeat(1, dim_token)  # (N, D)

        # Generate dimension indices
        dim = torch.arange(0, dim_token, dtype=torch.float32).unsqueeze(0)  # (1, D)
        dim = pos.new_ones(pos.shape) * dim  # (N, D)

        # Calculate denominator for sinusoidal encoding
        div = torch.exp(-math.log(10000) * (2 * (dim // 2) / dim_token))  # (N, D)

        # Apply sin/cos encoding
        pos *= div
        pos[:, 0::2] = torch.sin(pos[:, 0::2])  # Even dimensions use sin
        pos[:, 1::2] = torch.cos(pos[:, 1::2])  # Odd dimensions use cos

        # Prepend CLS token position (zeros)
        if cls_token:
            cls_pos = torch.zeros([1, dim_token], dtype=torch.float32)
            pos = torch.cat([cls_pos, pos], dim=0)  # (1+N, D)

        return pos

    @staticmethod
    def SinCos2D(num_token: int, dim_token: int, cls_token: bool = True) -> Tensor:
        """Generate 2D sinusoidal positional encoding for spatial tokens.

        Creates separate encodings for height and width dimensions, then
        concatenates them to form the final 2D positional encoding.

        Parameters
        ----------
        num_token : int
            Number of tokens (must be a perfect square, e.g., H*W).
        dim_token : int
            Feature dimension per token. Must be divisible by 4.
        cls_token : bool, optional
            Whether to prepend a zero CLS token position. Default: True.

        Returns
        -------
        Tensor
            2D positional encoding tensor. Shape: (num_token + cls_offset, dim_token).

        Raises
        ------
        AssertionError
            If num_token is not a perfect square or dim_token is not divisible by 4.
        """
        # Validate input constraints
        assert math.sqrt(num_token) % 1 == 0.0, "num_token must be a perfect square"
        assert dim_token % 4 == 0.0, "dim_token must be divisible by 4"

        h = w = int(math.sqrt(num_token))

        # Create 2D coordinate grid
        grid = torch.meshgrid(
            torch.arange(0, w, dtype=torch.float32),
            torch.arange(0, h, dtype=torch.float32),
            indexing="xy",
        )
        grid = torch.stack(grid, dim=0).unsqueeze(dim=1)  # (2, H, W, 1)

        # Compute frequency weights
        omega = torch.arange(0, dim_token // 4, dtype=torch.float32)
        omega = 1.0 / 10000 ** ((omega * 2) / (dim_token / 2))

        # Compute height encoding
        emb_h = torch.einsum("k,d->kd", grid[0].reshape(-1), omega)  # (HW, D/4)
        emb_h = torch.cat([torch.sin(emb_h), torch.cos(emb_h)], dim=1)  # (HW, D/2)

        # Compute width encoding
        emb_w = torch.einsum("k,d->kd", grid[1].reshape(-1), omega)  # (HW, D/4)
        emb_w = torch.cat([torch.sin(emb_w), torch.cos(emb_w)], dim=1)  # (HW, D/2)

        # Concatenate height and width encodings
        pos = torch.cat([emb_h, emb_w], dim=1)  # (HW, D)

        # Prepend CLS token position (zeros)
        if cls_token:
            cls_pos = torch.zeros([1, dim_token], dtype=torch.float32)
            pos = torch.cat([cls_pos, pos], dim=0)  # (1+N, D)

        return pos


class Attention(nn.Module):
    """Multi-head attention module using scaled dot-product attention.

    Implements the standard Transformer attention mechanism with separate
    query, key, value projections and optional attention masking.

    Attributes
    ----------
    embed_dim : int
        Output embedding dimension. Shape: N/A.
    embed_num : Optional[int]
        Expected number of query tokens for validation. Shape: N/A.
    k_dim : int
        Key input dimension. Shape: N/A.
    v_dim : int
        Value input dimension. Shape: N/A.
    internal_dim : int
        Internal projection dimension. Shape: N/A.
    num_heads : int
        Number of attention heads. Shape: N/A.
    head_dim : int
        Dimension per attention head. Shape: N/A.
    drop_rate : float
        Dropout probability. Shape: N/A.

    Examples
    --------
    >>> attn = Attention(embed_dim=256, num_heads=8)
    >>> q = torch.randn(2, 10, 256)
    >>> k = torch.randn(2, 20, 256)
    >>> v = torch.randn(2, 20, 256)
    >>> out = attn(q, k, v)  # Shape: (2, 10, 256)
    """

    def __init__(
        self,
        embed_dim: int,
        embed_num: int | None = None,
        k_dim: int | None = None,
        v_dim: int | None = None,
        internal_dim: int | None = None,
        num_heads: int = 8,
        drop_rate: float = 0.1,
    ) -> None:
        """Initialize the multi-head attention module.

        Parameters
        ----------
        embed_dim : int
            Output embedding dimension. Must be positive.
        embed_num : Optional[int], optional
            Expected number of query tokens. Used for validation. Default: None.
        k_dim : Optional[int], optional
            Key input dimension. Default: same as embed_dim.
        v_dim : Optional[int], optional
            Value input dimension. Default: same as embed_dim.
        internal_dim : Optional[int], optional
            Internal projection dimension. Must be divisible by num_heads.
            Default: same as embed_dim.
        num_heads : int, optional
            Number of attention heads. Default: 8.
        drop_rate : float, optional
            Dropout probability. Default: 0.1.

        Raises
        ------
        AssertionError
            If internal_dim is not divisible by num_heads.
        """
        super().__init__()

        # Set basic parameters
        self.embed_dim = embed_dim
        self.embed_num = embed_num
        self.k_dim = k_dim if k_dim is not None else embed_dim
        self.v_dim = v_dim if v_dim is not None else embed_dim
        self.internal_dim = internal_dim if internal_dim is not None else embed_dim

        # Validate and set attention parameters
        assert self.internal_dim % num_heads == 0, (
            "num_heads must divide internal_dim"
        )
        self.num_heads = num_heads
        self.head_dim = self.internal_dim // num_heads
        self.drop_rate = drop_rate

        # Define linear projection layers
        self.q_proj = nn.Linear(self.embed_dim, self.internal_dim)
        self.k_proj = nn.Linear(self.k_dim, self.internal_dim)
        self.v_proj = nn.Linear(self.v_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, self.embed_dim)

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, attn_mask: Tensor | None = None
    ) -> Tensor:
        """Compute multi-head attention between query, key, and value tensors.

        Parameters
        ----------
        q : Tensor
            Query tensor. Shape: (batch_size, Nq, embed_dim).
        k : Tensor
            Key tensor. Shape: (batch_size, Nk, k_dim).
        v : Tensor
            Value tensor. Shape: (batch_size, Nk, v_dim).
        attn_mask : Optional[Tensor], optional
            Attention mask where True indicates positions to attend.
            Shape: (batch_size, Nq, Nk). Default: None.

        Returns
        -------
        Tensor
            Attention output tensor. Shape: (batch_size, Nq, embed_dim).

        Raises
        ------
        AssertionError
            If embed_num is set and query token count does not match.
            If key and value have different sequence lengths.
            If attention mask shape does not match (B, Nq, Nk).
        """
        # Validate input tensor dimensions
        if self.embed_num is not None:
            assert q.shape[-2] == self.embed_num, (
                "Num_tokens of Q must match embed_num"
            )

        assert k.shape[1] == v.shape[1], "Num_tokens of K and V must be the same"
        B, Nq, Nk = q.shape[0], q.shape[1], k.shape[1]

        # Expand attention mask for multi-head format
        if attn_mask is not None:
            assert attn_mask.shape == (B, Nq, Nk), (
                "Attention mask must have shape (B, N_q, N_k)"
            )
            attn_mask = attn_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)

        # Project and reshape to multi-head format
        q = (
            self.q_proj(q)
            .reshape(B, Nq, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(k)
            .reshape(B, Nk, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(v)
            .reshape(B, Nk, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        # Shape after reshape: (B, num_heads, N, head_dim)

        # Compute scaled dot-product attention
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop_rate
        )

        # Reshape and project output
        out = out.transpose(1, 2).reshape(B, Nq, self.internal_dim)
        out = self.out_proj(out)

        return out


# =============================================================================
#     RoPE Attention Modules
# =============================================================================


def _rope_rotate_half(x: Tensor) -> Tensor:
    """Rotate tensor halves for RoPE by swapping and negating."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    """Apply rotary positional embedding using precomputed sin/cos values."""
    return (x * cos) + (_rope_rotate_half(x) * sin)


class RopePositionEmbedding(nn.Module):
    """Generate rotary positional embeddings (RoPE) for 2D spatial tokens.

    Creates sine and cosine tensors for axial RoPE encoding, supporting
    multiple coordinate normalization methods and training-time augmentations.

    Attributes
    ----------
    dim_per_head : int
        Dimension per attention head. Shape: N/A.
    rope_base : Optional[float]
        Base frequency for exponential scaling. Shape: N/A.
    min_period : Optional[float]
        Minimum period when using period range. Shape: N/A.
    max_period : Optional[float]
        Maximum period when using period range. Shape: N/A.
    coord_normalization : Literal["min", "max", "separate"]
        Coordinate normalization method. Shape: N/A.
    shift_range : Optional[float]
        Random shift range for augmentation. Shape: N/A.
    jitter_range : Optional[float]
        Random jitter range for augmentation. Shape: N/A.
    rescale_range : Optional[float]
        Random rescale range for augmentation. Shape: N/A.
    periods : Tensor
        Period values for each frequency dimension. Shape: (dim_per_head // 4,).

    Examples
    --------
    >>> rope = RopePositionEmbedding(embed_dim=256, num_heads=8)
    >>> sin, cos = rope(H=14, W=14)
    >>> sin.shape  # (196, 32)
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int,
        rope_base: float | None = 100.0,
        min_period: float | None = None,
        max_period: float | None = None,
        coord_normalization: Literal["min", "max", "separate"] = "separate",
        shift_range: float | None = None,
        jitter_range: float | None = None,
        rescale_range: float | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        """Initialize the RoPE position embedding generator.

        Parameters
        ----------
        embed_dim : int
            Total embedding dimension. Must be divisible by 4 * num_heads.
        num_heads : int
            Number of attention heads for computing dim_per_head.
        rope_base : Optional[float], optional
            Base frequency for exponential scaling. Mutually exclusive with
            min_period/max_period. Default: 100.0.
        min_period : Optional[float], optional
            Minimum period for frequency range. Must be specified with max_period.
        max_period : Optional[float], optional
            Maximum period for frequency range. Must be specified with min_period.
        coord_normalization : Literal["min", "max", "separate"], optional
            Coordinate normalization method. Default: "separate".
        shift_range : Optional[float], optional
            Random coordinate shift range during training. Default: None.
        jitter_range : Optional[float], optional
            Random coordinate jitter range during training. Default: None.
        rescale_range : Optional[float], optional
            Random coordinate rescale range during training. Default: None.
        dtype : Optional[torch.dtype], optional
            Data type for period buffer. Default: None (uses torch.float32).
        device : Optional[torch.device], optional
            Device for period buffer. Default: None.

        Raises
        ------
        ValueError
            If embed_dim is not divisible by 4 * num_heads.
            If neither rope_base nor (min_period, max_period) is provided,
            or if both are provided simultaneously.
        """
        super().__init__()

        # Validate input parameters
        if embed_dim % (4 * num_heads) != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by 4 * num_heads ({4 * num_heads})"
            )

        has_periods = min_period is not None and max_period is not None
        if (rope_base is None and not has_periods) or (
            rope_base is not None and has_periods
        ):
            raise ValueError(
                "Provide either rope_base or (min_period, max_period), but not both."
            )

        # Store configuration parameters
        self.dim_per_head = embed_dim // num_heads
        self.rope_base = rope_base
        self.min_period = min_period
        self.max_period = max_period
        self.coord_normalization = coord_normalization
        self.shift_range = shift_range
        self.jitter_range = jitter_range
        self.rescale_range = rescale_range
        self.dtype = dtype

        # Initialize period buffer
        buffer = torch.empty(self.dim_per_head // 4, device=device, dtype=dtype)
        self.register_buffer("periods", buffer, persistent=True)
        self.periods: Tensor
        self._init_weights()

    def forward(
        self,
        *,
        H: int,
        W: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Generate sin/cos tensors for rotary positional embedding.

        Parameters
        ----------
        H : int
            Spatial height (number of rows). Must be positive.
        W : int
            Spatial width (number of columns). Must be positive.
        dtype : Optional[torch.dtype], optional
            Output tensor data type. Default: uses self.dtype or torch.float32.
        device : Optional[torch.device], optional
            Output tensor device. Default: uses self.periods.device.

        Returns
        -------
        Tuple[Tensor, Tensor]
            (sin, cos) tensor pair for RoPE. Shape: (H*W, dim_per_head) each.

        Raises
        ------
        ValueError
            If coord_normalization has an unknown value.

        Notes
        -----
        During training, applies random augmentations if configured:
        - shift_range: adds uniform random offset to coordinates
        - jitter_range: multiplies coordinates by log-uniform random factor
        - rescale_range: multiplies both axes by same log-uniform factor
        """
        # Set output tensor properties
        tensor_dtype = dtype or self.dtype or torch.float32
        tensor_device = device or self.periods.device
        tensor_kwargs = {"device": tensor_device, "dtype": tensor_dtype}

        # Generate normalized coordinates based on method
        if self.coord_normalization == "max":
            max_hw = max(H, W)
            coords_h = torch.arange(0.5, H, **tensor_kwargs) / max_hw
            coords_w = torch.arange(0.5, W, **tensor_kwargs) / max_hw
        elif self.coord_normalization == "min":
            min_hw = min(H, W)
            coords_h = torch.arange(0.5, H, **tensor_kwargs) / min_hw
            coords_w = torch.arange(0.5, W, **tensor_kwargs) / min_hw
        elif self.coord_normalization == "separate":
            coords_h = torch.arange(0.5, H, **tensor_kwargs) / H
            coords_w = torch.arange(0.5, W, **tensor_kwargs) / W
        else:
            raise ValueError(
                f"Unknown coord_normalization: {self.coord_normalization}"
            )

        # Create 2D coordinate grid
        coords = torch.stack(
            torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1
        ).flatten(0, 1)  # (H*W, 2)
        coords = 2.0 * coords - 1.0  # Normalize to [-1, 1]

        # Apply training-time augmentations
        if self.training and self.shift_range is not None:
            shift_hw = torch.empty(2, **tensor_kwargs).uniform_(
                -self.shift_range, self.shift_range
            )
            coords = coords + shift_hw[None, :]

        if self.training and self.jitter_range is not None:
            jitter_max = math.log(self.jitter_range)
            jitter_min = -jitter_max
            jitter_hw = (
                torch.empty(2, **tensor_kwargs)
                .uniform_(jitter_min, jitter_max)
                .exp()
            )
            coords = coords * jitter_hw[None, :]

        if self.training and self.rescale_range is not None:
            rescale_max = math.log(self.rescale_range)
            rescale_min = -rescale_max
            rescale_hw = (
                torch.empty(1, **tensor_kwargs)
                .uniform_(rescale_min, rescale_max)
                .exp()
            )
            coords = coords * rescale_hw

        # Compute angles for sin/cos encoding
        periods = self.periods.to(device=tensor_device, dtype=tensor_dtype)
        periods_expanded = periods[None, None, :]  # (1, 1, D//4)
        angles = (
            2 * math.pi * coords[:, :, None] / periods_expanded
        )  # (H*W, 2, D//4)
        angles = angles.flatten(1, 2)  # (H*W, D//2)
        angles = angles.tile(2)  # (H*W, D)

        cos = torch.cos(angles)
        sin = torch.sin(angles)

        return sin, cos

    def _init_weights(self) -> None:
        """Compute period values for each frequency dimension."""
        device = self.periods.device
        dtype = self.periods.dtype
        num_freqs = self.dim_per_head // 4

        if self.rope_base is not None:
            # Use exponentially growing frequency baseline
            indices = torch.arange(num_freqs, device=device, dtype=dtype)
            exponents = 2 * indices / (self.dim_per_head // 2)
            periods = self.rope_base**exponents
        else:
            # Use specified min/max period range
            assert self.min_period is not None and self.max_period is not None
            base_ratio = self.max_period / self.min_period
            exponents = torch.linspace(
                0.0, 1.0, num_freqs, device=device, dtype=dtype
            )
            periods = base_ratio**exponents
            periods = (periods / base_ratio) * self.max_period

        self.periods.data = periods


class RoPEAttention(Attention):
    """Attention module with integrated rotary positional embedding (RoPE).

    Extends standard multi-head attention by applying RoPE encoding to query
    and key projections, enabling better relative position understanding.

    Attributes
    ----------
    rope_dtype : torch.dtype
        Data type for RoPE computation. Shape: N/A.
    rope_embedding : RopePositionEmbedding
        RoPE encoding generator module. Shape: N/A.

    Examples
    --------
    >>> attn = RoPEAttention(embed_dim=256, num_heads=8)
    >>> q = torch.randn(2, 196, 256)
    >>> k = torch.randn(2, 196, 256)
    >>> v = torch.randn(2, 196, 256)
    >>> out = attn(q, k, v, rope_q_hw=(14, 14), rope_k_hw=(14, 14))
    """

    def __init__(
        self,
        embed_dim: int,
        embed_num: int | None = None,
        k_dim: int | None = None,
        v_dim: int | None = None,
        internal_dim: int | None = None,
        *,
        rope_base: float | None = 100.0,
        rope_min_period: float | None = None,
        rope_max_period: float | None = None,
        coord_normalization: Literal["min", "max", "separate"] = "separate",
        rope_shift_range: float | None = None,
        rope_jitter_range: float | None = None,
        rope_rescale_range: float | None = None,
        rope_dtype: torch.dtype | None = None,
        **kwargs,
    ) -> None:
        """Initialize the RoPE attention module.

        Parameters
        ----------
        embed_dim : int
            Output embedding dimension.
        embed_num : Optional[int], optional
            Expected number of query tokens. Default: None.
        k_dim : Optional[int], optional
            Key input dimension. Default: same as embed_dim.
        v_dim : Optional[int], optional
            Value input dimension. Default: same as embed_dim.
        internal_dim : Optional[int], optional
            Internal projection dimension. Must be divisible by 4 * num_heads.
            Default: same as embed_dim.
        rope_base : Optional[float], optional
            RoPE base frequency. Default: 100.0.
        rope_min_period : Optional[float], optional
            Minimum period for frequency range.
        rope_max_period : Optional[float], optional
            Maximum period for frequency range.
        coord_normalization : Literal["min", "max", "separate"], optional
            Coordinate normalization method. Default: "separate".
        rope_shift_range : Optional[float], optional
            Coordinate shift range for training augmentation.
        rope_jitter_range : Optional[float], optional
            Coordinate jitter range for training augmentation.
        rope_rescale_range : Optional[float], optional
            Coordinate rescale range for training augmentation.
        rope_dtype : Optional[torch.dtype], optional
            Data type for RoPE computation. Default: torch.float32.
        **kwargs
            Additional arguments passed to parent Attention class.

        Raises
        ------
        ValueError
            If internal_dim is not divisible by 4 * num_heads.
        AssertionError
            If head_dim is not even (required for RoPE).
        """
        # Initialize parent attention module
        super().__init__(embed_dim, embed_num, k_dim, v_dim, internal_dim, **kwargs)

        # Validate RoPE dimension constraints
        if self.internal_dim % (4 * self.num_heads) != 0:
            raise ValueError(
                f"internal_dim ({self.internal_dim}) must be divisible by 4 * num_heads ({4 * self.num_heads})"
            )
        assert self.head_dim % 2 == 0, "head_dim must be even for RoPE"

        # Configure RoPE embedding parameters
        rope_dtype = rope_dtype or torch.float32
        rope_kwargs = {
            "num_heads": self.num_heads,
            "coord_normalization": coord_normalization,
            "shift_range": rope_shift_range,
            "jitter_range": rope_jitter_range,
            "rescale_range": rope_rescale_range,
            "dtype": rope_dtype,
        }

        # Set frequency parameters
        if rope_base is not None:
            rope_kwargs["rope_base"] = rope_base
        elif rope_min_period is not None and rope_max_period is not None:
            rope_kwargs["min_period"] = rope_min_period
            rope_kwargs["max_period"] = rope_max_period
        else:
            rope_kwargs["rope_base"] = 10000.0

        self.rope_dtype = rope_dtype
        self.rope_embedding = RopePositionEmbedding(
            embed_dim=self.internal_dim, **rope_kwargs
        )

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        attn_mask: Tensor | None = None,
        *,
        rope_q_hw: tuple[int, int] | None = None,
        rope_k_hw: tuple[int, int] | None = None,
    ) -> Tensor:
        """Compute multi-head attention with rotary positional embedding.

        Parameters
        ----------
        q : Tensor
            Query tensor. Shape: (batch_size, Nq, embed_dim).
        k : Tensor
            Key tensor. Shape: (batch_size, Nk, k_dim).
        v : Tensor
            Value tensor. Shape: (batch_size, Nk, v_dim).
        attn_mask : Optional[Tensor], optional
            Attention mask. Shape: (batch_size, Nq, Nk). Default: None.
        rope_q_hw : Optional[Tuple[int, int]], optional
            Spatial layout (H, W) for query tokens. Default: auto-inferred.
        rope_k_hw : Optional[Tuple[int, int]], optional
            Spatial layout (H, W) for key tokens. Default: auto-inferred.

        Returns
        -------
        Tensor
            Attention output with RoPE applied. Shape: (batch_size, Nq, embed_dim).

        Raises
        ------
        AssertionError
            If embed_num is set and query token count does not match.
            If key and value have different sequence lengths.
            If attention mask shape is invalid.
        ValueError
            If provided rope_hw does not match token count.
        """
        # Validate input tensors
        if self.embed_num is not None:
            assert q.shape[-2] == self.embed_num, (
                "Num_tokens of Q must be the same as embed_num"
            )

        assert k.shape[1] == v.shape[1], "Num_tokens of K and V must be the same"
        B, Nq, Nk = q.shape[0], q.shape[1], k.shape[1]

        # Expand attention mask for multi-head format
        if attn_mask is not None:
            assert attn_mask.shape == (B, Nq, Nk), (
                "Attention mask must have shape [B, N_q, N_k]"
            )
            attn_mask = attn_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)

        # Project and reshape to multi-head format
        q = (
            self.q_proj(q)
            .reshape(B, Nq, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(k)
            .reshape(B, Nk, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(v)
            .reshape(B, Nk, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        # Resolve spatial layouts for RoPE
        q_hw = self._resolve_hw(Nq, rope_q_hw, label="query")
        k_hw = self._resolve_hw(Nk, rope_k_hw, label="key")

        # Generate RoPE encoding for query
        sin_q, cos_q = self.rope_embedding(
            H=q_hw[0], W=q_hw[1], dtype=self.rope_dtype, device=q.device
        )

        # Generate RoPE encoding for key (reuse if same layout)
        if k_hw == q_hw:
            sin_k, cos_k = sin_q, cos_q
        else:
            sin_k, cos_k = self.rope_embedding(
                H=k_hw[0], W=k_hw[1], dtype=self.rope_dtype, device=k.device
            )

        # Apply RoPE to query and key
        q = self._apply_rope_tensor(q, sin_q, cos_q)
        k = self._apply_rope_tensor(k, sin_k, cos_k)

        # Compute scaled dot-product attention
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop_rate
        )

        # Reshape and project output
        out = out.transpose(1, 2).reshape(B, Nq, self.internal_dim)
        out = self.out_proj(out)

        return out

    def _resolve_hw(
        self, length: int, hw: tuple[int, int] | None, *, label: str
    ) -> tuple[int, int]:
        """Resolve spatial layout from token count or explicit specification."""
        if hw is not None:
            if hw[0] * hw[1] != length:
                raise ValueError(
                    f"Provided RoPE shape {hw} for {label} does not match token count {length}."
                )
            return hw

        # Attempt to infer square layout
        root = int(math.sqrt(length))
        if root * root == length:
            return root, root

        # Fall back to 1D layout
        return 1, length

    def _apply_rope_tensor(self, tensor: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
        """Apply RoPE encoding to a multi-head tensor."""
        # Ensure dtype/device compatibility
        sin = sin.to(device=tensor.device, dtype=tensor.dtype)
        cos = cos.to(device=tensor.device, dtype=tensor.dtype)

        return _rope_apply(tensor, sin, cos)


class SelfRoPEAttentionBlock(nn.Module):
    """Transformer self-attention block with RoPE and pre-normalization.

    Implements a standard Transformer encoder block with integrated RoPE
    positional encoding, layer normalization, and feed-forward network.

    Attributes
    ----------
    norm1 : nn.LayerNorm
        Pre-attention layer normalization. Shape: N/A.
    norm2 : nn.LayerNorm
        Pre-FFN layer normalization. Shape: N/A.
    dropout : nn.Dropout
        Dropout layer for residual connections. Shape: N/A.
    attention : RoPEAttention
        Self-attention module with RoPE. Shape: N/A.
    ffn : nn.Sequential
        Feed-forward network with GELU activation. Shape: N/A.

    Examples
    --------
    >>> block = SelfRoPEAttentionBlock(feat_dim=256, num_heads=8)
    >>> x = torch.randn(2, 196, 256)
    >>> out = block(x, rope_hw=(14, 14))
    """

    def __init__(
        self,
        feat_dim: int,
        feat_num: int | None = None,
        num_heads: int = 8,
        drop_rate: float = 0.1,
        hidden_expansion: int = 1,
        **rope_kwargs,
    ) -> None:
        """Initialize the self-attention block with RoPE.

        Parameters
        ----------
        feat_dim : int
            Feature dimension. Must be divisible by num_heads.
        feat_num : Optional[int], optional
            Expected number of tokens. Default: None.
        num_heads : int, optional
            Number of attention heads. Default: 8.
        drop_rate : float, optional
            Dropout probability. Default: 0.1.
        hidden_expansion : int, optional
            FFN hidden layer expansion factor. Default: 1.
        **rope_kwargs
            Additional arguments passed to RoPEAttention.

        Raises
        ------
        ValueError
            If feat_dim is not divisible by num_heads.
        AssertionError
            If hidden_expansion results in non-positive hidden dimension.
        """
        super().__init__()

        # Validate dimension compatibility
        if feat_dim % num_heads != 0:
            raise ValueError(
                f"Feature dimension {feat_dim} must be divisible by number of heads {num_heads}"
            )

        # Normalization and dropout layers
        self.norm1 = nn.LayerNorm(feat_dim)
        self.norm2 = nn.LayerNorm(feat_dim)
        self.dropout = nn.Dropout(drop_rate)

        # RoPE self-attention layer
        self.attention = RoPEAttention(
            feat_dim,
            feat_num,
            num_heads=num_heads,
            drop_rate=drop_rate,
            **rope_kwargs,
        )

        # Feed-forward network
        hidden_dim = int(feat_dim * hidden_expansion)
        assert hidden_dim > 0, "FFN hidden dimension must be greater than zero"
        self.ffn = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(hidden_dim, feat_dim),
            nn.Dropout(drop_rate),
        )

    def forward(
        self, x: Tensor, *, rope_hw: tuple[int, int] | None = None
    ) -> Tensor:
        """Apply self-attention block with residual connections.

        Parameters
        ----------
        x : Tensor
            Input tensor. Shape: (batch_size, N, feat_dim).
        rope_hw : Optional[Tuple[int, int]], optional
            Spatial layout (H, W) for RoPE encoding. Default: auto-inferred.

        Returns
        -------
        Tensor
            Output tensor. Shape: (batch_size, N, feat_dim).

        Raises
        ------
        None
            This method does not raise any exceptions beyond those from sublayers.
        """
        # Pre-norm self-attention with residual
        x_norm = self.norm1(x)
        attention_output = self.attention(
            x_norm, x_norm, x_norm, rope_q_hw=rope_hw, rope_k_hw=rope_hw
        )
        x = x + self.dropout(attention_output)

        # Pre-norm FFN with residual
        x_norm = self.norm2(x)
        ffn_output = self.ffn(x_norm)
        x = x + self.dropout(ffn_output)

        return x


class CrossRoPEAttentionBlock(nn.Module):
    """Transformer cross-attention block with RoPE and pre-normalization.

    Implements a Transformer cross-attention block for processing relationships
    between two different sequences, with integrated RoPE encoding.

    Attributes
    ----------
    norm1_query : nn.LayerNorm
        Pre-attention normalization for query. Shape: N/A.
    norm1_key_value : nn.LayerNorm
        Pre-attention normalization for key/value. Shape: N/A.
    norm2 : nn.LayerNorm
        Pre-FFN layer normalization. Shape: N/A.
    dropout : nn.Dropout
        Dropout layer for residual connections. Shape: N/A.
    attention : RoPEAttention
        Cross-attention module with RoPE. Shape: N/A.
    ffn : nn.Sequential
        Feed-forward network with GELU activation. Shape: N/A.

    Examples
    --------
    >>> block = CrossRoPEAttentionBlock(feat_dim=256, num_heads=8)
    >>> query = torch.randn(2, 21, 256)
    >>> key_value = torch.randn(2, 196, 256)
    >>> out = block(query, key_value, query_hw=(3, 7), key_value_hw=(14, 14))
    """

    def __init__(
        self,
        feat_dim: int,
        feat_num: int | None = None,
        num_heads: int = 8,
        drop_rate: float = 0.1,
        hidden_expansion: int = 1,
        **rope_kwargs,
    ) -> None:
        """Initialize the cross-attention block with RoPE.

        Parameters
        ----------
        feat_dim : int
            Feature dimension. Must be divisible by num_heads.
        feat_num : Optional[int], optional
            Expected number of query tokens. Default: None.
        num_heads : int, optional
            Number of attention heads. Default: 8.
        drop_rate : float, optional
            Dropout probability. Default: 0.1.
        hidden_expansion : int, optional
            FFN hidden layer expansion factor. Default: 1.
        **rope_kwargs
            Additional arguments passed to RoPEAttention.

        Raises
        ------
        ValueError
            If feat_dim is not divisible by num_heads.
        AssertionError
            If hidden_expansion results in non-positive hidden dimension.
        """
        super().__init__()

        # Validate dimension compatibility
        if feat_dim % num_heads != 0:
            raise ValueError(
                f"Feature dimension {feat_dim} must be divisible by number of heads {num_heads}"
            )

        # Normalization and dropout layers
        self.norm1_query = nn.LayerNorm(feat_dim)
        self.norm1_key_value = nn.LayerNorm(feat_dim)
        self.norm2 = nn.LayerNorm(feat_dim)
        self.dropout = nn.Dropout(drop_rate)

        # RoPE cross-attention layer
        self.attention = RoPEAttention(
            feat_dim,
            feat_num,
            num_heads=num_heads,
            drop_rate=drop_rate,
            **rope_kwargs,
        )

        # Feed-forward network
        hidden_dim = int(feat_dim * hidden_expansion)
        assert hidden_dim > 0, "FFN hidden dimension must be greater than zero"
        self.ffn = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(hidden_dim, feat_dim),
            nn.Dropout(drop_rate),
        )

    def forward(
        self,
        query: Tensor,
        key_value: Tensor,
        *,
        query_hw: tuple[int, int] | None = None,
        key_value_hw: tuple[int, int] | None = None,
    ) -> Tensor:
        """Apply cross-attention block with residual connections.

        Parameters
        ----------
        query : Tensor
            Query tensor. Shape: (batch_size, Nq, feat_dim).
        key_value : Tensor
            Key and value tensor. Shape: (batch_size, Nk, feat_dim).
        query_hw : Optional[Tuple[int, int]], optional
            Spatial layout (Hq, Wq) for query RoPE. Default: auto-inferred.
        key_value_hw : Optional[Tuple[int, int]], optional
            Spatial layout (Hk, Wk) for key/value RoPE. Default: auto-inferred.

        Returns
        -------
        Tensor
            Output tensor. Shape: (batch_size, Nq, feat_dim), same as query.

        Raises
        ------
        None
            This method does not raise any exceptions beyond those from sublayers.
        """
        # Normalize query and key_value separately
        query_norm = self.norm1_query(query)
        key_value_norm = self.norm1_key_value(key_value)

        # Cross-attention with residual
        cross_attention_output = self.attention(
            query_norm,
            key_value_norm,
            key_value_norm,
            rope_q_hw=query_hw,
            rope_k_hw=key_value_hw,
        )
        x = query + self.dropout(cross_attention_output)

        # Pre-norm FFN with residual
        x_norm = self.norm2(x)
        ffn_output = self.ffn(x_norm)
        x = x + self.dropout(ffn_output)

        return x


if __name__ == "__main__":
    # Create RoPE attention model
    model = RoPEAttention(embed_dim=256, embed_num=21, num_heads=4, drop_rate=0.1)

    # Create example input tensors
    q = torch.randn(2, 21, 256)  # (batch_size=2, num_tokens=21, embed_dim=256)
    k = torch.randn(2, 21 * 5, 256)  # (batch_size=2, num_tokens=105, embed_dim=256)
    v = torch.randn(2, 21 * 5, 256)  # (batch_size=2, num_tokens=105, embed_dim=256)

    # Forward pass
    out = model(q, k, v)
    print(f"Output shape: {out.shape}")  # Expected: torch.Size([2, 21, 256])

    # Commented backup test code
    # Standard multi-head attention test example
    # a = torch.randn(1, 2, 5)
    # b = torch.randn(1, 3, 5)
    # c = torch.randn(1, 3, 5)
    # mask = torch.randn(1, 2, 3) > 0.0
    # print(mask)
    # d = F.scaled_dot_product_attention(a, b, c, attn_mask=mask)
    # print(d.shape)
    # exit()
