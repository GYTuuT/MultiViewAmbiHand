"""Carry track history across chunks and read its causal visual evidence."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class MotionMemory:
    """Carry a batch of independent hand tracks across chunk boundaries.

    The caller feeds the returned state into the next chunk for the same
    ordered tracks. A FIFO stores contextual evidence from earlier steps,
    while separate fields retain the direct predecessor for pair decoding.

    Attributes
    ----------
    memory_tokens : Tensor
        History context tokens of shape (B, K, 6, Dm), oldest to newest along
        the K slots. Roles are root first, then fingers in MANO rotation order.
    memory_valid : Tensor
        Boolean mask of shape (B, K). True marks a slot with visual evidence.
    previous_tokens : Tensor
        Projected visual roles of the direct predecessor, shape (B, 6, Dm).
    previous_root_rotation : Tensor
        Predecessor's FP32 root rotation in canonical camera axes,
        shape (B, 3, 3).
    previous_observation_valid : Tensor
        Boolean flag of shape (B,) indicating an observed predecessor.
    """

    memory_tokens: Tensor
    memory_valid: Tensor
    previous_tokens: Tensor
    previous_root_rotation: Tensor
    previous_observation_valid: Tensor

    @classmethod
    def empty(cls, tokens: Tensor, capacity: int) -> "MotionMemory":
        """Initialize each track with an empty FIFO and an invalid predecessor.

        Parameters
        ----------
        tokens : Tensor
            Reference role tokens of shape (B, 6, Dm) for shape, device,
            and dtype. The initial token storage is zero-filled.
        capacity : int
            Number of historical sampling steps to retain.

        Returns
        -------
        MotionMemory
            State with all valid flags false and FP32 identity root rotations.
        """
        batch, roles, width = tokens.shape
        return cls(
            memory_tokens=tokens.new_zeros(batch, capacity, roles, width),
            memory_valid=tokens.new_zeros(batch, capacity, dtype=torch.bool),
            previous_tokens=torch.zeros_like(tokens),
            previous_root_rotation=torch.eye(
                3, dtype=torch.float32, device=tokens.device
            ).expand(batch, -1, -1),
            previous_observation_valid=tokens.new_zeros(batch, dtype=torch.bool),
        )

    def advance(
        self,
        evidence: Tensor,
        current_tokens: Tensor,
        root: Tensor,
        step_valid: Tensor,
        observed: Tensor,
    ) -> "MotionMemory":
        """Return the state after advancing the tracks with a real sampling step.

        Parameters
        ----------
        evidence : Tensor
            History-conditioned role tokens to append, shape (B, 6, Dm).
        current_tokens : Tensor
            Projected current roles for the next pair, shape (B, 6, Dm).
        root : Tensor
            Current frame root rotation in camera axes, shape (B, 3, 3).
        step_valid : Tensor
            Boolean mask of shape (B,). False preserves the entire track row.
        observed : Tensor
            Boolean observation mask of shape (B,). A real unobserved step
            appends an invalid FIFO slot and invalidates the direct predecessor.

        Returns
        -------
        MotionMemory
            Next state on the same device. The incoming state is read-only.
        """
        stored_history_context = torch.where(observed[:, None, None], evidence, 0.0)
        shifted_memory_tokens = torch.cat(
            (self.memory_tokens[:, 1:], stored_history_context[:, None]), dim=1
        )
        shifted_memory_valid = torch.cat(
            (self.memory_valid[:, 1:], observed[:, None]), dim=1
        )
        return MotionMemory(
            memory_tokens=torch.where(
                step_valid[:, None, None, None],
                shifted_memory_tokens,
                self.memory_tokens,
            ),
            memory_valid=torch.where(
                step_valid[:, None], shifted_memory_valid, self.memory_valid
            ),
            previous_tokens=torch.where(
                step_valid[:, None, None], current_tokens, self.previous_tokens
            ),
            previous_root_rotation=torch.where(
                step_valid[:, None, None], root, self.previous_root_rotation
            ),
            previous_observation_valid=torch.where(
                step_valid, observed, self.previous_observation_valid
            ),
        )


class MotionAttentionLayer(nn.Module):
    """Refine motion roles through cross-attention to historical or pair evidence."""

    def __init__(self, width: int, heads: int, ffn_dim: int):
        super().__init__()
        self.read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, width)
        )
        self.output_norm = nn.LayerNorm(width)

    def forward(
        self,
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Return updated queries with the same shape (B, Nq, Dm).

        Keys and values have shape (B, Nk, Dm). True in the optional Boolean
        key padding mask (B, Nk) excludes a source token.
        """
        update, _ = self.read(
            queries,
            keys,
            values,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        hidden = self.norm(queries + update)
        return self.output_norm(hidden + self.ffn(hidden))


class CausalMemoryAttention(nn.Module):
    """Give current roles access to the visual evidence of earlier sampling steps."""

    def __init__(
        self, width: int, heads: int, layers: int, ffn_dim: int, capacity: int
    ):
        super().__init__()
        if capacity < 1:
            raise ValueError(
                "memory capacity must retain at least one sampling step"
            )
        self.capacity = capacity
        offsets = torch.arange(-capacity, 0).unsqueeze(1)
        frequency = torch.exp(-math.log(10000) * torch.arange(0, width, 2) / width)
        angles = offsets * frequency
        positions = torch.stack((angles.sin(), angles.cos()), -1).flatten(1)[
            :, :width
        ]
        self.slot_positions: Tensor
        self.register_buffer(
            "slot_positions", positions.view(1, capacity, 1, width), persistent=False
        )
        self.layers = nn.ModuleList(
            MotionAttentionLayer(width, heads, ffn_dim) for _ in range(layers)
        )

    def forward(self, tokens: Tensor, state: MotionMemory) -> Tensor:
        """Read (B, K, 6, Dm) historical slots for (B, 6, Dm) current roles.

        The result has shape (B, 6, Dm). Relative sampling-step offsets
        distinguish the age of otherwise similar evidence in the keys.
        """
        # Use the same age for every role in a slot, then merge time and roles.
        memory_keys = (state.memory_tokens + self.slot_positions.to(tokens)).flatten(
            1, 2
        )
        memory_values = state.memory_tokens.flatten(1, 2)
        # MultiheadAttention excludes keys wherever its padding mask is True.
        key_padding_mask = ~state.memory_valid.repeat_interleave(
            tokens.shape[1], dim=1
        )
        history_context_tokens = tokens
        for layer in self.layers:
            history_context_tokens = layer(
                history_context_tokens, memory_keys, memory_values, key_padding_mask
            )
        return history_context_tokens
