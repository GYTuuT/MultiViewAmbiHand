"""Decode adjacent-step root and finger motion from frame roles and causal history."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .frame_pose import regression_head, rotation_matrices
from .memory import CausalMemoryAttention, MotionAttentionLayer, MotionMemory
from .pose_queries import select_motion_roles


def motion_to_global(
    root_delta: Tensor,
    finger_root_relative_delta: Tensor,
    previous_root_rotation: Tensor,
) -> Tensor:
    """Express root-frame finger increments in camera axes.

    With leading batch or time axes, root_delta and previous_root_rotation
    end in (3, 3) and finger_root_relative_delta ends in (15, 3, 3). Given
    Q_cur = delta_Q @ Q_prev, the finger increment in camera axes is
    Q_cur @ delta_F @ Q_prev.T. The returned (..., 16, 3, 3) starts with the
    root increment and appends the 15 finger joint increments in MANO order.
    """
    with torch.autocast(device_type=root_delta.device.type, enabled=False):
        current_root_rotation = root_delta @ previous_root_rotation
        finger_delta_camera = (
            current_root_rotation.unsqueeze(-3)
            @ finger_root_relative_delta
            @ previous_root_rotation.transpose(-1, -2).unsqueeze(-3)
        )
        return torch.cat((root_delta.unsqueeze(-3), finger_delta_camera), dim=-3)


class MotionPairDecoder(nn.Module):
    """Combine adjacent visual observations and causal context into motion roles."""

    def __init__(self, width: int, heads: int, layers: int, ffn_dim: int):
        super().__init__()
        self.project = nn.Linear(3 * width, width)
        self.norm = nn.LayerNorm(width)
        self.queries = nn.Parameter(torch.empty(1, 6, width))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.layers = nn.ModuleList(
            MotionAttentionLayer(width, heads, ffn_dim) for _ in range(layers)
        )

    def forward(
        self,
        current_role_tokens: Tensor,
        previous_role_tokens: Tensor,
        history_context_tokens: Tensor,
    ) -> Tensor:
        """Decode root and finger motion conditions, all inputs and output (B, 6, Dm).

        Pair evidence combines the original role tokens and their differences
        with a contextual read of earlier observations.
        """
        role_token_difference = current_role_tokens - previous_role_tokens
        adjacent_role_features = torch.cat(
            (current_role_tokens, previous_role_tokens, role_token_difference),
            dim=-1,
        )
        projected_pair_features = self.project(adjacent_role_features)
        pair_features = self.norm(history_context_tokens + projected_pair_features)
        motion_queries = self.queries.expand(current_role_tokens.shape[0], -1, -1)
        for layer in self.layers:
            motion_queries = layer(motion_queries, pair_features, pair_features)
        return motion_queries


class MotionDeltaHead(nn.Module):
    """Regress root and finger rotation increments and positive angular scales."""

    def __init__(self, width: int, hidden_dim: int):
        super().__init__()
        self.root = regression_head(width, hidden_dim, 6)
        self.fingers = regression_head(width, hidden_dim, 18)
        self.root_scale = regression_head(width, hidden_dim, 1)
        self.finger_scale = regression_head(width, hidden_dim, 1)

    def forward(
        self, motion_context: Tensor, previous_root: Tensor
    ) -> dict[str, Tensor]:
        """Read (..., 6, Dm) conditions using (..., 3, 3) predecessor root rotations.

        Return root, root-relative finger, and camera-frame joint deltas.
        Scales in radians correspond to the root and each of the five
        fingers' camera-frame motion residuals.
        """
        root_delta = rotation_matrices(self.root(motion_context[..., 0, :]))
        # Merge each finger's three 6D rotations into the 15-joint MANO axis.
        finger_delta_root_relative = rotation_matrices(
            self.fingers(motion_context[..., 1:, :])
            .unflatten(-1, (3, 6))
            .flatten(-3, -2)
        )
        # Calibration updates the scale heads independently of motion evidence.
        scale_context = motion_context.detach()
        root_scale_raw = (
            self.root_scale(scale_context[..., 0, :]).squeeze(-1).float()
        )
        finger_scale_raw = (
            self.finger_scale(scale_context[..., 1:, :]).squeeze(-1).float()
        )
        return {
            "root_delta": root_delta,
            "finger_root_relative_delta": finger_delta_root_relative,
            "global_delta": motion_to_global(
                root_delta, finger_delta_root_relative, previous_root
            ),
            "root_delta_scale_rad": (F.softplus(root_scale_raw) + 1e-6).sqrt(),
            "finger_global_delta_scale_rad": (
                F.softplus(finger_scale_raw) + 1e-6
            ).sqrt(),
        }


class MotionDecoder(nn.Module):
    """Predict causal rotation edges from the root and root-relative frame roles."""

    def __init__(
        self,
        query_dim: int,
        width: int,
        memory: CausalMemoryAttention,
        pair: MotionPairDecoder,
        head: MotionDeltaHead,
    ):
        super().__init__()
        self.projection = nn.Linear(query_dim, width)
        self.memory = memory
        self.pair = pair
        self.head = head

    def forward(
        self,
        pose_queries: Tensor,
        root_rotation: Tensor,
        step_valid: Tensor,
        observation_valid: Tensor,
        continuity: Tensor | None,
        state: MotionMemory | None,
    ) -> tuple[dict[str, Tensor], MotionMemory]:
        """Decode (B, T, ...) motion edges and carry the state to the next chunk.

        The input roles (B, T, 13, Dq) and root rotations (B, T, 3, 3)
        describe canonical crops. The (B, T) masks control timeline advance,
        observations, and allowed incoming edges. Read the old state before
        writing each step to keep the history strictly causal.
        """
        motion_role_queries = select_motion_roles(pose_queries)
        role_tokens = self.projection(motion_role_queries)
        if state is None:
            state = MotionMemory.empty(role_tokens[:, 0], self.memory.capacity)
        motion_contexts, predecessor_root_rotations, observed_pairs = [], [], []
        for step_index, current_role_tokens in enumerate(role_tokens.unbind(1)):
            is_real_step = step_valid[:, step_index].bool()
            has_observation = is_real_step & observation_valid[:, step_index].bool()
            history_context_tokens = self.memory(current_role_tokens, state)
            motion_contexts.append(
                self.pair(
                    current_role_tokens,
                    state.previous_tokens,
                    history_context_tokens,
                )
            )
            predecessor_root_rotations.append(state.previous_root_rotation)
            observed_pairs.append(has_observation & state.previous_observation_valid)
            state = state.advance(
                evidence=history_context_tokens,
                current_tokens=current_role_tokens,
                root=root_rotation[:, step_index],
                step_valid=is_real_step,
                observed=has_observation,
            )
        edges = self.head(
            torch.stack(motion_contexts, dim=1),
            torch.stack(predecessor_root_rotations, dim=1),
        )
        pair_has_observations = torch.stack(observed_pairs, dim=1)
        edges["pair_valid"] = (
            pair_has_observations
            if continuity is None
            else pair_has_observations & continuity.bool()
        )
        return edges, state
