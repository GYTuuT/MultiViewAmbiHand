"""Condition the frame pose, shape, and camera roles on spatial DINOv3 patches."""

import torch
from torch import Tensor, nn

from common.modules import RoPEAttention


ROOT_QUERY_INDEX = 0
LOCAL_FINGER_QUERY_SLICE = slice(1, 6)
ROOT_RELATIVE_FINGER_QUERY_SLICE = slice(6, 11)
SHAPE_QUERY_INDEX = 11
CAMERA_QUERY_INDEX = 12
NUM_POSE_QUERIES = 13


def select_motion_roles(pose_queries: Tensor) -> Tensor:
    """Select the root and five root-relative finger roles along the query axis.

    Maps (..., 13, Dq) frame queries to (..., 6, Dq) motion queries, in
    root-first MANO rotation order.
    """
    root_query = pose_queries[..., ROOT_QUERY_INDEX, :].unsqueeze(-2)
    finger_queries = pose_queries[..., ROOT_RELATIVE_FINGER_QUERY_SLICE, :]
    return torch.cat((root_query, finger_queries), dim=-2)


class _PoseQueryAttentionBlock(nn.Module):
    """Read visual evidence and exchange it between pose, shape, and camera roles."""

    def __init__(self, width: int, heads: int, ffn_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.cross = RoPEAttention(embed_dim=width, num_heads=heads, drop_rate=0.0)
        self.role_interaction = nn.TransformerEncoderLayer(
            width,
            heads,
            ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def forward(
        self,
        role_queries: Tensor,
        projected_patch_tokens: Tensor,
        patch_grid_hw: tuple[int, int],
    ) -> Tensor:
        """Update (B, 13, Dq) roles using (B, Hp*Wp, Dq) patch keys and values."""
        # Query positions index role slots. Key positions follow the image patch grid.
        role_queries = role_queries + self.cross(
            self.norm(role_queries),
            projected_patch_tokens,
            projected_patch_tokens,
            rope_q_hw=(1, NUM_POSE_QUERIES),
            rope_k_hw=patch_grid_hw,
        )
        return self.role_interaction(role_queries)


class PoseQueryDecoder(nn.Module):
    """Produce one visual condition per frame regression role.

    Learned role queries repeatedly attend to projected DINOv3 patches, then
    interact with one another so each prediction head can use evidence from
    the other roles. Each five-finger group follows MANO rotation order
    (index, middle, pinky, ring, thumb).
    """

    def __init__(
        self, image_dim: int, width: int, heads: int, layers: int, ffn_dim: int
    ):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(1, NUM_POSE_QUERIES, width))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.project = nn.Sequential(
            nn.LayerNorm(image_dim), nn.Linear(image_dim, width)
        )
        self.layers = nn.ModuleList(
            _PoseQueryAttentionBlock(width, heads, ffn_dim) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)

    def forward(
        self, patch_tokens: Tensor, patch_grid_hw: tuple[int, int]
    ) -> Tensor:
        """Decode pose, shape, and camera conditions from the deepest selected level.

        Parameters
        ----------
        patch_tokens : Tensor
            Row-major spatial tokens of shape (B, Hp*Wp, Dv).
        patch_grid_hw : tuple of int
            Patch grid (Hp, Wp), used for key positions in cross-attention.

        Returns
        -------
        Tensor
            Conditions of shape (B, 13, Dq), ordered as root, five local
            finger roles, five root-relative finger roles, shape, and camera.
        """
        projected_patch_tokens = self.project(patch_tokens)
        role_queries = self.queries.expand(patch_tokens.shape[0], -1, -1)
        for layer in self.layers:
            role_queries = layer(role_queries, projected_patch_tokens, patch_grid_hw)
        return self.norm(role_queries)
