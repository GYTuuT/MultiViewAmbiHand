"""Shared full-angle SO(3) operations for rotation filters."""

import math

import torch
from torch import Tensor

from ..geometry.quaternion_ops import quaternion_invert, quaternion_raw_multiply


def _rotation_exp(phi: Tensor) -> Tensor:
    half_angle = 0.5 * torch.linalg.vector_norm(phi, dim=-1, keepdim=True)
    return torch.cat(
        (torch.cos(half_angle), 0.5 * torch.sinc(half_angle / math.pi) * phi), dim=-1
    )


def _normalize(q: Tensor) -> Tensor:
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)


def _rotation_difference(target: Tensor, reference: Tensor) -> Tensor:
    relative = quaternion_raw_multiply(target, quaternion_invert(reference))
    # At exactly pi, choose a deterministic axis for the q/-q double cover.
    dominant = relative[..., 1:].gather(
        -1, relative[..., 1:].abs().argmax(dim=-1, keepdim=True)
    )
    flip = (relative[..., :1] < 0) | ((relative[..., :1] == 0) & (dominant < 0))
    relative = torch.where(flip, -relative, relative)
    half_angle = torch.atan2(
        torch.linalg.vector_norm(relative[..., 1:], dim=-1, keepdim=True),
        relative[..., :1],
    )
    # sinc supplies the zero-angle limit without data-dependent index tensors.
    return relative[..., 1:] * (2.0 / torch.sinc(half_angle / math.pi))
