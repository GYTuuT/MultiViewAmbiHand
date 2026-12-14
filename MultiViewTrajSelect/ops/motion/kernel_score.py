"""Quaternion-kernel scoring of candidate Motion increments."""

import math
from typing import Literal

import torch
from torch import Tensor

from common.utils.geometry.quaternion_ops import quaternion_raw_multiply
from common.utils.geometry.rotation_conversions_native import matrix_to_quaternion

__all__ = ["score_consensus_endpoints", "score_motion_delta_views"]


def score_consensus_endpoints(
    previous: Tensor,
    current: Tensor,
    consensus: Tensor,
    *,
    bandwidth_rad: float,
    edge_block_size: int,
    component: Literal["anchor", "fingers", "all"],
) -> Tensor:
    """Score (...,M,16,4) wxyz endpoints against one (...,16,4) left increment.

    The absolute dot of current with consensus × previous equals the absolute
    dot of the candidate increment with consensus. Each time edge retains
    its own root and cumulative root-relative rotations. Return (...,M,N)
    anchor scores, (...,5,M,N) finger scores, or (...,6,M,N) with anchor first.
    """
    predicted = quaternion_raw_multiply(consensus.unsqueeze(-3), previous)
    rows, columns = previous.size(-3), current.size(-3)
    count = {"anchor": 1, "fingers": 5, "all": 6}[component]
    result = previous.new_empty(*previous.shape[:-3], count, rows, columns)
    col_step = min(columns, edge_block_size)
    row_step = max(1, edge_block_size // col_step)
    scale = 4.0 / bandwidth_rad**2
    for row in range(0, rows, row_step):
        left = slice(row, row + row_step)
        for col in range(0, columns, col_step):
            right = slice(col, col + col_step)
            dot = torch.einsum(
                "...ijq,...kjq->...ikj",
                predicted[..., left, :, :],
                current[..., right, :, :],
            )
            joint = scale * (dot.abs().clamp_max(1) - 1)
            if component != "fingers":
                result[..., 0, left, right] = (
                    joint[..., 0] + joint[..., 1:].mean(-1)
                ) / 2
            if component != "anchor":
                support = joint[..., 1:].unflatten(-1, (5, 3)).mean(-1) / 10
                result[..., -5:, left, right] = support.movedim(-1, -3)
    return result.squeeze(-3) if component == "anchor" else result


def score_motion_delta_views(
    previous_factors: Tensor,
    current_factors: Tensor,
    random_delta_reference: Tensor,
    *,
    bandwidth_rad: float,
    edge_block_size: int,
    include_fingers: bool,
) -> Tensor:
    """Score root/root-relative candidate increments against each Motion source.

    For each candidate pair and joint, kernels are averaged over samples before
    taking the log. Root and mean finger log supports each carry half the source score.
    This preserves the sample mixture and the nonpositive DP edge-score scale.

    Parameters
    ----------
    previous_factors, current_factors : Tensor
        Root and cumulative root-relative rotations ``(...,M_previous,16,3,3)`` and
        ``(...,M_current,16,3,3)`` in one reference frame. Leading dimensions
        batch independent time edges.
    random_delta_reference : Tensor
        Root/root-relative increments ``(...,E,S,16,4)`` in unit wxyz quaternions, with
        positive source/sample counts. One consensus uses E=S=1. Inputs are
        expected to share floating dtype and device.
    bandwidth_rad : float
        Expected positive kernel bandwidth in radians.
    edge_block_size : int
        Expected positive candidate-pair block size, bounding kernel memory.
    include_fingers : bool
        Include the five MANO finger supports, each with one-tenth hand weight.

    Returns
    -------
    Tensor
        Nonpositive log supports ``(...,M_previous,M_current,E)`` on the input
        device and dtype. With include_fingers, the shape is
        ``(...,6,M_previous,M_current,E)`` with the anchor first, then five
        fingers in MANO parameter order. Higher is better.
    """
    previous_count, current_count = (
        previous_factors.shape[-4],
        current_factors.shape[-4],
    )
    batch = previous_factors.shape[:-4]
    sources, samples = random_delta_reference.shape[-4:-2]
    pairs = previous_count * current_count
    component_shape = (6,) if include_fingers else ()
    result = previous_factors.new_empty((*batch, *component_shape, pairs, sources))
    for start in range(0, pairs, edge_block_size):
        stop = min(start + edge_block_size, pairs)
        edge = torch.arange(start, stop, device=previous_factors.device)
        delta = current_factors[
            ..., edge % current_count, :, :, :
        ] @ previous_factors[..., edge // current_count, :, :, :].transpose(-1, -2)
        quat = matrix_to_quaternion(delta)
        dots = torch.einsum("...kjq,...esjq->...ekjs", quat, random_delta_reference)
        log_kernel = (4.0 / bandwidth_rad**2) * (dots.abs().clamp_max(1) - 1)
        joint_support = torch.logsumexp(log_kernel, -1) - math.log(samples)
        support = (joint_support[..., 0] + joint_support[..., 1:].mean(-1)) / 2
        if include_fingers:
            fingers = joint_support[..., 1:].unflatten(-1, (5, 3)).mean(-1) / 10
            support = torch.cat((support[..., None], fingers), -1).movedim(-1, -3)
        result[..., start:stop, :] = support.transpose(-1, -2)
    return result.reshape(
        *batch, *component_shape, previous_count, current_count, sources
    )
