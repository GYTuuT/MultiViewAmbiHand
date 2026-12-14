"""Per-edge trimmed quaternion consensus for Motion evidence."""

import math

import torch
from torch import Tensor

from common.utils.geometry.rotation_conversions_native import (
    matrix_to_axis_angle,
    quaternion_to_matrix,
)

from ..geometry import weighted_average_quaternions

__all__ = ["fit_raw_motion_consensus_batch"]


def fit_raw_motion_consensus_batch(
    delta_reference: Tensor, *, outlier_fraction: float = 0.25
) -> Tensor:
    """Fit independent edges with equal source counts, without time smoothing.

    Parameters
    ----------
    delta_reference : Tensor
        (B,E,1,16,4) source-restored wxyz root/root-relative increments.
        All E sources are legal within each edge; source order is preserved.
    outlier_fraction : float
        Fraction of high-distance views to remove, in [0,1). When two
        sources remain, choose the one with the lower distance score.

    Returns
    -------
    Tensor
        (B,1,1,16,4) independent consensuses with input dtype/device.
        Empty batches or edges with E<=1 return a clone of the input.
        Ranking uses the input floating dtype on CPU. Fixed inverse-score
        weights and normalized quaternion sums use float64.
    """
    if len(delta_reference) == 0 or delta_reference.shape[1] <= 1:
        return delta_reference.clone()
    if not math.isfinite(outlier_fraction) or not 0 <= outlier_fraction < 1:
        raise ValueError("outlier_fraction must be finite and in [0,1)")
    quaternions = delta_reference[:, :, 0].detach().cpu()
    rotations = quaternion_to_matrix(quaternions)
    available = torch.ones(rotations.shape[:2], dtype=torch.bool)
    consensus = _fit_trimmed_mean(
        quaternions, rotations, available, outlier_fraction
    )
    return consensus.to(delta_reference)[:, None, None]


def _rank_views(
    rotations: Tensor, mask: Tensor, fraction: float
) -> tuple[Tensor, Tensor]:
    """Rank whole-hand distances once; all factors retain the same sources."""
    retained = mask.clone()
    scores = rotations.new_zeros(mask.shape)
    for t in torch.where(mask.any(1))[0].tolist():
        indices = torch.where(mask[t])[0]
        count = len(indices)
        if count == 1:
            continue
        values = rotations[t, indices]
        angles = matrix_to_axis_angle(
            values[:, None] @ values[None].transpose(-1, -2)
        ).norm(dim=-1)
        distance = (angles[..., 0] + angles[..., 1:].mean(-1)) / 2
        distance = (distance + distance.T) / 2
        distance.fill_diagonal_(0)
        score = distance.sum(-1) / (count - 1)
        scores[t, indices] = score
        order = torch.argsort(score, stable=True)
        remove = (
            0 if count <= 2 else min(count - 2, math.floor(fraction * count + 0.5))
        )
        keep = count - remove
        # Keep the established stable endpoint when two sources remain.
        if keep == 2:
            keep = 1
        retained[t] = False
        retained[t, indices[order[:keep]]] = True
    return retained, scores


def _fit_trimmed_mean(
    quaternions: Tensor, rotations: Tensor, mask: Tensor, fraction: float
) -> Tensor:
    retained, scores = _rank_views(rotations, mask, fraction)
    centers = quaternions.new_zeros(len(quaternions), quaternions.shape[2], 4)
    centers[..., 0] = 1
    for t in torch.where(mask.any(1))[0].tolist():
        indices = torch.where(mask[t])[0]
        selected = retained[t, indices]
        selected_scores = scores[t, indices][selected].double()
        weights = torch.zeros(len(indices), dtype=torch.float64)
        weights[selected] = 1 / (
            selected_scores + selected_scores.mean() * 1e-3 + 1e-12
        )
        weights /= weights.sum()
        reference = scores[t].masked_fill(~retained[t], torch.inf).argmin()
        centers[t] = weighted_average_quaternions(
            quaternions[t, indices].double(),
            weights,
            quaternions[t, reference].double(),
        ).to(quaternions)
    return centers
