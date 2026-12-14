"""Projection heatmap support for candidate pools."""

import torch
import torch.nn.functional as F
from torch import Tensor

from common.utils.geometry.camera_models import PinholeCamera, ProjectionModel

from .geometry import transform_points_to_cameras

__all__ = ["score_projection"]


def score_projection(
    joints_reference: Tensor,
    camera_to_reference: Tensor,
    camera_parameters: Tensor,
    image_to_heatmap: Tensor,
    heatmap: Tensor,
    joint_confidence: Tensor,
    *,
    projection_model: ProjectionModel = PinholeCamera,
) -> Tensor:
    """Return total ``(C,)`` projection support for candidate selection.

    Inputs are reference joints ``(C,21,3)`` in metres, camera-to-reference
    transforms ``(V,4,4)``, model parameters ``(V,3,3)`` (pinhole K)
    or ``(V,6)`` (DS), image-to-heatmap affines
    ``(V,2,3)``, float heatmaps ``(V,21,H,W)`` in [0,1], and confidence
    ``(V,21)``. All tensors share a device and floating dtype.
    Matching leading frame dimensions batch independent pools; scores then
    have shape ``(...,C)``.

    Continuous heatmap coordinates span [0,W] x [0,H]. Invalid model-domain and
    out-of-domain projections contribute zero without removing their joint
    weights from the denominator. All input views contribute equally.
    """
    joints_camera = transform_points_to_cameras(
        joints_reference, camera_to_reference
    )
    image_points, projection_valid = projection_model.project(
        joints_camera.flatten(-3, -2), camera_parameters
    )
    image_points = image_points.reshape(*joints_camera.shape[:-1], 2)
    projection_valid = projection_valid.reshape(joints_camera.shape[:-1])
    homogeneous = torch.cat(
        (image_points, torch.ones_like(image_points[..., :1])), dim=-1
    )
    heatmap_points = torch.einsum(
        "...vij,...vcqj->...vcqi", image_to_heatmap, homogeneous
    )
    height, width = heatmap.shape[-2:]
    inside = (
        (heatmap_points[..., 0] >= 0)
        & (heatmap_points[..., 0] <= width)
        & (heatmap_points[..., 1] >= 0)
        & (heatmap_points[..., 1] <= height)
    )
    supported = projection_valid & inside
    joint_scores = _sample_heatmaps(heatmap_points, heatmap).masked_fill(
        ~supported, 0
    )
    total_confidence = joint_confidence.sum(dim=-1, keepdim=True)
    weights = joint_confidence / torch.where(
        total_confidence > 0, total_confidence, 1.0
    )
    per_view = (joint_scores * weights.unsqueeze(-2)).sum(-1).transpose(-1, -2)
    return per_view.mean(dim=-1)


def _sample_heatmaps(points: Tensor, heatmap: Tensor) -> Tensor:
    candidates, joints = points.shape[-3:-1]
    height, width = heatmap.shape[-2:]
    normalized = torch.stack(
        (points[..., 0] * (2 / width) - 1, points[..., 1] * (2 / height) - 1), dim=-1
    )
    grid = normalized.transpose(-3, -2).reshape(-1, candidates, 1, 2)
    values = F.grid_sample(
        heatmap.reshape(-1, 1, height, width),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return values.reshape(*points.shape[:-3], joints, candidates).transpose(-1, -2)
