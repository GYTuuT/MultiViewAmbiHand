"""Central-camera triangulation with consensus in native image pixels."""

from itertools import combinations

import torch
from torch import Tensor

from common.utils.geometry.camera_models import ProjectionModel

__all__ = ["triangulate_points_rays"]


def triangulate_points_rays(
    points_2d: Tensor,
    world_to_camera: Tensor,
    camera_parameters: Tensor,
    confidence: Tensor,
    *,
    projection_model: ProjectionModel,
    reprojection_error_threshold: float = 20.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Recover (N,3) reference points from (V,N,2) pixel observations.

    Extrinsics (V,4,4) map column vectors from the reference into the optical
    camera frame; translations and results share the caller's length unit.
    Parameters (V,...) use the selected model. Confidence (V,N) weights the
    ray-distance fit. All inputs share floating dtype/device.

    Enumerate view pairs deterministically, rank by inlier count, confidence
    sum, then native-pixel squared error. Refit the selected consensus twice.
    Pixel-domain validity, positive distance along each observed ray, and at
    least two inliers are required. Singular ray layouts fail instead of
    returning a minimum-norm point. Invalid outputs are zero with false masks.
    """
    rays, domain = projection_model.unproject(points_2d, camera_parameters)
    usable = domain & torch.isfinite(confidence) & (confidence > 0)
    weights = torch.where(usable, confidence, 0)
    rotation = world_to_camera[:, :3, :3]
    origins = -(
        rotation.transpose(-1, -2) @ world_to_camera[:, :3, 3, None]
    ).squeeze(-1)
    directions = torch.einsum("vji,vnj->vni", rotation, rays)
    eye = torch.eye(3, dtype=points_2d.dtype, device=points_2d.device)
    perpendicular = eye - directions[..., :, None] * directions[..., None, :]

    def fit(mask: Tensor) -> tuple[Tensor, Tensor]:
        weighted = perpendicular * (weights * mask)[..., None, None]
        matrix = weighted.sum(0)
        rhs = torch.einsum("vnij,vj->ni", weighted, origins)
        value, info = torch.linalg.solve_ex(matrix, rhs)
        eigenvalues = torch.linalg.eigvalsh(matrix)
        # Pairwise parallel rays (including duplicate camera observations)
        # leave depth unconstrained even when rounding permits solve_ex.
        resolved = (
            (info == 0)
            & (mask.sum(0) >= 2)
            & (
                eigenvalues[:, 0]
                > eigenvalues[:, -1] * (100 * torch.finfo(matrix.dtype).eps)
            )
        )
        return torch.where(resolved[:, None], value, 0), resolved

    def consensus(value: Tensor, resolved: Tensor) -> tuple[Tensor, Tensor]:
        camera = (
            torch.einsum("vij,nj->vni", rotation, value)
            + world_to_camera[:, None, :3, 3]
        )
        projected, valid = projection_model.project(camera, camera_parameters)
        residual = (projected - points_2d).square().sum(-1)
        forward = (camera * rays).sum(-1) > 0
        inside = (
            usable
            & valid
            & forward
            & resolved[None]
            & (residual <= reprojection_error_threshold**2)
        )
        return inside, residual

    views, count = points_2d.shape[:2]
    best = torch.zeros_like(usable)
    best_count = torch.zeros(count, dtype=torch.long, device=points_2d.device)
    best_weight = weights.new_full((count,), -1)
    best_error = weights.new_full((count,), torch.inf)
    for first, second in combinations(range(views), 2):
        pair = torch.zeros_like(usable)
        pair[first], pair[second] = usable[first], usable[second]
        value, resolved = fit(pair)
        inside, error = consensus(value, resolved)
        support = inside.sum(0)
        weight = (weights * inside).sum(0)
        total_error = torch.where(inside, error, 0).sum(0)
        better = (support > best_count) | (
            (support == best_count)
            & (
                (weight > best_weight)
                | ((weight == best_weight) & (total_error < best_error))
            )
        )
        best = torch.where(better[None], inside, best)
        best_count = torch.where(better, support, best_count)
        best_weight = torch.where(better, weight, best_weight)
        best_error = torch.where(better, total_error, best_error)
    value, resolved = fit(best)
    for _ in range(2):
        best, _ = consensus(value, resolved)
        value, resolved = fit(best)
    best, _ = consensus(value, resolved)
    valid = resolved & (best.sum(0) >= 2)
    return torch.where(valid[:, None], value, 0), valid, best & valid[None]
