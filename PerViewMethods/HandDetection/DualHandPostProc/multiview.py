"""Infer cross-view handedness consensus from calibrated simultaneous views."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from common.utils.geometry.camera_models import DoubleSphereCamera, ProjectionModel

from .association import SIDE_MARGIN, DetectionBatch

__all__ = ["infer_multiview_votes"]

_MAX_REPROJECTION_ERROR_PX = 20.0
_MIN_MATCH_MARGIN_PX = 5.0


def _pinhole_pair_geometry(
    camera_K: np.ndarray,
    camera_to_reference: np.ndarray,
    reference_to_camera: np.ndarray,
    first: int,
    second: int,
) -> tuple[np.ndarray, np.ndarray]:
    relative = reference_to_camera[second] @ camera_to_reference[first]
    x, y, z = relative[:3, 3]
    cross_product = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    fundamental = (
        np.linalg.inv(camera_K[second]).T
        @ cross_product
        @ relative[:3, :3]
        @ np.linalg.inv(camera_K[first])
    )
    projections = camera_K @ reference_to_camera[:, :3]
    return fundamental, projections[[first, second]]


def _pinhole_pair_error(
    pixels: np.ndarray, fundamental: np.ndarray, projections: np.ndarray
) -> float:
    first, second = pixels
    first_h, second_h = (
        np.c_[first, np.ones(len(first))],
        np.c_[second, np.ones(len(second))],
    )
    second_lines, first_lines = first_h @ fundamental.T, second_h @ fundamental
    residual = (
        np.abs(np.sum(second_h * second_lines, axis=-1))
        * 0.5
        * (
            1 / np.linalg.norm(second_lines[:, :2], axis=-1)
            + 1 / np.linalg.norm(first_lines[:, :2], axis=-1)
        )
    )
    if not np.median(residual) <= _MAX_REPROJECTION_ERROR_PX:
        return np.inf
    homogeneous = cv2.triangulatePoints(
        projections[0], projections[1], first.T, second.T
    )
    reference_xyz_h = (homogeneous / homogeneous[3:]).T
    projected_h = [reference_xyz_h @ projection.T for projection in projections]
    in_front = (projected_h[0][:, 2] > 0) & (projected_h[1][:, 2] > 0)
    if np.count_nonzero(in_front) < 6:
        return np.inf
    residual_px = [
        np.linalg.norm(projected[:, :2] / projected[:, 2:] - observed, axis=-1)
        for projected, observed in zip(projected_h, pixels, strict=True)
    ]
    return float(np.median(np.asarray(residual_px)[:, in_front]))


def _double_sphere_pair_error(
    pixels: torch.Tensor,
    confidence: torch.Tensor,
    parameters: torch.Tensor,
    reference_to_camera: torch.Tensor,
) -> float:
    # With exactly two views, every accepted joint must have both rays in the
    # consensus. Refitting that consensus gives the same weighted two-ray fit.
    rays, domain = DoubleSphereCamera.unproject(pixels, parameters)
    rotation = reference_to_camera[:, :3, :3]
    translation = reference_to_camera[:, :3, 3]
    origins = -(rotation.transpose(-1, -2) @ translation[..., None]).squeeze(-1)
    directions = torch.einsum("vji,vnj->vni", rotation, rays)
    perpendicular = (
        torch.eye(3, dtype=pixels.dtype)
        - directions[..., :, None] * directions[..., None, :]
    )
    weights = torch.where(domain, confidence, 0)
    weighted = perpendicular * weights[..., None, None]
    matrix = weighted.sum(0)
    rhs = torch.einsum("vnij,vj->ni", weighted, origins)
    reference_xyz, info = torch.linalg.solve_ex(matrix, rhs)
    eigenvalues = torch.linalg.eigvalsh(matrix)
    resolved = (info == 0) & (
        eigenvalues[:, 0]
        > eigenvalues[:, -1] * (100 * torch.finfo(matrix.dtype).eps)
    )
    reference_xyz = torch.where(resolved[:, None], reference_xyz, 0)
    camera_xyz = (
        torch.einsum("vij,nj->vni", rotation, reference_xyz)
        + translation[:, None, :]
    )
    projected, in_domain = DoubleSphereCamera.project(camera_xyz, parameters)
    forward = (camera_xyz * rays).sum(-1) > 0
    residual_squared = (projected - pixels).square().sum(-1)
    accepted = resolved & (
        domain
        & in_domain
        & forward
        & (residual_squared <= _MAX_REPROJECTION_ERROR_PX**2)
    ).all(0)
    if int(accepted.sum()) < 6:
        return np.inf
    residual_px = torch.linalg.vector_norm(projected - pixels, dim=-1)
    return float(np.median(residual_px[:, accepted].numpy()))


def _pair_costs(
    detections: DetectionBatch,
    first: NDArray[np.int64],
    second: NDArray[np.int64],
    geometry,
    projection_model: ProjectionModel,
) -> NDArray[np.float64]:
    costs = np.full((len(first), len(second)), np.inf)
    for i, first_index in enumerate(first):
        for j, second_index in enumerate(second):
            indices = [first_index, second_index]
            confidence = detections.keypoint_scores[indices].astype(np.float64)
            common = (confidence >= 0.5).all(0)
            if np.count_nonzero(common) < 6:
                continue
            pixels = detections.keypoints_xy[indices][:, common].astype(np.float64)
            if projection_model is DoubleSphereCamera:
                costs[i, j] = _double_sphere_pair_error(
                    torch.from_numpy(pixels),
                    torch.from_numpy(confidence[:, common]),
                    *geometry,
                )
            else:
                costs[i, j] = _pinhole_pair_error(pixels, *geometry)
    return costs


def infer_multiview_votes(
    detections: DetectionBatch,
    frame_index: NDArray[np.int64],
    representative_ids: Sequence[NDArray[np.int64]],
    group_votes: NDArray[np.floating],
    temporal_votes: NDArray[np.floating],
    camera_parameters: np.ndarray,
    camera_to_reference: np.ndarray,
    projection_model: ProjectionModel,
    final_votes: NDArray[np.floating],
) -> None:
    # Cross-view costs and their gates use float64, as the reference flow did;
    # the resulting votes are still stored at the detection working precision.
    reference_to_camera = np.linalg.inv(camera_to_reference.astype(np.float64))
    pair_geometry = {}
    for first, second in combinations(range(len(camera_parameters)), 2):
        if projection_model is DoubleSphereCamera:
            pair_geometry[first, second] = (
                torch.from_numpy(
                    camera_parameters[[first, second]].astype(np.float64)
                ),
                torch.from_numpy(reference_to_camera[[first, second]]),
            )
        else:
            pair_geometry[first, second] = _pinhole_pair_geometry(
                camera_parameters,
                camera_to_reference,
                reference_to_camera,
                first,
                second,
            )

    synchronized_rows: dict[tuple[int, int], dict[int, int]] = {}
    for row, (sequence, camera, native_frame) in enumerate(frame_index):
        synchronized_rows.setdefault((int(sequence), int(native_frame)), {})[
            int(camera)
        ] = row
    for rows in synchronized_rows.values():
        indices_by_camera = {
            camera: representative_ids[row] for camera, row in rows.items()
        }
        camera_of = {
            int(index): camera
            for camera, ids in indices_by_camera.items()
            for index in ids
        }
        costs, edges = {}, []
        for (first, second), geometry in pair_geometry.items():
            if first not in indices_by_camera or second not in indices_by_camera:
                continue
            first_ids = indices_by_camera[first]
            second_ids = indices_by_camera[second]
            if not len(first_ids) or not len(second_ids):
                continue
            cost = _pair_costs(
                detections, first_ids, second_ids, geometry, projection_model
            )
            for i, first_index in enumerate(first_ids):
                for j, second_index in enumerate(second_ids):
                    costs[frozenset((int(first_index), int(second_index)))] = cost[
                        i, j
                    ]
            for i, j in enumerate(np.argmin(cost, axis=1)):
                error = cost[i, j]
                if (
                    not error <= _MAX_REPROJECTION_ERROR_PX
                    or np.argmin(cost[:, j]) != i
                ):
                    continue
                alternative = min(
                    np.min(np.delete(cost[i], j), initial=np.inf),
                    np.min(np.delete(cost[:, j], i), initial=np.inf),
                )
                if alternative - error >= _MIN_MATCH_MARGIN_PX:
                    edges.append(
                        (float(error), int(first_ids[i]), int(second_ids[j]))
                    )

        components = {index: {index} for index in camera_of}
        for _, first_index, second_index in sorted(edges):
            first_group, second_group = (
                components[first_index],
                components[second_index],
            )
            if {camera_of[i] for i in first_group} & {
                camera_of[j] for j in second_group
            }:
                continue
            if any(
                costs.get(frozenset((i, j)), np.inf) > _MAX_REPROJECTION_ERROR_PX
                for i in first_group
                for j in second_group
            ):
                continue
            merged = first_group | second_group
            for index in merged:
                components[index] = merged
        seen = set()
        for component in components.values():
            if len(component) < 2 or min(component) in seen:
                continue
            seen.add(min(component))
            ids = np.asarray(sorted(component), dtype=np.int64)
            temporal = temporal_votes[ids]
            local_evidence = np.where(
                np.isfinite(temporal), temporal, group_votes[ids]
            )
            scores = detections.scores[ids]
            consensus = np.average(local_evidence, weights=scores)
            agreeing = local_evidence * consensus > 0
            if abs(consensus) >= SIDE_MARGIN and np.count_nonzero(agreeing) >= 2:
                final_votes[ids] = np.sign(consensus) * np.average(
                    np.abs(local_evidence[agreeing]), weights=scores[agreeing]
                )
