"""Multi-view triangulation utilities."""

import math

import torch
from torch import Tensor

__all__ = ["triangulate_points_dlt", "triangulate_points_ransac_dlt"]


def _prepare_triangulation_inputs(
    points_2d: Tensor,
    world_to_camera: Tensor,
    intrinsics: Tensor,
    confidence: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Validate inputs and convert pixel observations to normalized camera rays.

    Non-finite or low-confidence observations are replaced with zeros and
    assigned zero weight. World-to-camera and intrinsic matrices are cast to
    the dtype of `points_2d`.

    Parameters
    ----------
    points_2d : Tensor
        Image-space keypoints in pixels. Shape: (V, N, 2) or (B, V, N, 2).
        Must use float32 or float64.
    world_to_camera : Tensor
        Homogeneous world-to-camera transforms. Shape: (V, 4, 4), or
        (B, V, 4, 4) for batched points.
    intrinsics : Tensor
        Camera intrinsic matrices in pixels. Shape: (V, 3, 3), or
        (B, V, 3, 3) for batched points. Must be invertible for every view.
    confidence : Tensor | None
        Optional non-negative observation weights. Shape: (V, N), or
        (B, V, N) for batched points. Zero, negative, or non-finite entries
        produce zero observation weights. When None, all finite observations
        receive unit weight.

    Returns
    -------
    normalized_2d : Tensor
        Normalized camera coordinates (rays), matching the shape of
        `points_2d`.
    world_to_camera : Tensor
        Transforms cast to the dtype of `points_2d`. Batched points always
        produce shape (B, V, 4, 4).
    intrinsics : Tensor
        Intrinsics cast to the dtype of `points_2d`. Batched points always
        produce shape (B, V, 3, 3).
    observation_weights : Tensor
        Per-observation weights matching the leading dimensions of
        `points_2d`. Zero entries exclude the corresponding observation.

    Raises
    ------
    TypeError
        If `points_2d` does not use float32 or float64, or if any input is
        not a floating-point tensor.
    ValueError
        If shapes are incompatible, the view count is less than two, an
        intrinsic matrix is singular, or `world_to_camera` contains
        non-finite values.
    """
    named_tensors = {
        "points_2d": points_2d,
        "world_to_camera": world_to_camera,
        "intrinsics": intrinsics,
    }
    if confidence is not None:
        named_tensors["confidence"] = confidence

    for name, tensor in named_tensors.items():
        if not isinstance(tensor, Tensor) or not tensor.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor")

    if points_2d.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"points_2d must use float32 or float64, got {points_2d.dtype}"
        )
    if points_2d.ndim not in (3, 4) or points_2d.shape[-1] != 2:
        raise ValueError(
            "points_2d must have shape (V, N, 2) or (B, V, N, 2), "
            f"got {tuple(points_2d.shape)}"
        )

    is_batched = points_2d.ndim == 4
    batch_size = 0  # Always bound; only meaningful when is_batched.
    if is_batched:
        batch_size, num_views, num_points, _ = points_2d.shape
    else:
        num_views, num_points, _ = points_2d.shape
    if num_views < 2:
        raise ValueError(f"At least two views are required, got {num_views}")
    if num_points == 0:
        raise ValueError("points_2d must contain at least one point")

    if is_batched:
        if world_to_camera.shape == (num_views, 4, 4):
            world_to_camera = world_to_camera.unsqueeze(0).expand(
                batch_size, -1, -1, -1
            )
        elif world_to_camera.shape != (batch_size, num_views, 4, 4):
            raise ValueError(
                "world_to_camera must have shape "
                f"({num_views}, 4, 4) or "
                f"({batch_size}, {num_views}, 4, 4), "
                f"got {tuple(world_to_camera.shape)}"
            )

        if intrinsics.shape == (num_views, 3, 3):
            intrinsics = intrinsics.unsqueeze(0).expand(batch_size, -1, -1, -1)
        elif intrinsics.shape != (batch_size, num_views, 3, 3):
            raise ValueError(
                "intrinsics must have shape "
                f"({num_views}, 3, 3) or "
                f"({batch_size}, {num_views}, 3, 3), "
                f"got {tuple(intrinsics.shape)}"
            )

        if confidence is not None:
            if confidence.shape == (num_views, num_points):
                confidence = confidence.unsqueeze(0).expand(batch_size, -1, -1)
            elif confidence.shape != (batch_size, num_views, num_points):
                raise ValueError(
                    "confidence must have shape "
                    f"({num_views}, {num_points}) or "
                    f"({batch_size}, {num_views}, {num_points}), "
                    f"got {tuple(confidence.shape)}"
                )
    else:
        if world_to_camera.shape != (num_views, 4, 4):
            raise ValueError(
                "world_to_camera must have shape "
                f"({num_views}, 4, 4), got {tuple(world_to_camera.shape)}"
            )
        if intrinsics.shape != (num_views, 3, 3):
            raise ValueError(
                "intrinsics must have shape "
                f"({num_views}, 3, 3), got {tuple(intrinsics.shape)}"
            )
        if confidence is not None and confidence.shape != (num_views, num_points):
            raise ValueError(
                "confidence must have shape "
                f"({num_views}, {num_points}), got {tuple(confidence.shape)}"
            )

    other_tensors = [world_to_camera, intrinsics]
    if confidence is not None:
        other_tensors.append(confidence)
    if any(tensor.device != points_2d.device for tensor in other_tensors):
        raise ValueError("All inputs must be on the same device as points_2d")

    world_to_camera = world_to_camera.to(dtype=points_2d.dtype)
    intrinsics = intrinsics.to(dtype=points_2d.dtype)
    if confidence is not None:
        confidence = confidence.to(dtype=points_2d.dtype)

    if not torch.isfinite(world_to_camera).all():
        raise ValueError("world_to_camera must contain only finite values")
    if not torch.isfinite(intrinsics).all():
        raise ValueError("intrinsics must contain only finite values")
    if torch.any(torch.linalg.matrix_rank(intrinsics) < 3):
        raise ValueError("intrinsics must be invertible for every view")

    finite_points = torch.isfinite(points_2d).all(dim=-1)
    safe_points_2d = torch.where(
        finite_points.unsqueeze(-1), points_2d, torch.zeros_like(points_2d)
    )
    if confidence is None:
        observation_weights = finite_points.to(dtype=points_2d.dtype)
    else:
        valid_confidence = torch.isfinite(confidence) & (confidence > 0.0)
        observation_weights = torch.where(
            finite_points & valid_confidence,
            confidence,
            torch.zeros_like(confidence),
        )

    homogeneous_2d = torch.cat(
        [safe_points_2d, torch.ones_like(safe_points_2d[..., :1])], dim=-1
    )
    # Convert pixel coordinates to camera-normalized rays.
    normalized_homogeneous = torch.linalg.solve(
        intrinsics.unsqueeze(-3), homogeneous_2d.unsqueeze(-1)
    ).squeeze(-1)
    normalized_2d = (
        normalized_homogeneous[..., :2] / normalized_homogeneous[..., 2:3]
    )
    return normalized_2d, world_to_camera, intrinsics, observation_weights


def _solve_normalized_dlt(
    normalized_2d: Tensor, projection: Tensor, observation_weights: Tensor
) -> tuple[Tensor, Tensor]:
    """Solve weighted DLT systems with an optional leading batch dimension.

    Builds two homogeneous equations per view (u and v rows) from the
    projection matrix, stacks them into (..., M, 2V, 4) systems, and solves
    via SVD. Each point's weights are normalized over views so the homogeneous
    solution is unchanged while avoiding numerical dominance by
    high-confidence observations.

    Parameters
    ----------
    normalized_2d : Tensor
        Normalized camera coordinates. Shape: (..., V, M, 2).
    projection : Tensor
        Camera projection matrices (rotation and translation).
        Shape: (..., V, 3, 4).
    observation_weights : Tensor
        Non-negative observation weights. Shape: (..., V, M). Zero entries
        exclude the corresponding observation.

    Returns
    -------
    points_3d_world : Tensor
        Triangulated world-coordinate points. Shape: (..., M, 3). Invalid
        points are filled with NaN.
    valid_mask : Tensor
        Boolean mask for points with at least two valid views and a
        non-degenerate DLT solution. Shape: (..., M).
    """
    batch_shape = normalized_2d.shape[:-3]
    num_views = normalized_2d.shape[-3]
    num_points = normalized_2d.shape[-2]

    # Normalize each point's weights without changing its homogeneous solution.
    max_weights = observation_weights.amax(dim=-2, keepdim=True)
    safe_max_weights = max_weights.clamp_min(torch.finfo(normalized_2d.dtype).eps)
    sqrt_weights = torch.sqrt(observation_weights / safe_max_weights)

    row_u = (
        normalized_2d[..., 0:1] * projection[..., None, 2, :]
        - projection[..., None, 0, :]
    )
    row_v = (
        normalized_2d[..., 1:2] * projection[..., None, 2, :]
        - projection[..., None, 1, :]
    )
    equations = torch.stack([row_u, row_v], dim=-2)
    equations = equations * sqrt_weights[..., None, None]
    # Group both equations from every view: (..., V, M, 2, 4)
    # -> (..., M, 2V, 4).
    equations = equations.movedim(-3, -4).reshape(
        *batch_shape, num_points, 2 * num_views, 4
    )

    _, singular_values, right_vectors = torch.linalg.svd(
        equations, full_matrices=False
    )
    homogeneous_3d = right_vectors[..., -1, :]

    valid_view_counts = (observation_weights > 0.0).sum(dim=-2)
    rank_tolerance = (
        max(2 * num_views, 4)
        * torch.finfo(normalized_2d.dtype).eps
        * singular_values[..., 0]
    )
    # Third singular value must exceed numerical noise for a rank-3 solution.
    has_sufficient_rank = singular_values[..., 2] > rank_tolerance

    denominator = homogeneous_3d[..., 3:4]
    has_finite_solution = torch.isfinite(homogeneous_3d).all(dim=-1)
    has_finite_denominator = (
        denominator.abs().squeeze(-1) > torch.finfo(normalized_2d.dtype).eps
    )
    safe_denominator = torch.where(
        has_finite_denominator.unsqueeze(-1),
        denominator,
        torch.ones_like(denominator),
    )
    points_3d_world = homogeneous_3d[..., :3] / safe_denominator

    valid_mask = (
        (valid_view_counts >= 2)
        & has_sufficient_rank
        & has_finite_solution
        & has_finite_denominator
        & torch.isfinite(points_3d_world).all(dim=-1)
    )
    points_3d_world = torch.where(
        valid_mask.unsqueeze(-1),
        points_3d_world,
        torch.full_like(points_3d_world, torch.nan),
    )
    return points_3d_world, valid_mask


def _prepare_reprojection_thresholds(
    reprojection_error_threshold: float | Tensor, points_2d: Tensor
) -> Tensor:
    """Validate and broadcast reprojection error thresholds to per-view shape.

    Parameters
    ----------
    reprojection_error_threshold : float | Tensor
        Positive pixel-space inlier threshold. A scalar float is broadcast
        to all views; a tensor must have shape (V,).
    points_2d : Tensor
        Image-space points used to infer the view count and device.
        Shape: (V, N, 2).

    Returns
    -------
    Tensor
        Per-view reprojection thresholds. Shape: (V,). Dtype and device
        match `points_2d`.

    Raises
    ------
    TypeError
        If `reprojection_error_threshold` is not a float or floating-point
        Tensor.
    ValueError
        If threshold values are not finite and positive, or if a Tensor
        threshold has the wrong shape.
    """
    num_views = points_2d.shape[0]
    if isinstance(reprojection_error_threshold, bool):
        raise TypeError("reprojection_error_threshold must be a float or Tensor")
    if isinstance(reprojection_error_threshold, (int, float)):
        threshold_value = float(reprojection_error_threshold)
        if not math.isfinite(threshold_value) or threshold_value <= 0.0:
            raise ValueError(
                "reprojection_error_threshold must be finite and positive"
            )
        return points_2d.new_full((num_views,), threshold_value)

    if not isinstance(reprojection_error_threshold, Tensor):
        raise TypeError("reprojection_error_threshold must be a float or Tensor")
    if not reprojection_error_threshold.is_floating_point():
        raise TypeError("reprojection_error_threshold Tensor must be floating-point")
    if reprojection_error_threshold.shape != (num_views,):
        raise ValueError(
            "reprojection_error_threshold Tensor must have shape "
            f"({num_views},), got {tuple(reprojection_error_threshold.shape)}"
        )

    thresholds = reprojection_error_threshold.to(
        device=points_2d.device, dtype=points_2d.dtype
    )
    if not torch.isfinite(thresholds).all() or torch.any(thresholds <= 0.0):
        raise ValueError(
            "reprojection_error_threshold values must be finite and positive"
        )
    return thresholds


def _compute_reprojection_inliers(
    points_3d_world: Tensor,
    candidate_valid: Tensor,
    points_2d: Tensor,
    valid_observations: Tensor,
    world_to_camera: Tensor,
    intrinsics: Tensor,
    thresholds: Tensor,
) -> tuple[Tensor, Tensor]:
    """Project candidate 3D points into all views and compute reprojection inliers.

    Points behind any camera (negative depth) are excluded. Reprojection
    errors are normalized by per-view thresholds for tie-breaking.

    Parameters
    ----------
    points_3d_world : Tensor
        Candidate world-coordinate points. Shape: (H, N, 3).
    candidate_valid : Tensor
        Boolean mask for valid DLT candidates. Shape: (H, N).
    points_2d : Tensor
        Observed image points in pixels. Shape: (V, N, 2).
    valid_observations : Tensor
        Boolean mask for observations with non-zero weight. Shape: (V, N).
    world_to_camera : Tensor
        Homogeneous world-to-camera transforms. Shape: (V, 4, 4).
    intrinsics : Tensor
        Camera intrinsic matrices in pixels. Shape: (V, 3, 3).
    thresholds : Tensor
        Per-view reprojection error thresholds in pixels. Shape: (V,).

    Returns
    -------
    inlier_mask : Tensor
        Boolean mask indicating which observations are inliers for each
        hypothesis. Shape: (V, H, N).
    normalized_errors : Tensor
        Reprojection errors divided by per-view thresholds. Shape: (V, H, N).
    """
    homogeneous_3d = torch.cat(
        [points_3d_world, torch.ones_like(points_3d_world[..., :1])], dim=-1
    )
    # Project H hypotheses for N points into V cameras: (H, N, 3) -> (V, H, N, 2).
    points_3d_camera = torch.einsum(
        "vij,hnj->vhni", world_to_camera[:, :3, :], homogeneous_3d
    )
    projected_homogeneous = torch.einsum(
        "vij,vhnj->vhni", intrinsics, points_3d_camera
    )
    projected_2d = projected_homogeneous[..., :2] / projected_homogeneous[..., 2:3]
    reprojection_errors = torch.linalg.vector_norm(
        projected_2d - points_2d[:, None, :, :], dim=-1
    )
    normalized_errors = reprojection_errors / thresholds[:, None, None]

    is_projectable = (
        candidate_valid[None, :, :]
        & torch.isfinite(projected_2d).all(dim=-1)
        & (points_3d_camera[..., 2] > 0.0)  # Positive depth (in front of camera)
    )
    inlier_mask = (
        valid_observations[:, None, :]
        & is_projectable
        & (reprojection_errors <= thresholds[:, None, None])
    )
    return inlier_mask, normalized_errors


def _select_best_hypotheses(
    inlier_mask: Tensor, normalized_errors: Tensor, observation_weights: Tensor
) -> tuple[Tensor, Tensor]:
    """Select the best hypothesis per point by lexicographic ranking.

    Hypotheses are ranked by descending inlier count, then descending summed
    inlier confidence, then ascending mean threshold-normalized
    reprojection error.

    Parameters
    ----------
    inlier_mask : Tensor
        Per-hypothesis inlier masks. Shape: (V, H, N).
    normalized_errors : Tensor
        Threshold-normalized reprojection errors. Shape: (V, H, N).
    observation_weights : Tensor
        Observation confidence weights used for tie-breaking. Shape: (V, N).

    Returns
    -------
    best_inlier_mask : Tensor
        Inlier mask for the single best hypothesis per point. Shape: (V, N).
    best_counts : Tensor
        Inlier count of the best hypothesis per point. Shape: (N,).
    """
    inlier_counts = inlier_mask.sum(dim=0)
    best_counts = inlier_counts.amax(dim=0)
    count_ties = inlier_counts == best_counts.unsqueeze(0)

    confidence_sums = (inlier_mask * observation_weights[:, None, :]).sum(dim=0)
    confidence_sums = torch.where(
        count_ties, confidence_sums, torch.full_like(confidence_sums, -torch.inf)
    )
    best_confidence = confidence_sums.amax(dim=0)
    confidence_ties = count_ties & (confidence_sums == best_confidence.unsqueeze(0))

    error_sums = torch.where(
        inlier_mask, normalized_errors, torch.zeros_like(normalized_errors)
    ).sum(dim=0)
    mean_errors = error_sums / inlier_counts.clamp_min(1)
    mean_errors = torch.where(
        confidence_ties, mean_errors, torch.full_like(mean_errors, torch.inf)
    )
    best_hypothesis_indices = mean_errors.argmin(dim=0)

    num_views, _, num_points = inlier_mask.shape
    gather_indices = best_hypothesis_indices.reshape(1, 1, num_points).expand(
        num_views, 1, num_points
    )
    best_inlier_mask = torch.gather(inlier_mask, 1, gather_indices).squeeze(1)
    return best_inlier_mask, best_counts


def triangulate_points_dlt(
    points_2d: Tensor,
    world_to_camera: Tensor,
    intrinsics: Tensor,
    confidence: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Triangulate world-coordinate points with weighted multi-view DLT.

    Image points are first converted to normalized camera coordinates. For
    each point, the function solves the homogeneous DLT system with batched
    SVD. Invalid observations contribute zero-weight rows.

    Parameters
    ----------
    points_2d : Tensor
        Image-space points in pixels. Shape: (V, N, 2) or (B, V, N, 2).
        Must use float32 or float64.
    world_to_camera : Tensor
        Homogeneous transforms from world to camera coordinates. Shape:
        (V, 4, 4) or (B, V, 4, 4). A view-only tensor is shared across the
        batch. Translation units determine the output coordinate units.
        Values are converted to the dtype of `points_2d`.
    intrinsics : Tensor
        Camera intrinsic matrices in pixels. Shape: (V, 3, 3) or
        (B, V, 3, 3). A view-only tensor is shared across the batch. Values
        are converted to the dtype of `points_2d`.
    confidence : Tensor | None, default=None
        Optional non-negative observation weights. Shape: (V, N) or
        (B, V, N). A view-only tensor is shared across the batch. Zero,
        negative, or non-finite entries exclude the corresponding
        observation. Values are converted to the dtype of `points_2d`.

    Returns
    -------
    points_3d_world : Tensor
        Triangulated points in world coordinates. Shape: (N, 3) for unbatched
        input or (B, N, 3) for batched input. Invalid results are filled with
        NaN. The dtype and device match `points_2d`.
    valid_mask : Tensor
        Boolean mask indicating points triangulated from at least two valid
        views with a non-degenerate DLT system. Shape: (N,) for unbatched
        input or (B, N) for batched input.

    Raises
    ------
    TypeError
        If an input is not a floating-point tensor or if `points_2d` does not
        use float32 or float64.
    ValueError
        If input shapes, view counts, or devices are incompatible, or if a
        camera matrix is non-finite or an intrinsic matrix is singular.

    Notes
    -----
    ``N`` indexes independent points that share one set of camera parameters
    within a batch element. ``B`` indexes independent point groups and remains
    separate so each group can use different camera parameters while all groups
    are still solved with batched tensor operations. If every group shares the
    same camera parameters, ``B`` could be flattened into ``N`` mathematically,
    but retaining both dimensions preserves their distinct data semantics.
    Neither dimension introduces information exchange between points or batch
    elements.
    The input image points must already be corrected for lens distortion.
    """
    normalized_2d, world_to_camera, _, observation_weights = (
        _prepare_triangulation_inputs(
            points_2d, world_to_camera, intrinsics, confidence
        )
    )
    return _solve_normalized_dlt(
        normalized_2d, world_to_camera[..., :3, :], observation_weights
    )


def triangulate_points_ransac_dlt(
    points_2d: Tensor,
    world_to_camera: Tensor,
    intrinsics: Tensor,
    confidence: Tensor | None = None,
    *,
    reprojection_error_threshold: float | Tensor,
    max_iterations: int = 128,
    min_inlier_views: int = 3,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Triangulate points robustly with per-point RANSAC-DLT consensus.

    Each hypothesis is initialized from two views and evaluated against all
    views with pixel-space reprojection error. All view pairs are enumerated
    when their count does not exceed `max_iterations`; otherwise a random
    subset is sampled without replacement.

    Parameters
    ----------
    points_2d : Tensor
        Image-space points in pixels. Shape: (V, N, 2). Must use float32 or
        float64.
    world_to_camera : Tensor
        Homogeneous transforms from world to camera coordinates. Shape:
        (V, 4, 4). Translation units determine output coordinate units.
    intrinsics : Tensor
        Camera intrinsic matrices in pixels. Shape: (V, 3, 3).
    confidence : Tensor | None, default=None
        Optional non-negative observation reliability. Shape: (V, N). Zero,
        negative, or non-finite entries exclude an observation. Confidence
        breaks ties between equal-size consensus sets and weights final DLT
        refits; it does not affect pair sampling or reprojection thresholds.
    reprojection_error_threshold : float | Tensor
        Positive pixel-space inlier threshold. A float is shared by all views;
        a tensor must have shape (V,) and provides one threshold per view. A
        tensor is moved and cast to match `points_2d`.
    max_iterations : int, default=128
        Maximum number of distinct two-view hypotheses.
    min_inlier_views : int, default=3
        Minimum number of geometric inlier views required for a valid point.
        Must be between two and V.
    generator : torch.Generator | None, default=None
        Random source used only when all view pairs exceed `max_iterations`.
        Its device must match `points_2d`.

    Returns
    -------
    points_3d_world : Tensor
        Robustly triangulated world-coordinate points. Shape: (N, 3). Invalid
        results are NaN. Dtype and device match `points_2d`.
    valid_mask : Tensor
        Boolean point-validity mask. Shape: (N,).
    inlier_mask : Tensor
        Final geometric inlier observations. Shape: (V, N). All entries for
        invalid points are false.

    Raises
    ------
    TypeError
        If tensor, threshold, iteration, inlier-count, or generator types are
        invalid.
    ValueError
        If input shapes, values, devices, thresholds, iteration count, or
        minimum inlier count are invalid.

    Notes
    -----
    Hypotheses are ranked lexicographically by inlier count, summed inlier
    confidence, and mean threshold-normalized inlier reprojection error. Input
    image points must already be corrected for lens distortion.
    """
    if isinstance(points_2d, Tensor) and (
        points_2d.ndim != 3 or points_2d.shape[-1] != 2
    ):
        raise ValueError(
            f"points_2d must have shape (V, N, 2), got {tuple(points_2d.shape)}"
        )

    normalized_2d, world_to_camera, intrinsics, observation_weights = (
        _prepare_triangulation_inputs(
            points_2d, world_to_camera, intrinsics, confidence
        )
    )
    num_views, num_points, _ = points_2d.shape
    thresholds = _prepare_reprojection_thresholds(
        reprojection_error_threshold, points_2d
    )

    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    if isinstance(min_inlier_views, bool) or not isinstance(min_inlier_views, int):
        raise TypeError("min_inlier_views must be an integer")
    if min_inlier_views < 2 or min_inlier_views > num_views:
        raise ValueError(
            f"min_inlier_views must be between 2 and {num_views}, "
            f"got {min_inlier_views}"
        )
    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError("generator must be a torch.Generator or None")
    if generator is not None and generator.device.type != points_2d.device.type:
        raise ValueError("generator device must match points_2d device")

    all_pairs = torch.combinations(
        torch.arange(num_views, device=points_2d.device), r=2
    )
    if all_pairs.shape[0] > max_iterations:
        sampled_indices = torch.randperm(
            all_pairs.shape[0], device=points_2d.device, generator=generator
        )[:max_iterations]
        view_pairs = all_pairs[sampled_indices]
    else:
        view_pairs = all_pairs

    num_hypotheses = view_pairs.shape[0]
    pair_selection = torch.zeros(
        num_hypotheses, num_views, dtype=torch.bool, device=points_2d.device
    )
    pair_selection.scatter_(1, view_pairs, True)

    valid_observations = observation_weights > 0.0
    # Confidence magnitude is intentionally excluded from minimal hypotheses.
    hypothesis_weights = (
        pair_selection.transpose(0, 1)[:, :, None] & valid_observations[:, None, :]
    ).to(dtype=points_2d.dtype)
    hypothesis_normalized_2d = normalized_2d[:, None, :, :].expand(
        num_views, num_hypotheses, num_points, 2
    )
    candidate_points, candidate_valid = _solve_normalized_dlt(
        hypothesis_normalized_2d.reshape(num_views, num_hypotheses * num_points, 2),
        world_to_camera[:, :3, :],
        hypothesis_weights.reshape(num_views, num_hypotheses * num_points),
    )
    candidate_points = candidate_points.reshape(num_hypotheses, num_points, 3)
    candidate_valid = candidate_valid.reshape(num_hypotheses, num_points)

    inlier_mask, normalized_errors = _compute_reprojection_inliers(
        candidate_points,
        candidate_valid,
        points_2d,
        valid_observations,
        world_to_camera,
        intrinsics,
        thresholds,
    )
    best_inlier_mask, best_counts = _select_best_hypotheses(
        inlier_mask, normalized_errors, observation_weights
    )
    best_inlier_mask &= best_counts.unsqueeze(0) >= min_inlier_views

    first_refit_points, first_refit_valid = _solve_normalized_dlt(
        normalized_2d,
        world_to_camera[:, :3, :],
        observation_weights * best_inlier_mask,
    )
    first_refit_inliers, _ = _compute_reprojection_inliers(
        first_refit_points.unsqueeze(0),
        first_refit_valid.unsqueeze(0),
        points_2d,
        valid_observations,
        world_to_camera,
        intrinsics,
        thresholds,
    )
    first_refit_inliers = first_refit_inliers.squeeze(1)
    first_refit_counts = first_refit_inliers.sum(dim=0)
    first_refit_inliers &= (
        first_refit_valid & (first_refit_counts >= min_inlier_views)
    ).unsqueeze(0)

    final_points, final_dlt_valid = _solve_normalized_dlt(
        normalized_2d,
        world_to_camera[:, :3, :],
        observation_weights * first_refit_inliers,
    )
    final_inliers, _ = _compute_reprojection_inliers(
        final_points.unsqueeze(0),
        final_dlt_valid.unsqueeze(0),
        points_2d,
        valid_observations,
        world_to_camera,
        intrinsics,
        thresholds,
    )
    final_inliers = final_inliers.squeeze(1)
    final_counts = final_inliers.sum(dim=0)
    valid_mask = final_dlt_valid & (final_counts >= min_inlier_views)
    final_inliers &= valid_mask.unsqueeze(0)
    final_points = torch.where(
        valid_mask.unsqueeze(-1),
        final_points,
        torch.full_like(final_points, torch.nan),
    )
    return final_points, valid_mask, final_inliers
