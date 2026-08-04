"""Two-view essential-matrix estimation with known intrinsics.

Provides a single public estimator that solves the essential matrix, decomposes it into
four candidate relative poses, selects one via cheirality, and reports quality (Sampson
residuals / inliers). The geometric routines are private methods of
``EssentialMatrixEstimator``; configuration and result containers are exposed as frozen
dataclasses.

Coordinate convention
---------------------
The epipolar constraint ``x_2^T E x_1 = 0`` is evaluated on normalized camera coordinates.
Public methods accept pixel coordinates plus intrinsics and normalize internally. The
returned ``E`` is Frobenius-normalized with two equal nonzero singular values and a zero
third singular value; ``R_ji`` / ``t_hat_ji`` describe the i->j direction and ``t_hat_ji``
is unit length.

Failure reporting
-----------------
Hard failures (too few points, Hartley degeneracy, shape mismatch, invalid config) raise
``ValueError``. Soft failures (non-finite points, degenerate ``E``, cheirality ambiguity)
are reported through ``valid_mask`` fields and never raise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from common.utils.math.triangulation import triangulate_points_dlt

__all__ = [
    "CheiralityConfig",
    "EssentialQualityConfig",
    "EssentialMatrixEstimatorConfig",
    "RelativePoseResult",
    "EssentialQualityReport",
    "EssentialMatrixEstimatorSolution",
    "EssentialMatrixEstimator",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheiralityConfig:
    """Cheirality-selection thresholds for the four-candidate decomposition.

    Attributes
    ----------
    min_points : int
        Minimum number of correspondences required to run cheirality selection.
    depth_eps : float
        A triangulated point counts as positively visible when its camera-space z is
        above this value in both cameras.
    min_positive_ratio : float
        A selected candidate is valid only when its positive-depth count reaches at
        least this fraction of the correspondences.
    ambiguity_count_margin : int
        A sample is flagged ambiguous when the top-two positive-depth counts differ by
        at most this margin.
    eps : float
        Numerical guard added when normalizing the translation direction to unit length.
    """

    min_points: int = 8
    depth_eps: float = 1e-8
    min_positive_ratio: float = 0.6
    ambiguity_count_margin: int = 1
    eps: float = 1e-8


@dataclass(frozen=True)
class EssentialQualityConfig:
    """Quality thresholds for the essential-matrix credibility report.

    Attributes
    ----------
    sampson_threshold : float
        A correspondence is an inlier when its Sampson distance is at most this value
        (normalized camera units, where one unit is roughly one radian).
    min_inlier_count : int
        Minimum number of inliers for a sample to be considered valid.
    min_inlier_ratio : float
        Minimum inlier fraction of the finite correspondences for a sample to be valid.
    """

    sampson_threshold: float = 1e-2
    min_inlier_count: int = 8
    min_inlier_ratio: float = 0.5


@dataclass(frozen=True)
class EssentialMatrixEstimatorConfig:
    """Top-level estimator configuration.

    Attributes
    ----------
    cheirality : CheiralityConfig
        Thresholds controlling pose-candidate selection during decomposition.
    quality : EssentialQualityConfig
        Thresholds controlling the Sampson-based quality report.
    normalize_eps : float
        Guard added to denominators during Hartley normalization.
    sampson_eps : float
        Guard added to the Sampson-distance denominator for numerical stability.
    """

    cheirality: CheiralityConfig = CheiralityConfig()
    quality: EssentialQualityConfig = EssentialQualityConfig()
    normalize_eps: float = 1e-8
    sampson_eps: float = 1e-12


# ---------------------------------------------------------------------------
# Result containers (frozen dataclasses returned by the public methods)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RelativePoseResult:
    """Selected relative pose with per-candidate cheirality diagnostics.

    Attributes
    ----------
    R_ji : Tensor
        Selected rotation from camera i to camera j. Shape: (B, 3, 3).
    t_hat_ji : Tensor
        Selected unit translation direction from camera i to camera j. Shape: (B, 3).
    points_i_unit : Tensor
        Triangulated points expressed in camera i (baseline-scale units). Shape: (B, N, 3).
    points_j_unit : Tensor
        Triangulated points expressed in camera j (baseline-scale units). Shape: (B, N, 3).
    triangulation_valid_mask : Tensor
        True where the DLT produced a finite point. Shape: (B, N).
    positive_depth_mask : Tensor
        True where both cameras see the triangulated point with positive depth. Shape: (B, N).
    candidate_positive_counts : Tensor
        Per-candidate count of positively-reconstructed points. Shape: (B, 4).
    candidate_weighted_scores : Tensor
        Per-candidate positive-depth count weighted by correspondence confidences. Shape: (B, 4).
    selected_candidate : Tensor
        Index of the chosen candidate, in order (R1,+t),(R1,-t),(R2,+t),(R2,-t). Shape: (B,).
    valid_mask : Tensor
        True where the selected pose passed the cheirality thresholds. Shape: (B,).
    ambiguous_mask : Tensor
        True where the top-two candidates are too close to disambiguate. Shape: (B,).
    """

    R_ji: Tensor
    t_hat_ji: Tensor
    points_i_unit: Tensor
    points_j_unit: Tensor
    triangulation_valid_mask: Tensor
    positive_depth_mask: Tensor
    candidate_positive_counts: Tensor
    candidate_weighted_scores: Tensor
    selected_candidate: Tensor
    valid_mask: Tensor
    ambiguous_mask: Tensor


@dataclass(frozen=True)
class EssentialQualityReport:
    """Essential-matrix credibility report based on Sampson residuals.

    Attributes
    ----------
    residuals : Tensor
        Algebraic epipolar residual ``x_2^T E x_1`` per correspondence. Shape: (B, N).
    sampson_distances : Tensor
        Sampson (first-order) geometric residual per correspondence, in normalized
        camera units. Shape: (B, N).
    sampson_rms : Tensor
        Root-mean-square Sampson distance over finite correspondences; NaN when none are
        finite. Shape: (B,).
    sampson_median : Tensor
        Median Sampson distance over finite correspondences; NaN when none are finite.
        Shape: (B,).
    inlier_mask : Tensor
        True where the correspondence is finite and within the Sampson threshold. Shape: (B, N).
    inlier_count : Tensor
        Number of inliers per sample. Shape: (B,).
    inlier_ratio : Tensor
        Inlier fraction of the finite correspondences; 0 when none are finite. Shape: (B,).
    valid_mask : Tensor
        True when inlier count and ratio both meet their thresholds and at least one
        correspondence is finite. Shape: (B,).
    finite_count : Tensor
        Number of correspondences with finite 2D coordinates for a finite E. Shape: (B,).
    """

    residuals: Tensor
    sampson_distances: Tensor
    sampson_rms: Tensor
    sampson_median: Tensor
    inlier_mask: Tensor
    inlier_count: Tensor
    inlier_ratio: Tensor
    valid_mask: Tensor
    finite_count: Tensor


@dataclass(frozen=True)
class EssentialMatrixEstimatorSolution:
    """Combined result of :meth:`EssentialMatrixEstimator.solve`.

    Attributes
    ----------
    E : Tensor
        Estimated essential matrix. Shape: (B, 3, 3).
    pose : RelativePoseResult
        Selected relative pose with cheirality diagnostics.
    quality : EssentialQualityReport
        Sampson-based credibility report.
    valid_mask : Tensor
        True only when both the pose and the quality report are valid. Shape: (B,).
    """

    E: Tensor
    pose: RelativePoseResult
    quality: EssentialQualityReport
    valid_mask: Tensor


class EssentialMatrixEstimator:
    """Two-view essential-matrix estimator: solve, decompose to R|t, and report quality.

    Public methods accept pixel coordinates plus intrinsics and normalize to camera
    coordinates internally. See the module docstring for the coordinate and failure
    conventions.

    Parameters
    ----------
    config : EssentialMatrixEstimatorConfig, default=EssentialMatrixEstimatorConfig()
        Cheirality, quality, and numerical thresholds. Validated in the constructor.

    Attributes
    ----------
    config : EssentialMatrixEstimatorConfig
        Frozen configuration used by every estimation call.

    Raises
    ------
    ValueError
        If any threshold in ``config`` is out of its valid range.
    """

    def __init__(
        self,
        config: EssentialMatrixEstimatorConfig = EssentialMatrixEstimatorConfig(),
    ) -> None:
        self._validate_config(config)
        self.config = config

    @staticmethod
    def _validate_config(config: EssentialMatrixEstimatorConfig) -> None:
        """Raise ``ValueError`` if any threshold is out of its valid range.

        Parameters
        ----------
        config : EssentialMatrixEstimatorConfig
            Configuration to validate; not mutated.

        Raises
        ------
        ValueError
            If a cheirality, quality, or epsilon threshold is non-finite or outside its
            valid range.
        """
        ch = config.cheirality
        if ch.min_points <= 0:
            raise ValueError("min_points must be positive")
        if ch.depth_eps < 0.0 or not math.isfinite(ch.depth_eps):
            raise ValueError("depth_eps must be finite and non-negative")
        if not 0.0 <= ch.min_positive_ratio <= 1.0:
            raise ValueError("min_positive_ratio must be in [0, 1]")
        if ch.ambiguity_count_margin < 0:
            raise ValueError("ambiguity_count_margin must be non-negative")
        if ch.eps <= 0.0 or not math.isfinite(ch.eps):
            raise ValueError("eps must be finite and positive")
        q = config.quality
        if q.sampson_threshold <= 0.0 or not math.isfinite(q.sampson_threshold):
            raise ValueError("sampson_threshold must be finite and positive")
        if q.min_inlier_count < 1:
            raise ValueError("min_inlier_count must be at least 1")
        if not 0.0 <= q.min_inlier_ratio <= 1.0:
            raise ValueError("min_inlier_ratio must be in [0, 1]")
        if config.normalize_eps <= 0.0 or not math.isfinite(config.normalize_eps):
            raise ValueError("normalize_eps must be finite and positive")
        if config.sampson_eps <= 0.0 or not math.isfinite(config.sampson_eps):
            raise ValueError("sampson_eps must be finite and positive")

    # -- normalized-coordinate normalization and 8-point solver core --

    @staticmethod
    def _to_normalized(points_px: Tensor, intrinsics: Tensor) -> Tensor:
        """Map pixel coordinates to normalized camera coordinates via ``K^{-1}``.

        Parameters
        ----------
        points_px : Tensor
            Pixel coordinates. Shape: (B, N, 2).
        intrinsics : Tensor
            Camera intrinsics ``K``. Shape: (B, 3, 3).

        Returns
        -------
        Tensor
            Normalized camera coordinates. Shape: (B, N, 2).
        """
        ones = points_px.new_ones(points_px.shape[:-1] + (1,))
        homog = torch.cat([points_px, ones], dim=-1)  # (B, N, 3)
        cam = torch.linalg.solve(
            intrinsics.unsqueeze(-3), homog.unsqueeze(-1)
        ).squeeze(-1)
        return cam[..., :2] / cam[..., 2:3]

    def _normalize_points(self, points: Tensor) -> tuple[Tensor, Tensor]:
        """Apply Hartley (isotropic) normalization to 2D points.

        Points are recentered on their centroid and rescaled so the mean distance to the
        origin is :math:`\\sqrt{2}`.

        Parameters
        ----------
        points : Tensor
            2D points. Shape: (B, N, 2).

        Returns
        -------
        tuple[Tensor, Tensor]
            ``points_norm`` with the same shape as ``points`` and the 3x3 similarity
            ``transform`` mapping the input points to the normalized space. Shape of
            ``transform``: (B, 3, 3).

        Raises
        ------
        ValueError
            If the mean radius is non-finite or collapses below ``normalize_eps``, which
            would make the scale ill-defined.
        """
        x_mean = points.mean(dim=1, keepdim=True)  # (B, 1, 2)
        centered = points - x_mean  # (B, N, 2)
        mean_radius = centered.norm(dim=-1, p=2).mean(dim=-1)  # (B,)
        if torch.any(
            (mean_radius <= self.config.normalize_eps) | ~torch.isfinite(mean_radius)
        ):
            raise ValueError("Hartley normalization requires non-degenerate points")

        scale = (2.0**0.5) / (mean_radius + self.config.normalize_eps)  # (B,)

        points_norm = centered * scale.view(-1, 1, 1)  # (B, N, 2)

        transform = points.new_zeros(points.shape[0], 3, 3)
        transform[..., 0, 0] = scale
        transform[..., 1, 1] = scale
        transform[..., 0, 2] = -scale * x_mean[..., 0, 0]
        transform[..., 1, 2] = -scale * x_mean[..., 0, 1]
        transform[..., 2, 2] = 1.0
        return points_norm, transform

    @staticmethod
    def _normalize_transformation(matrix: Tensor, eps: float = 1e-8) -> Tensor:
        """Scale ``matrix`` so its Frobenius norm is 1 (left unchanged when near zero)."""
        norm_val = torch.linalg.vector_norm(matrix, dim=(-2, -1), keepdim=True)
        return torch.where(norm_val.abs() > eps, matrix / (norm_val + eps), matrix)

    def _run_8point(
        self, points1: Tensor, points2: Tensor, weights: Tensor | None = None
    ) -> Tensor:
        """Estimate an essential matrix from normalized correspondences (8-point algorithm).

        Builds the linear design matrix, solves for the null-space vector, undoes the
        Hartley normalization, and projects the result onto the essential manifold.

        Parameters
        ----------
        points1, points2 : Tensor
            Matched normalized camera coordinates. Shape: (B, N, 2). Must share shape.
        weights : Tensor | None, default=None
            Optional non-negative per-correspondence weights. Shape: (B, N). When given,
            each design row is scaled by ``sqrt(weights)``; ``None`` is equivalent to
            uniform unit weights.

        Returns
        -------
        Tensor
            Essential matrix acting on the given normalized coordinates, Frobenius
            normalized with singular values projected to ``(s, s, 0)``. Shape: (B, 3, 3).

        Raises
        ------
        ValueError
            If fewer than 8 correspondences are supplied, if fewer than 8 positive weights
            are present, or if Hartley normalization degenerates.
        """
        if points1.shape[1] < 8:
            raise ValueError(
                "8-point essential estimation requires at least 8 points"
            )

        if weights is not None:
            weights = weights.clamp_min(0.0)
            valid_weight_count = (weights > 0.0).sum(dim=1)
            if torch.any(valid_weight_count < 8):
                raise ValueError(
                    "Weighted 8-point estimation requires at least 8 positive weights"
                )

        pts1n, t1 = self._normalize_points(points1)
        pts2n, t2 = self._normalize_points(points2)

        x1, y1 = pts1n[..., 0:1], pts1n[..., 1:2]  # (B, N, 1)
        x2, y2 = pts2n[..., 0:1], pts2n[..., 1:2]
        ones = points1.new_ones(x1.shape)

        # Design-matrix row [x2*x1, x2*y1, x2, y2*x1, y2*y1, y2, x1, y1, 1]; the
        # row-major coefficients reshape into E so that x2^T E x1 expands to the same
        # polynomial.
        a = torch.cat(
            [x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, ones], dim=-1
        )  # (B, N, 9)

        if weights is None:
            m = a.transpose(-2, -1) @ a  # (B, 9, 9)
        else:
            aw = a * weights.unsqueeze(-1).sqrt()
            m = aw.transpose(-2, -1) @ aw

        # Eigenvector of the smallest eigenvalue spans the null space (equivalent to the
        # smallest right singular vector of A).
        _, evecs = torch.linalg.eigh(m)
        e_hat = evecs[..., 0].reshape(-1, 3, 3)  # (B, 3, 3), Hartley space

        # Undo Hartley normalization to recover E in normalized camera space. The
        # essential constraint (two equal nonzero singular values) is NOT preserved by the
        # Hartley similarity, so the (s, s, 0) projection must run on E_raw rather than on
        # e_hat. See known_intrinsics_single_frame_relative_extrinsics.md, Section 6.4.
        e_raw = t2.transpose(-2, -1) @ (e_hat @ t1)  # (B, 3, 3)

        # Project onto the essential manifold: two equal nonzero singular values and a
        # zero third. torch.linalg.svd returns Vh (=V^T) directly; do not transpose again.
        u, s, vh = torch.linalg.svd(e_raw)
        s_avg = (s[..., 0] + s[..., 1]) / 2.0
        s_new = points1.new_zeros(s.shape)
        s_new[..., 0] = s_avg
        s_new[..., 1] = s_avg
        e = u @ torch.diag_embed(s_new) @ vh  # (B, 3, 3)
        return self._normalize_transformation(e, self.config.normalize_eps)

    @torch.no_grad()
    def estimate_essential(
        self,
        points1_px: Tensor,
        points2_px: Tensor,
        intrinsics1: Tensor,
        intrinsics2: Tensor,
        weights: Tensor | None = None,
    ) -> Tensor:
        """Estimate an essential matrix from pixel correspondences with known intrinsics.

        Parameters
        ----------
        points1_px, points2_px : Tensor
            Matched pixel coordinates. Shape: (B, N, 2).
        intrinsics1, intrinsics2 : Tensor
            Camera intrinsics ``K`` for each view. Shape: (B, 3, 3).
        weights : Tensor | None, default=None
            Optional non-negative per-correspondence weights. Shape: (B, N).

        Returns
        -------
        Tensor
            Essential matrix in normalized camera coordinates, Frobenius normalized with
            singular values ``(s, s, 0)``. Shape: (B, 3, 3).

        Notes
        -----
        The output is always projected onto the essential manifold, so a degenerate input
        yields a finite, well-formed E with no error signal. Use :meth:`quality_report`
        to assess credibility.
        """
        x1 = self._to_normalized(points1_px, intrinsics1)
        x2 = self._to_normalized(points2_px, intrinsics2)
        return self._run_8point(x1, x2, weights)

    # -- candidate decomposition and cheirality-selection helpers --

    @staticmethod
    def _sanitize_confidence(confidence: Tensor | None, reference: Tensor) -> Tensor:
        """Return a (B, N) confidence tensor, replacing invalid entries with 0.

        ``None`` maps to unit confidence. Non-finite or non-positive values are zeroed and
        the dtype is cast to that of ``reference``.
        """
        if confidence is None:
            return reference.new_ones(reference.shape[:2])
        return torch.where(
            torch.isfinite(confidence) & (confidence > 0.0),
            confidence.to(dtype=reference.dtype),
            torch.zeros_like(confidence, dtype=reference.dtype),
        )

    @staticmethod
    def _gather_candidate(values: Tensor, indices: Tensor) -> Tensor:
        """Pick one of four candidates per batch item.

        Parameters
        ----------
        values : Tensor
            Candidate-stacked values. Shape: (B, 4, ...).
        indices : Tensor
            Selected candidate index per batch item. Shape: (B,).

        Returns
        -------
        Tensor
            The selected candidate with the candidate axis removed. Shape: (B, ...).
        """
        gather_shape = [values.shape[0], 1] + [1] * (values.ndim - 2)
        expanded = indices.reshape(gather_shape).expand(-1, 1, *values.shape[2:])
        return torch.gather(values, dim=1, index=expanded).squeeze(1)

    @staticmethod
    def _normalize_translation(translation: Tensor, eps: float) -> Tensor:
        """Return ``translation`` scaled to unit length along its last axis."""
        norm = torch.linalg.vector_norm(translation, dim=-1, keepdim=True)
        return translation / norm.clamp_min(eps)

    def _validate_pose_inputs(
        self,
        essential: Tensor,
        x_i: Tensor,
        x_j: Tensor,
        confidence_i: Tensor | None,
        confidence_j: Tensor | None,
    ) -> None:
        """Validate shapes and confidence tensors for pose recovery.

        Parameters
        ----------
        essential : Tensor
            Essential matrix. Shape: (B, 3, 3).
        x_i, x_j : Tensor
            Matched normalized camera coordinates. Shape: (B, N, 2). Must match.
        confidence_i, confidence_j : Tensor | None
            Optional per-correspondence confidences. When given, shape must be (B, N).

        Raises
        ------
        ValueError
            If shapes are inconsistent, fewer than ``min_points`` correspondences are
            supplied, or a confidence tensor does not have shape (B, N).
        """

        # These checks prevent silent broadcasting in the candidate expansion path.
        if x_i.shape != x_j.shape:
            raise ValueError(
                f"x_i and x_j must have matching shapes: {x_i.shape} != {x_j.shape}"
            )
        if essential.shape[0] != x_i.shape[0]:
            raise ValueError(
                "E_ji and normalized correspondences must share batch size"
            )
        if x_i.shape[-2] < self.config.cheirality.min_points:
            raise ValueError(
                f"Step 3 requires at least {self.config.cheirality.min_points} correspondences, "
                f"got {x_i.shape[-2]}"
            )

        for name, confidence in (
            ("confidence_i", confidence_i),
            ("confidence_j", confidence_j),
        ):
            if confidence is None:
                continue
            # A singleton confidence dimension would otherwise be expanded to all
            # correspondences and silently alter weighted cheirality.
            if confidence.shape != x_i.shape[:2]:
                raise ValueError(
                    f"{name} must have shape (B, N), got {tuple(confidence.shape)}"
                )

    def _validate_unit_triangulation_inputs(
        self, x_i: Tensor, R_ji: Tensor, t_hat_ji: Tensor
    ) -> None:
        """Validate batched pose shapes before triangulation.

        Raises
        ------
        ValueError
            If ``R_ji`` is not (B, 3, 3) or ``t_hat_ji`` is not (B, 3) for the batch size
            implied by ``x_i``. Singleton transforms would otherwise broadcast and mix
            independent view pairs.
        """
        batch_size = x_i.shape[0]
        # Assignment into a batched camera tensor broadcasts singleton transforms.
        # Reject that because each batch item represents an independent view pair.
        if R_ji.shape != (batch_size, 3, 3):
            raise ValueError(
                f"R_ji must have shape (B, 3, 3), got {tuple(R_ji.shape)}"
            )
        if t_hat_ji.shape != (batch_size, 3):
            raise ValueError(
                f"t_hat_ji must have shape (B, 3), got {tuple(t_hat_ji.shape)}"
            )

    def _decompose_candidates(self, E_ji: Tensor) -> tuple[Tensor, Tensor]:
        """Decompose ``E`` into the four candidate relative poses.

        Sign-corrects the SVD factors so they are proper rotations, then forms the two
        rotation solutions and the up/down translation directions.

        Parameters
        ----------
        E_ji : Tensor
            Essential matrix. Shape: (B, 3, 3).

        Returns
        -------
        tuple[Tensor, Tensor]
            ``rotations`` of shape (B, 4, 3, 3) and ``translations`` of shape (B, 4, 3),
            in candidate order (R1, +t), (R1, -t), (R2, +t), (R2, -t).
        """
        u_mat, _, vh_mat = torch.linalg.svd(E_ji)

        u_mat = u_mat.clone()
        vh_mat = vh_mat.clone()
        u_flip = torch.linalg.det(u_mat) < 0.0
        vh_flip = torch.linalg.det(vh_mat) < 0.0
        u_mat[u_flip, :, -1] *= -1.0
        vh_mat[vh_flip, -1, :] *= -1.0

        w_mat = E_ji.new_tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        rotation_1 = u_mat @ w_mat @ vh_mat
        rotation_2 = u_mat @ w_mat.transpose(-2, -1) @ vh_mat

        rotations = torch.stack(
            [rotation_1, rotation_1, rotation_2, rotation_2], dim=1
        )
        det_negative = torch.linalg.det(rotations) < 0.0
        rotations = torch.where(det_negative[..., None, None], -rotations, rotations)

        translation = self._normalize_translation(
            u_mat[..., 2], self.config.cheirality.eps
        )
        translations = torch.stack(
            [translation, -translation, translation, -translation], dim=1
        )
        return rotations, translations

    def _triangulate_unit_baseline(
        self,
        x_i: Tensor,
        x_j: Tensor,
        R_ji: Tensor,
        t_hat_ji: Tensor,
        confidence_i: Tensor | None = None,
        confidence_j: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Triangulate correspondences in baseline-scale units with a shared DLT.

        Treats camera i as the identity pose and camera j as ``(R_ji | t_hat_ji)`` with an
        identity intrinsics, so the returned depths are in units of the baseline magnitude.

        Parameters
        ----------
        x_i, x_j : Tensor
            Matched normalized camera coordinates. Shape: (B, N, 2).
        R_ji : Tensor
            Relative rotation i->j. Shape: (B, 3, 3).
        t_hat_ji : Tensor
            Unit relative translation i->j. Shape: (B, 3).
        confidence_i, confidence_j : Tensor | None, default=None
            Optional per-correspondence confidences passed to the DLT solver.

        Returns
        -------
        tuple[Tensor, Tensor, Tensor]
            ``points_i`` and ``points_j`` of shape (B, N, 3) in their respective camera
            frames, and ``valid_mask`` of shape (B, N) marking finite DLT solutions.
            Invalid entries are NaN in both point tensors.
        """
        self._validate_unit_triangulation_inputs(x_i, R_ji, t_hat_ji)
        batch_size = x_i.shape[0]

        world_to_camera = x_i.new_zeros(batch_size, 2, 4, 4)
        eye_3 = torch.eye(3, dtype=x_i.dtype, device=x_i.device)
        world_to_camera[:, 0, :3, :3] = eye_3
        world_to_camera[:, 0, 3, 3] = 1.0
        world_to_camera[:, 1, :3, :3] = R_ji
        world_to_camera[:, 1, :3, 3] = t_hat_ji
        world_to_camera[:, 1, 3, 3] = 1.0

        intrinsics = eye_3.reshape(1, 1, 3, 3).expand(batch_size, 2, -1, -1)
        points_2d = torch.stack([x_i, x_j], dim=1)

        confidence = None
        if confidence_i is not None or confidence_j is not None:
            conf_i = self._sanitize_confidence(confidence_i, x_i)
            conf_j = self._sanitize_confidence(confidence_j, x_i)
            confidence = torch.stack([conf_i, conf_j], dim=1)

        points_i, valid_mask = triangulate_points_dlt(
            points_2d=points_2d,
            world_to_camera=world_to_camera,
            intrinsics=intrinsics,
            confidence=confidence,
        )
        # Reproject the triangulated points into camera j and mask invalid entries to NaN.
        points_j = points_i @ R_ji.transpose(-2, -1) + t_hat_ji[:, None, :]
        points_j = torch.where(
            valid_mask.unsqueeze(-1), points_j, torch.full_like(points_j, torch.nan)
        )
        return points_i, points_j, valid_mask

    def _recover_relative_pose(
        self,
        E_ji: Tensor,
        x_i: Tensor,
        x_j: Tensor,
        confidence_i: Tensor | None = None,
        confidence_j: Tensor | None = None,
    ) -> RelativePoseResult:
        """Select the relative pose from ``E`` via cheirality voting.

        Decomposes ``E`` into four candidates, triangulates the correspondences under each,
        scores them by confidence-weighted positive-depth count, and selects the argmax.
        Per-candidate counts and ambiguity/validity flags are reported alongside the choice.

        Parameters
        ----------
        E_ji : Tensor
            Essential matrix. Shape: (B, 3, 3).
        x_i, x_j : Tensor
            Matched normalized camera coordinates. Shape: (B, N, 2).
        confidence_i, confidence_j : Tensor | None, default=None
            Optional per-correspondence confidences weighting the positive-depth vote.

        Returns
        -------
        RelativePoseResult
            Selected pose plus cheirality diagnostics. ``valid_mask`` is False when the
            selected candidate lacks enough positive-depth points or is ambiguous.

        Raises
        ------
        ValueError
            If inputs fail shape or point-count validation (see
            :meth:`_validate_pose_inputs`).
        """
        self._validate_pose_inputs(E_ji, x_i, x_j, confidence_i, confidence_j)

        rotations, translations = self._decompose_candidates(E_ji)
        batch_size, num_candidates = rotations.shape[:2]
        num_points = x_i.shape[1]

        x_i_candidates = (
            x_i[:, None, :, :]
            .expand(batch_size, num_candidates, num_points, 2)
            .reshape(batch_size * num_candidates, num_points, 2)
        )
        x_j_candidates = (
            x_j[:, None, :, :]
            .expand(batch_size, num_candidates, num_points, 2)
            .reshape(batch_size * num_candidates, num_points, 2)
        )
        rotations_flat = rotations.reshape(batch_size * num_candidates, 3, 3)
        translations_flat = translations.reshape(batch_size * num_candidates, 3)

        conf_i = self._sanitize_confidence(confidence_i, x_i)
        conf_j = self._sanitize_confidence(confidence_j, x_i)
        conf_i_candidates = (
            conf_i[:, None, :]
            .expand(batch_size, num_candidates, num_points)
            .reshape(batch_size * num_candidates, num_points)
        )
        conf_j_candidates = (
            conf_j[:, None, :]
            .expand(batch_size, num_candidates, num_points)
            .reshape(batch_size * num_candidates, num_points)
        )

        points_i_flat, points_j_flat, triangulation_valid_flat = (
            self._triangulate_unit_baseline(
                x_i_candidates,
                x_j_candidates,
                rotations_flat,
                translations_flat,
                conf_i_candidates,
                conf_j_candidates,
            )
        )
        points_i_all = points_i_flat.reshape(
            batch_size, num_candidates, num_points, 3
        )
        points_j_all = points_j_flat.reshape(
            batch_size, num_candidates, num_points, 3
        )
        triangulation_valid_all = triangulation_valid_flat.reshape(
            batch_size, num_candidates, num_points
        )

        positive_depth_all = (
            triangulation_valid_all
            & (points_i_all[..., 2] > self.config.cheirality.depth_eps)
            & (points_j_all[..., 2] > self.config.cheirality.depth_eps)
        )
        candidate_positive_counts = positive_depth_all.sum(dim=-1)

        point_weight = torch.sqrt(conf_i * conf_j)
        candidate_weighted_scores = (
            positive_depth_all.to(dtype=x_i.dtype) * point_weight[:, None, :]
        ).sum(dim=-1)
        selected_candidate = candidate_weighted_scores.argmax(dim=1)

        selected_counts = torch.gather(
            candidate_positive_counts, dim=1, index=selected_candidate[:, None]
        ).squeeze(1)
        top_counts = torch.topk(candidate_positive_counts, k=2, dim=1).values
        ambiguous_mask = (
            top_counts[:, 0] - top_counts[:, 1]
            <= self.config.cheirality.ambiguity_count_margin
        )
        min_positive_count = math.ceil(
            num_points * self.config.cheirality.min_positive_ratio
        )
        valid_mask = (
            (selected_counts >= min_positive_count)
            & (selected_counts > 0)
            & ~ambiguous_mask
        )

        return RelativePoseResult(
            R_ji=self._gather_candidate(rotations, selected_candidate),
            t_hat_ji=self._gather_candidate(translations, selected_candidate),
            points_i_unit=self._gather_candidate(points_i_all, selected_candidate),
            points_j_unit=self._gather_candidate(points_j_all, selected_candidate),
            triangulation_valid_mask=self._gather_candidate(
                triangulation_valid_all, selected_candidate
            ),
            positive_depth_mask=self._gather_candidate(
                positive_depth_all, selected_candidate
            ),
            candidate_positive_counts=candidate_positive_counts,
            candidate_weighted_scores=candidate_weighted_scores,
            selected_candidate=selected_candidate,
            valid_mask=valid_mask,
            ambiguous_mask=ambiguous_mask,
        )

    @torch.no_grad()
    def decompose_essential(
        self,
        E: Tensor,
        points1_px: Tensor,
        points2_px: Tensor,
        intrinsics1: Tensor,
        intrinsics2: Tensor,
        confidence_i: Tensor | None = None,
        confidence_j: Tensor | None = None,
    ) -> RelativePoseResult:
        """Recover the relative pose from ``E`` using pixel correspondences.

        Parameters
        ----------
        E : Tensor
            Essential matrix. Shape: (B, 3, 3).
        points1_px, points2_px : Tensor
            Matched pixel coordinates. Shape: (B, N, 2).
        intrinsics1, intrinsics2 : Tensor
            Camera intrinsics ``K`` for each view. Shape: (B, 3, 3).
        confidence_i, confidence_j : Tensor | None, default=None
            Optional per-correspondence confidences weighting the cheirality vote.
            Shape: (B, N).

        Returns
        -------
        RelativePoseResult
            Selected relative pose and cheirality diagnostics. ``valid_mask`` is False
            when the pose cannot be disambiguated or lacks positive-depth support.

        Raises
        ------
        ValueError
            If inputs fail shape or point-count validation.
        """
        x_i = self._to_normalized(points1_px, intrinsics1)
        x_j = self._to_normalized(points2_px, intrinsics2)
        return self._recover_relative_pose(E, x_i, x_j, confidence_i, confidence_j)

    # -- Sampson-based quality reporting --

    @staticmethod
    def _homogeneous(points: Tensor) -> Tensor:
        """Append a homogeneous coordinate of ones to the last axis of ``points``."""
        ones = points.new_ones(points.shape[:-1] + (1,))
        return torch.cat([points, ones], dim=-1)

    def _epipolar_residuals(
        self, points1: Tensor, points2: Tensor, E: Tensor
    ) -> Tensor:
        """Compute the algebraic epipolar residual ``x_2^T E x_1`` per correspondence.

        Parameters
        ----------
        points1, points2 : Tensor
            Matched normalized camera coordinates. Shape: (B, N, 2).
        E : Tensor
            Essential matrix. Shape: (B, 3, 3).

        Returns
        -------
        Tensor
            Per-correspondence residual. Shape: (B, N).
        """
        x1h = self._homogeneous(points1)  # (B, N, 3)
        x2h = self._homogeneous(points2)  # (B, N, 3)
        # E @ x1 as row vectors; the row-wise dot with x2 equals x2^T E x1.
        ex1 = x1h @ E.transpose(-2, -1)  # (B, N, 3)
        return (x2h * ex1).sum(dim=-1)  # (B, N)

    def _sampson_distances(
        self, points1: Tensor, points2: Tensor, E: Tensor
    ) -> Tensor:
        """Compute the Sampson (first-order) geometric residual per correspondence.

        Parameters
        ----------
        points1, points2 : Tensor
            Matched normalized camera coordinates. Shape: (B, N, 2).
        E : Tensor
            Essential matrix. Shape: (B, 3, 3).

        Returns
        -------
        Tensor
            Per-correspondence Sampson distance in normalized camera units. Shape: (B, N).
        """
        eps = self.config.sampson_eps
        x1h = self._homogeneous(points1)
        x2h = self._homogeneous(points2)
        ex1 = x1h @ E.transpose(-2, -1)  # E @ x1, one row per point (B, N, 3)
        etx2 = x2h @ E  # E^T @ x2, one row per point (B, N, 3)
        r = (x2h * ex1).sum(dim=-1)  # (B, N)
        # Gradient restricted to the first two components (the homogeneous third is the
        # constant 1).
        denom = ex1[..., :2].square().sum(dim=-1) + etx2[..., :2].square().sum(
            dim=-1
        )
        sampson_sq = r.square() / (denom + eps)
        return sampson_sq.clamp_min(0.0).sqrt()  # (B, N)

    def _quality_report_core(
        self, points1: Tensor, points2: Tensor, E: Tensor
    ) -> EssentialQualityReport:
        """Assemble the Sampson-based credibility report for normalized correspondences.

        Computes residuals, Sampson distances, inlier statistics, and finite-point
        reductions (RMS and median). Reductions are masked so non-finite entries never
        contribute.

        Parameters
        ----------
        points1, points2 : Tensor
            Matched normalized camera coordinates. Shape: (B, N, 2).
        E : Tensor
            Essential matrix. Shape: (B, 3, 3).

        Returns
        -------
        EssentialQualityReport
            Residuals, Sampson distances, inlier statistics, and ``valid_mask``.
        """
        residuals = self._epipolar_residuals(points1, points2, E)  # (B, N)
        sampson = self._sampson_distances(points1, points2, E)  # (B, N)

        finite_pts = torch.isfinite(points1).all(dim=-1) & torch.isfinite(
            points2
        ).all(dim=-1)  # (B, N)
        finite_e = torch.isfinite(E).all(dim=(-2, -1))  # (B,)
        finite_mask = finite_pts & finite_e.unsqueeze(-1)  # (B, N)

        inlier_mask = finite_mask & (
            sampson <= self.config.quality.sampson_threshold
        )  # NaN <= t -> False
        inlier_count = inlier_mask.sum(dim=1)  # (B,)
        finite_count = finite_mask.sum(dim=1)  # (B,)
        inlier_ratio = torch.where(
            finite_count > 0,
            inlier_count.to(sampson.dtype)
            / finite_count.clamp_min(1).to(sampson.dtype),
            torch.zeros_like(finite_count, dtype=sampson.dtype),
        )

        # RMS over finite points
        sq = sampson.square() * finite_mask.to(sampson.dtype)
        rms_num = sq.sum(dim=1)
        rms_den = finite_count.clamp_min(1).to(sampson.dtype)
        sampson_rms = (rms_num / rms_den).clamp_min(0.0).sqrt()
        sampson_rms = torch.where(
            finite_count > 0, sampson_rms, torch.full_like(sampson_rms, float("nan"))
        )

        # Median over finite points (non-finite masked to +inf; median of all-inf = inf)
        sampson_for_median = sampson.masked_fill(~finite_mask, float("inf"))
        sampson_median = torch.median(sampson_for_median, dim=-1).values
        sampson_median = torch.where(
            finite_count > 0,
            sampson_median,
            torch.full_like(sampson_median, float("nan")),
        )

        valid_mask = (
            (inlier_count >= self.config.quality.min_inlier_count)
            & (inlier_ratio >= self.config.quality.min_inlier_ratio)
            & (finite_count > 0)
        )

        return EssentialQualityReport(
            residuals=residuals,
            sampson_distances=sampson,
            sampson_rms=sampson_rms,
            sampson_median=sampson_median,
            inlier_mask=inlier_mask,
            inlier_count=inlier_count,
            inlier_ratio=inlier_ratio,
            valid_mask=valid_mask,
            finite_count=finite_count,
        )

    @torch.no_grad()
    def quality_report(
        self,
        points1_px: Tensor,
        points2_px: Tensor,
        intrinsics1: Tensor,
        intrinsics2: Tensor,
        E: Tensor,
    ) -> EssentialQualityReport:
        """Build the Sampson-based credibility report from pixel correspondences.

        Parameters
        ----------
        points1_px, points2_px : Tensor
            Matched pixel coordinates. Shape: (B, N, 2).
        intrinsics1, intrinsics2 : Tensor
            Camera intrinsics ``K`` for each view. Shape: (B, 3, 3).
        E : Tensor
            Essential matrix to evaluate. Shape: (B, 3, 3).

        Returns
        -------
        EssentialQualityReport
            Residuals, Sampson distances, inlier statistics, and ``valid_mask``.
        """
        x1 = self._to_normalized(points1_px, intrinsics1)
        x2 = self._to_normalized(points2_px, intrinsics2)
        return self._quality_report_core(x1, x2, E)

    @torch.no_grad()
    def solve(
        self,
        points1_px: Tensor,
        points2_px: Tensor,
        intrinsics1: Tensor,
        intrinsics2: Tensor,
        confidence_i: Tensor | None = None,
        confidence_j: Tensor | None = None,
    ) -> EssentialMatrixEstimatorSolution:
        """Estimate E, recover the relative pose, and report quality in one pass.

        Normalizes the pixel correspondences once and threads the normalized coordinates
        through the solver, pose recovery, and quality report. The 8-point weights are the
        product of the two confidence tensors (unit weights when both are ``None``).

        Parameters
        ----------
        points1_px, points2_px : Tensor
            Matched pixel coordinates. Shape: (B, N, 2).
        intrinsics1, intrinsics2 : Tensor
            Camera intrinsics ``K`` for each view. Shape: (B, 3, 3).
        confidence_i, confidence_j : Tensor | None, default=None
            Optional per-correspondence confidences. Shape: (B, N). Non-finite or
            non-positive entries are treated as zero.

        Returns
        -------
        EssentialMatrixEstimatorSolution
            The estimated ``E``, selected pose, quality report, and an overall
            ``valid_mask`` that is True only when both pose and quality are valid.
        """
        x1 = self._to_normalized(points1_px, intrinsics1)
        x2 = self._to_normalized(points2_px, intrinsics2)
        ci = self._sanitize_confidence(confidence_i, x1)
        cj = self._sanitize_confidence(confidence_j, x1)
        weights = (
            ci * cj
        )  # Unit weights when both are None (equivalent to unweighted DLT)
        E = self._run_8point(x1, x2, weights)
        pose = self._recover_relative_pose(E, x1, x2, confidence_i, confidence_j)
        quality = self._quality_report_core(x1, x2, E)
        valid_mask = quality.valid_mask & pose.valid_mask
        return EssentialMatrixEstimatorSolution(
            E=E, pose=pose, quality=quality, valid_mask=valid_mask
        )
