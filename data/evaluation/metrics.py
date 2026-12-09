"""
Metrics computation module for hand pose evaluation.

This module provides functions for computing:
- Static metrics: MPJPE, MPVPE, AUC
- Dynamic metrics: Acceleration error
- Occlusion-aware metrics (sample-wise and sequence-wise)
"""

import numpy as np
from numpy import ndarray
from tqdm import tqdm

from common.utils.geometry import apply_procrustes_alignment
from common.utils import compute_points_acceleration_error, compute_points_pck_auc

from .geometry import AlignedData

AUC_UPPER_THRESH_JOINTS = 20.0  # mm, upper bound for Joint AUC computation
AUC_UPPER_THRESH_VERTICES = 20.0  # mm, upper bound for Vertices AUC computation
ACCEL_FPS = 1  # not really FPS, just a scaling factor for acceleration error to be in mm/s^2, 1 means no scaling, same as original frame rate of data.


# =============================================================================
# Helper Functions
# =============================================================================
def _compute_l2_distance(
    src3d: ndarray, tgt3d: ndarray, desc: str, verbose: bool = True
) -> ndarray:
    """Compute per-sample L2 distance tensor between two 3D point sets."""
    return np.concatenate(
        [
            np.linalg.norm(src3d[i : i + 1] - tgt3d[i : i + 1], axis=-1)
            for i in tqdm(
                range(src3d.shape[0]), ascii=True, desc=desc, disable=not verbose
            )
        ],
        axis=0,
    )


def _mean_with_fallback(values: ndarray, mask: ndarray) -> float:
    """Return mean over masked samples, defaulting to 0 when mask is empty."""
    if mask.ndim != 1:
        raise ValueError(
            "Mask for averaging must be 1D and align with batch dimension"
        )
    if not mask.any():
        return 0.0
    return float(values[mask].mean())


def _build_hand_masks(valid: ndarray, is_right: ndarray) -> dict[str, ndarray]:
    """Create boolean masks for all/left/right hand samples."""
    valid_mask = valid.astype(bool)
    right_mask = is_right.astype(bool) & valid_mask
    left_mask = np.logical_not(is_right.astype(bool)) & valid_mask
    return {"all": valid_mask, "left": left_mask, "right": right_mask}


def _assign_metric_group(
    output_metrics: dict[str, float],
    metric_name: str,
    values: ndarray,
    mask_groups: dict[str, ndarray],
) -> None:
    """Populate metric dictionary with group-wise means."""
    for group_name, mask in mask_groups.items():
        suffix = "" if group_name == "all" else f"-{group_name.capitalize()}"
        output_metrics[f"{metric_name}{suffix}"] = _mean_with_fallback(values, mask)


def _split_sequences_by_hand(
    seq_indices: list[ndarray], mask_groups: dict[str, ndarray]
) -> tuple[list[ndarray], list[ndarray]]:
    """Split sequence indices into left/right subsets based on masks."""
    left_sequences: list[ndarray] = []
    right_sequences: list[ndarray] = []
    left_mask = mask_groups["left"]
    right_mask = mask_groups["right"]

    for ind in seq_indices:
        has_left = left_mask[ind].any()
        has_right = right_mask[ind].any()
        if has_left and has_right:
            raise ValueError(
                "Sequence has both left and right hand, "
                f"only support one hand per sequence. Sequence indices: {ind}"
            )
        if has_left:
            left_sequences.append(ind)
        elif has_right:
            right_sequences.append(ind)

    return left_sequences, right_sequences


def _assign_auc_metrics(
    output_metrics: dict[str, float],
    aligned: AlignedData,
    mask_groups: dict[str, ndarray],
    joint_auc_upper_threshold: float,
    vertex_auc_upper_threshold: float,
) -> None:
    """Populate joint and vertex AUC metrics across all mask groups."""
    auc_specs = [
        (
            "J",
            aligned.ra_j3d,
            aligned.pa_j3d,
            aligned.gt_j3d,
            joint_auc_upper_threshold,
        ),
        (
            "V",
            aligned.ra_v3d,
            aligned.pa_v3d,
            aligned.gt_v3d,
            vertex_auc_upper_threshold,
        ),
    ]
    for obj_type, ra_pred, pa_pred, gt_data, thresh in auc_specs:
        auc_thresh_str = str(int(thresh))
        for align_type, pred_data in [("RA", ra_pred), ("PA", pa_pred)]:
            for group_name, mask in mask_groups.items():
                suffix = "" if group_name == "all" else f"-{group_name.capitalize()}"
                metric_key = f"{align_type}-{obj_type}-AUC-{auc_thresh_str}{suffix}"
                if mask.any():
                    output_metrics[metric_key] = compute_points_pck_auc(
                        pred_data,
                        gt_data,
                        mask,
                        threshold_max=thresh,
                        align_root=False,
                    )
                else:
                    output_metrics[metric_key] = 0.0


# =============================================================================
# Main Metric Functions
# =============================================================================
def perform_minimal_evaluation(
    pred_j3d: ndarray,
    gt_j3d: ndarray,
    valid: ndarray,
    is_right: ndarray,
    verbose: bool = True,
) -> dict[str, float]:
    """
    Perform minimal evaluation only including MPJPE.

    Args:
        pred_j3d: [N, 21, 3] Predicted 3D joints
        gt_j3d: [N, 21, 3] Ground truth 3D joints
        valid: [N,] Validity mask
        is_right: [N,] Right hand flag
        verbose: Whether to print progress

    Returns:
        Dictionary with RA-JPE and PA-JPE metrics
    """
    if verbose:
        print("Performing Minimal Evaluation...")

    # Root Alignment
    ra_j3d = (pred_j3d - pred_j3d[:, 0:1, :]) * 1000.0
    gt_j3d_aligned = (gt_j3d - gt_j3d[:, 0:1, :]) * 1000.0
    pa_j3d = apply_procrustes_alignment(ra_j3d, gt_j3d_aligned)[0]

    # Compute MPJPE
    rajpe_per_sample = np.linalg.norm(ra_j3d - gt_j3d_aligned, axis=-1).mean(axis=-1)
    pajpe_per_sample = np.linalg.norm(pa_j3d - gt_j3d_aligned, axis=-1).mean(axis=-1)

    valid_indices = valid.astype(bool)
    left_indices = (~is_right.astype(bool)) & valid_indices
    right_indices = is_right.astype(bool) & valid_indices

    mrcs: dict[str, float] = {}
    mrcs["RA-JPE"] = rajpe_per_sample[valid_indices].mean()
    mrcs["PA-JPE"] = pajpe_per_sample[valid_indices].mean()
    mrcs["RA-JPE-Left"] = (
        rajpe_per_sample[left_indices].mean() if left_indices.any() else 0.0
    )
    mrcs["RA-JPE-Right"] = (
        rajpe_per_sample[right_indices].mean() if right_indices.any() else 0.0
    )
    mrcs["PA-JPE-Left"] = (
        pajpe_per_sample[left_indices].mean() if left_indices.any() else 0.0
    )
    mrcs["PA-JPE-Right"] = (
        pajpe_per_sample[right_indices].mean() if right_indices.any() else 0.0
    )

    if verbose:
        mrcs_str = {key: f"{value:6.2f}" for key, value in mrcs.items()}
        print(
            f"RA-JPE: {mrcs_str['RA-JPE']} (all), "
            f"{mrcs_str['RA-JPE-Left']} (left), {mrcs_str['RA-JPE-Right']} (right)"
        )
        print(
            f"PA-JPE: {mrcs_str['PA-JPE']} (all), "
            f"{mrcs_str['PA-JPE-Left']} (left), {mrcs_str['PA-JPE-Right']} (right)"
        )

    return mrcs


def compute_static_metrics(
    aligned: AlignedData,
    valid: ndarray,
    is_right: ndarray,
    verbose: bool = True,
    *,
    joint_auc_upper_threshold: float = AUC_UPPER_THRESH_JOINTS,
    vertex_auc_upper_threshold: float = AUC_UPPER_THRESH_VERTICES,
) -> dict[str, float]:
    """Compute static aligned MANO geometry metrics.

    The AUC thresholds are explicit because benchmark protocols may use different
    PCK integration ranges for joints and vertices.

    Parameters
    ----------
    aligned : AlignedData
        Root- and Procrustes-aligned joints and vertices in millimeters.
    valid : numpy.ndarray
        Sample validity mask. Shape: (N,).
    is_right : numpy.ndarray
        Right-hand indicator. Shape: (N,).
    verbose : bool, default=True
        Print metric progress.
    joint_auc_upper_threshold : float, default=20.0
        Upper PCK threshold in millimeters for joint AUC.
    vertex_auc_upper_threshold : float, default=20.0
        Upper PCK threshold in millimeters for vertex AUC.

    Returns
    -------
    dict[str, float]
        MPJPE, MPVPE, and AUC metrics keyed by alignment and threshold.
    """
    output_metrics: dict[str, float] = {}
    mask_groups = _build_hand_masks(valid, is_right)

    # Compute MPJPE (Mean Per Joint Position Error)
    rajpe_per_sample = _compute_l2_distance(
        aligned.ra_j3d,
        aligned.gt_j3d,
        desc="Compute Root Aligned Joint Position Error",
        verbose=verbose,
    )
    pajpe_per_sample = _compute_l2_distance(
        aligned.pa_j3d,
        aligned.gt_j3d,
        desc="Compute Procrustes Aligned Joint Position Error",
        verbose=verbose,
    )

    _assign_metric_group(output_metrics, "RA-MPJPE", rajpe_per_sample, mask_groups)
    _assign_metric_group(output_metrics, "PA-MPJPE", pajpe_per_sample, mask_groups)

    # Compute MPVPE (Mean Per Vertex Position Error)
    ravpe_per_sample = _compute_l2_distance(
        aligned.ra_v3d,
        aligned.gt_v3d,
        desc="Compute Root Aligned Vertex Position Error",
        verbose=verbose,
    )
    pavpe_per_sample = _compute_l2_distance(
        aligned.pa_v3d,
        aligned.gt_v3d,
        desc="Compute Procrustes Aligned Vertex Position Error",
        verbose=verbose,
    )

    _assign_metric_group(output_metrics, "RA-MPVPE", ravpe_per_sample, mask_groups)
    _assign_metric_group(output_metrics, "PA-MPVPE", pavpe_per_sample, mask_groups)

    # Compute AUC (Area Under Curve for PCK)
    if verbose:
        print("Computing AUC...")
    _assign_auc_metrics(
        output_metrics,
        aligned,
        mask_groups,
        joint_auc_upper_threshold,
        vertex_auc_upper_threshold,
    )

    return output_metrics


def compute_dynamic_metrics(
    aligned: AlignedData,
    seq_indices: list[ndarray],
    valid: ndarray,
    is_right: ndarray,
    verbose: bool = True,
) -> dict[str, float]:
    """
    Compute dynamic metrics for predicted and ground truth 3D joints.

    Args:
        aligned: AlignedData containing aligned predictions and ground truth
        seq_indices: List of sequence frame indices
        valid: [N,] Validity mask
        is_right: [N,] Right hand flag
        verbose: Whether to print progress

    Returns:
        Dictionary with acceleration error metrics
    """
    output_metrics: dict[str, float] = {}
    mask_groups = _build_hand_masks(valid, is_right)

    # Split sequences into left and right hand sequences
    if verbose:
        print("Splitting sequences into left and right...")
    left_seq_indices, right_seq_indices = _split_sequences_by_hand(
        seq_indices, mask_groups
    )

    # Compute Acceleration Error (measures motion smoothness)
    if verbose:
        print("Computing Acceleration Error (Frame-wise, original FPS)...")

    output_metrics["Accel"] = compute_points_acceleration_error(
        [aligned.ra_j3d[ind] for ind in seq_indices],
        [aligned.gt_j3d[ind] for ind in seq_indices],
        [valid[ind] for ind in seq_indices],
        fps=ACCEL_FPS,
        align_root=False,
    )
    output_metrics["Accel-Left"] = (
        compute_points_acceleration_error(
            [aligned.ra_j3d[ind] for ind in left_seq_indices],
            [aligned.gt_j3d[ind] for ind in left_seq_indices],
            [valid[ind] for ind in left_seq_indices],
            fps=ACCEL_FPS,
            align_root=False,
        )
        if len(left_seq_indices) > 0
        else 0.0
    )
    output_metrics["Accel-Right"] = (
        compute_points_acceleration_error(
            [aligned.ra_j3d[ind] for ind in right_seq_indices],
            [aligned.gt_j3d[ind] for ind in right_seq_indices],
            [valid[ind] for ind in right_seq_indices],
            fps=ACCEL_FPS,
            align_root=False,
        )
        if len(right_seq_indices) > 0
        else 0.0
    )

    return output_metrics


def compute_metrics_sequence(
    aligned: AlignedData,
    which_seq: list[int],
    seq_indices: list[ndarray],
    valid: ndarray,
    verbose: bool = True,
) -> dict[str, float]:
    """
    Compute metrics for specific sequences.

    This function calculates static and dynamic metrics for a specified subset
    of sequences, identified by their indices. This is particularly useful for
    evaluating specific subsets like the mixed occlusion subset.

    Note:
        This function only computes overall metrics (not split by left/right
        hand) because AlignedData does not contain `is_right` information.
        Hand-specific metrics require additional hand type information.

    Args:
        aligned: AlignedData containing aligned predictions and ground truth
        which_seq: List of sequence indices to compute metrics for
        seq_indices: List of sequence frame indices of the entire dataset
        valid: [N,] Validity mask
        verbose: Whether to print progress

    Returns:
        Dictionary with static metrics (MPJPE, MPVPE, AUC) and
        dynamic metrics (acceleration error) for the specified sequences.
        All metrics are overall (not split by hand type).
    """
    if verbose:
        print(f"\nComputing metrics for {len(which_seq)} specific sequences...")

    # Convert which_seq to list if it's a numpy array
    which_seq_list = (
        list(which_seq) if not isinstance(which_seq, list) else which_seq
    )

    # Filter sequence indices to only include specified sequences
    filtered_seq_indices = [seq_indices[idx] for idx in which_seq_list]

    # Note: AlignedData does not contain is_right, so we cannot compute
    # hand-specific metrics. We only compute overall metrics.
    overall_mask = valid.astype(bool)

    # =========================================================================
    # Compute Static Metrics
    # =========================================================================
    if verbose:
        print("\n[1/2] Computing static metrics...")

    output_metrics: dict[str, float] = {}

    # Compute MPJPE (Mean Per Joint Position Error) - overall only
    rajpe_per_sample = _compute_l2_distance(
        aligned.ra_j3d, aligned.gt_j3d, desc="Compute RA-MPJPE", verbose=verbose
    )
    pajpe_per_sample = _compute_l2_distance(
        aligned.pa_j3d, aligned.gt_j3d, desc="Compute PA-MPJPE", verbose=verbose
    )

    output_metrics["RA-MPJPE"] = _mean_with_fallback(rajpe_per_sample, overall_mask)
    output_metrics["PA-MPJPE"] = _mean_with_fallback(pajpe_per_sample, overall_mask)

    # Compute MPVPE (Mean Per Vertex Position Error) - overall only
    ravpe_per_sample = _compute_l2_distance(
        aligned.ra_v3d, aligned.gt_v3d, desc="Compute RA-MPVPE", verbose=verbose
    )
    pavpe_per_sample = _compute_l2_distance(
        aligned.pa_v3d, aligned.gt_v3d, desc="Compute PA-MPVPE", verbose=verbose
    )

    output_metrics["RA-MPVPE"] = _mean_with_fallback(ravpe_per_sample, overall_mask)
    output_metrics["PA-MPVPE"] = _mean_with_fallback(pavpe_per_sample, overall_mask)

    # Compute AUC (Area Under Curve for PCK) - overall only
    if verbose:
        print("Computing AUC...")
    auc_specs = [
        (
            "J",
            aligned.ra_j3d,
            aligned.pa_j3d,
            aligned.gt_j3d,
            AUC_UPPER_THRESH_JOINTS,
        ),
        (
            "V",
            aligned.ra_v3d,
            aligned.pa_v3d,
            aligned.gt_v3d,
            AUC_UPPER_THRESH_VERTICES,
        ),
    ]
    for obj_type, ra_pred, pa_pred, gt_data, thresh in auc_specs:
        auc_thresh_str = str(int(thresh))
        for align_type, pred_data in [("RA", ra_pred), ("PA", pa_pred)]:
            metric_key = f"{align_type}-{obj_type}-AUC-{auc_thresh_str}"
            if overall_mask.any():
                output_metrics[metric_key] = compute_points_pck_auc(
                    pred_data,
                    gt_data,
                    overall_mask,
                    threshold_max=thresh,
                    align_root=False,
                )
            else:
                output_metrics[metric_key] = 0.0

    # =========================================================================
    # Compute Dynamic Metrics
    # =========================================================================
    if verbose:
        print("\n[2/2] Computing dynamic metrics...")

    # Compute Acceleration Error - overall only (no hand split)
    if verbose:
        print(
            f"Computing Acceleration Error for {len(filtered_seq_indices)} sequences..."
        )

    output_metrics["Accel"] = compute_points_acceleration_error(
        [aligned.ra_j3d[ind] for ind in filtered_seq_indices],
        [aligned.gt_j3d[ind] for ind in filtered_seq_indices],
        [valid[ind] for ind in filtered_seq_indices],
        fps=ACCEL_FPS,
        align_root=False,
    )

    if verbose:
        print("\nMetrics computation complete!")
        print("\nNote: Hand-specific metrics (Left/Right) are not computed")
        print("      because AlignedData does not contain hand type information.")

    return output_metrics
