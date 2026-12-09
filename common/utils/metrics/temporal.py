"""NumPy sequence metrics with valid temporal windows and optional FPS scaling."""

import numpy as np

from .points import (
    _validate_prediction_ground_truth_pair,
    _validate_root_point_index,
    _validate_valid_vector,
)

__all__ = ["compute_points_acceleration_error", "compute_points_jitter"]


def _validate_valid_sequence_list(
    valid: list[np.ndarray] | None, *, expected_num_sequences: int, context: str
) -> list[np.ndarray] | None:
    """Assert optional validity mask list matches expected number of sequences."""
    if valid is None:
        return None

    if len(valid) != expected_num_sequences:
        raise ValueError(
            f"{context}: number of predicted sequences ({expected_num_sequences}) "
            f"must match number of valid masks ({len(valid)})."
        )
    return list(valid)


def compute_points_acceleration_error(
    predictions: list[np.ndarray],
    ground_truth: list[np.ndarray],
    valid: list[np.ndarray] | None = None,
    fps: float | None = None,
    align_root: bool = True,
    root_joint_idx: int = 0,
) -> float:
    """Compute Mean Per Joint Acceleration Error (MPJAE).

    Calculates average acceleration error across all joints and frames using
    second-order finite differences. Supports root-relative evaluation and
    handles invalid frames through validity masks.

    Parameters
    ----------
    predictions : List[np.ndarray]
        List of predicted joint position sequences. Each element shape: (T, J, 3).
    ground_truth : List[np.ndarray]
        List of ground truth joint position sequences. Each element shape: (T, J, 3).
    valid : Optional[List[np.ndarray]], optional
        List of binary validity masks. Each element shape: (T,).
        True indicates a valid frame. Default: None.
    fps : Optional[float], optional
        Frames per second for temporal rescaling. When None, result is per frame squared.
        When provided, must be positive and result is per second squared. Default: None.
    align_root : bool, optional
        Whether to perform root-relative alignment. Default: True.
    root_joint_idx : int, optional
        Index of the root joint for alignment. Default: 0.

    Returns
    -------
    float
        Mean acceleration error across all valid frames and sequences.

    Raises
    ------
    ValueError
        If `fps` is not positive when provided, or if no sequences are provided,
        or if sequence counts do not match between predictions and ground truth.

    References
    ----------
    - https://github.com/mkocabas/VIBE/blob/master/lib/utils/eval_utils.py#L22
    - https://github.com/zc-alexfan/arctic/blob/master/src/utils/eval_modules.py
    """
    # Input validation
    if fps is not None and fps <= 0:
        raise ValueError(f"fps must be positive when provided, got {fps}")

    accel_scale = (fps**2) if fps is not None else 1.0

    num_sequences = len(predictions)
    if num_sequences == 0:
        raise ValueError("No sequences provided for acceleration error computation.")

    if len(ground_truth) != num_sequences:
        raise ValueError(
            "Number of predicted and ground truth sequences must match."
        )

    valid = _validate_valid_sequence_list(
        valid,
        expected_num_sequences=num_sequences,
        context="compute_points_acceleration_error",
    )

    total_error_sum = 0.0
    total_sample_count = 0

    for seq_idx in range(num_sequences):
        pred_seq = predictions[seq_idx]
        gt_seq = ground_truth[seq_idx]
        seq_valid = valid[seq_idx] if valid is not None else None

        pred_seq, gt_seq = _validate_prediction_ground_truth_pair(
            pred_seq,
            gt_seq,
            expected_ndim=3,
            expected_last_dim=3,
            context=f"compute_points_acceleration_error(sequence {seq_idx})",
        )

        # Apply root-relative alignment if requested
        if align_root:
            _validate_root_point_index(
                root_joint_idx=root_joint_idx,
                num_points=pred_seq.shape[1],
                context=f"compute_points_acceleration_error(sequence {seq_idx})",
            )

            pred_seq = pred_seq - pred_seq[:, root_joint_idx : root_joint_idx + 1, :]
            gt_seq = gt_seq - gt_seq[:, root_joint_idx : root_joint_idx + 1, :]

        if pred_seq.shape[0] < 3:
            # Not enough frames to compute acceleration
            continue

        # Compute accelerations using finite differences on the interior frames only
        pred_acc = (pred_seq[2:] - 2 * pred_seq[1:-1] + pred_seq[:-2]) * accel_scale
        gt_acc = (gt_seq[2:] - 2 * gt_seq[1:-1] + gt_seq[:-2]) * accel_scale

        # Compute per-frame, per-joint acceleration errors (shape: [T-2, J])
        frame_acc_errors = np.linalg.norm(pred_acc - gt_acc, axis=-1)

        # Determine which interior frames are valid for acceleration evaluation
        if seq_valid is not None:
            seq_valid_vector = _validate_valid_vector(
                seq_valid,
                expected_length=pred_seq.shape[0],
                context=f"compute_points_acceleration_error(sequence {seq_idx})",
            )
            if seq_valid_vector is None:
                raise RuntimeError(
                    "Internal error: sequence-level `valid` became None after validation."
                )

            bool_mask = seq_valid_vector.astype(bool)
            triplet_valid = (
                np.convolve(
                    bool_mask.astype(np.int64),
                    np.ones(3, dtype=np.int64),
                    mode="valid",
                )
                == 3
            )
        else:
            triplet_valid = np.ones(pred_seq.shape[0] - 2, dtype=bool)

        if not np.any(triplet_valid):
            continue

        valid_errors = frame_acc_errors[triplet_valid]
        total_error_sum += float(np.sum(valid_errors))
        total_sample_count += int(valid_errors.size)

    # Return the average acceleration error across all valid samples
    return (
        float(total_error_sum / total_sample_count)
        if total_sample_count > 0
        else 0.0
    )


def compute_points_jitter(
    predictions: list[np.ndarray],
    valid: list[np.ndarray] | None = None,
    fps: float | None = None,
    align_root: bool = True,
    root_joint_idx: int = 0,
) -> tuple[float | None, int]:
    """Measure motion jitter as the mean joint jerk magnitude.

    Third finite differences measure the trajectory's own smoothness, rather
    than an error against ground truth. Pooling all valid window/joint samples
    gives each observation equal weight regardless of sequence length.

    Parameters
    ----------
    predictions : list of numpy.ndarray
        Uniformly sampled position sequences, each (T, J, 3), in a consistent
        coordinate frame and length unit. Joints include the root when aligned.
        Split identities, sampling gaps and coordinate-frame changes before
        calling; invalid rows must remain on their original timeline.
    valid : list of numpy.ndarray or None
        Per-sequence boolean masks, each (T,). All four frames must be valid
        for a third-difference window to contribute. None admits every frame.
    fps : float or None
        Positive effective sampling rate. None measures length units/frame³;
        otherwise the result is in length units/s³. No length conversion occurs.
    align_root : bool
        Subtract the root position independently in each frame before computing
        jerk. This removes translation, but does not align orientation or scale.
    root_joint_idx : int
        Joint used for root-relative alignment when align_root is True.

    Returns
    -------
    jitter : float or None
        Mean Euclidean norm of the third difference, multiplied by fps³ when
        supplied. None indicates no valid window/joint samples. Differences
        and accumulation use float64; inputs are not modified.
    window_count : int
        Number of admitted four-frame windows, summed across sequences.
        Sequences shorter than four frames contribute no windows.

    References
    ----------
    - https://xinyu-yi.github.io/TransPose/files/TransPose.pdf
    """
    jerk_scale = fps**3 if fps is not None else 1.0
    masks = valid if valid is not None else [None] * len(predictions)
    total_jerk = 0.0
    sample_count = 0
    window_count = 0
    for sequence, mask in zip(predictions, masks, strict=True):
        if len(sequence) < 4:
            continue
        points = np.asarray(sequence, dtype=np.float64)
        if align_root:
            points = points - points[:, root_joint_idx, None, :]
        joint_jerk = np.linalg.norm(
            np.diff(points, n=3, axis=0) * jerk_scale, axis=-1
        )
        if mask is not None:
            admitted = np.asarray(mask, dtype=bool)
            windows = admitted[:-3] & admitted[1:-2] & admitted[2:-1] & admitted[3:]
            joint_jerk = joint_jerk[windows]
        total_jerk += float(joint_jerk.sum())
        sample_count += joint_jerk.size
        window_count += len(joint_jerk)
    return (total_jerk / sample_count if sample_count else None), window_count
