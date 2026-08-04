import warnings
from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from ..math.rotation_cvts import axis_angle_to_matrix, axis_angle_to_quaternion


## ====================
class RotationDistance:
    """Compute geodesic distances between 3D rotations in SO(3) space.

    Supports axis-angle, rotation matrix, and quaternion representations.
    The geodesic distance represents the minimum rotation angle in [0, π].

    Attributes
    ----------
    EXPECTED_DATA_FORMAT : dict
        Mapping from rotation type to expected tensor shape.
        Keys: 'aa' (axis-angle), 'rmt' (rotation matrix), 'quat' (quaternion).
    input_type : str
        Selected input rotation representation type.
    aa_2_quat : Callable
        Converter from axis-angle to quaternion.
    aa_2_rmt : Callable
        Converter from axis-angle to rotation matrix.
    """

    EXPECTED_DATA_FORMAT = {
        "aa": (None, 3),  # Axis-angle rotation vectors, shape (..., 3)
        "rmt": (None, 3, 3),  # Rotation matrices, shape (..., 3, 3)
        "quat": (None, 4),  # Quaternions, shape (..., 4)
    }

    def __init__(
        self,
        input_type: str = "aa",
        aa_2_quat: Callable = axis_angle_to_quaternion,
        aa_2_rmt: Callable = axis_angle_to_matrix,
    ) -> None:
        """Initialize rotation distance calculator.

        Parameters
        ----------
        input_type : str, optional
            Input rotation representation type. Must be one of {'aa', 'rmt', 'quat'}.
            Default: 'aa'.
        aa_2_quat : Callable, optional
            Function to convert axis-angle to quaternion. Default: axis_angle_to_quaternion.
        aa_2_rmt : Callable, optional
            Function to convert axis-angle to rotation matrix. Default: axis_angle_to_matrix.

        Raises
        ------
        ValueError
            If `input_type` is not one of the supported types.
        """
        if input_type not in self.EXPECTED_DATA_FORMAT:
            raise ValueError(
                f"input_type must be one of {list(self.EXPECTED_DATA_FORMAT.keys())}"
            )

        self.input_type = input_type
        self.aa_2_quat = aa_2_quat
        self.aa_2_rmt = aa_2_rmt

    def __call__(self, r1: Tensor, r2: Tensor, **kwargs) -> Tensor:
        """Compute angular distance between two rotations.

        This is a shorthand for calling `forward()` directly.

        Parameters
        ----------
        r1 : Tensor
            First rotation. Shape depends on `input_type`:
            - 'aa': (..., 3)
            - 'rmt': (..., 3, 3)
            - 'quat': (..., 4)
        r2 : Tensor
            Second rotation. Must have the same shape as `r1`.
        **kwargs
            Additional arguments passed to the underlying distance method.

        Returns
        -------
        Tensor
            Angular distance in radians, range [0, π]. Shape: (...).

        Raises
        ------
        ValueError
            If `r1` and `r2` have mismatched shapes.
        """
        return self.forward(r1, r2, **kwargs)

    def _check_rotations_shape(self, rotation_type: str, rotations: Tensor) -> None:
        """Assert rotation tensor matches expected shape for its type."""
        if rotation_type not in self.EXPECTED_DATA_FORMAT:
            raise ValueError(f"Unsupported rotation type: {rotation_type}")

        if rotation_type == "aa":
            if not (rotations.ndim >= 2 and rotations.shape[-1] == 3):
                raise ValueError(
                    f"Expected shape (..., 3) for axis-angle, got {rotations.shape}"
                )
        elif rotation_type == "rmt":
            if not (rotations.ndim >= 3 and rotations.shape[-2:] == (3, 3)):
                raise ValueError(
                    f"Expected shape (..., 3, 3) for rotation matrix, got {rotations.shape}"
                )
        elif rotation_type == "quat":
            if not (rotations.ndim >= 2 and rotations.shape[-1] == 4):
                raise ValueError(
                    f"Expected shape (..., 4) for quaternion, got {rotations.shape}"
                )

    def forward(self, r1: Tensor, r2: Tensor, **kwargs) -> Tensor:
        """Dispatch to the appropriate distance computation method.

        Parameters
        ----------
        r1 : Tensor
            First rotation. Shape depends on `input_type`.
        r2 : Tensor
            Second rotation. Must match shape of `r1`.
        **kwargs
            Additional arguments passed to the distance method.

        Returns
        -------
        Tensor
            Angular distance in radians, range [0, π]. Shape: (...).

        Raises
        ------
        ValueError
            If `input_type` is not one of the supported types.
        """
        distance_func = {
            "aa": self.axis_angle_distance,
            "rmt": self.rotation_matrix_distance,
            "quat": self.quaternion_distance,
        }

        if self.input_type not in distance_func:
            raise ValueError(f"Unsupported input type: {self.input_type}")

        return distance_func[self.input_type](r1, r2, **kwargs)

    def axis_angle_distance(
        self, r1: Tensor, r2: Tensor, dist_method: str = "quat", **kwargs
    ) -> Tensor:
        """Compute geodesic distance between axis-angle rotation vectors.

        Converts axis-angle vectors to quaternions or rotation matrices,
        then computes the angular distance.

        Parameters
        ----------
        r1 : Tensor
            First axis-angle rotation vector. Shape: (..., 3).
        r2 : Tensor
            Second axis-angle rotation vector. Shape: (..., 3).
        dist_method : str, optional
            Computation method. Must be 'quat' (quaternion) or 'rmt' (rotation matrix).
            Default: 'quat'.
        **kwargs
            Additional arguments passed to the underlying distance method.

        Returns
        -------
        Tensor
            Angular distance in radians, range [0, π]. Shape: (...).

        Raises
        ------
        ValueError
            If `r1` and `r2` have mismatched shapes, or if `dist_method` is unsupported.
        """
        self._check_rotations_shape("aa", r1)
        self._check_rotations_shape("aa", r2)

        if r1.shape != r2.shape:
            raise ValueError(f"Shape mismatch: {r1.shape} != {r2.shape}")

        if dist_method == "quat":
            r1_quat = self.aa_2_quat(r1)
            r2_quat = self.aa_2_quat(r2)
            return self.quaternion_distance(r1_quat, r2_quat)
        elif dist_method == "rmt":
            r1_rmt = self.aa_2_rmt(r1)
            r2_rmt = self.aa_2_rmt(r2)
            return self.rotation_matrix_distance(r1_rmt, r2_rmt)
        else:
            raise ValueError(
                f"Unsupported distance method: {dist_method}, must be 'quat' or 'rmt'"
            )

    def quaternion_distance(
        self,
        r1: Tensor,
        r2: Tensor,
        normalize: bool = True,
        eps: float = 1e-6,
        **kwargs,
    ) -> Tensor:
        """Compute geodesic distance between quaternion representations.

        Uses the formula: distance = 2 * arccos(|q1 · q2|).

        Parameters
        ----------
        r1 : Tensor
            First quaternion. Shape: (..., 4).
        r2 : Tensor
            Second quaternion. Shape: (..., 4).
        normalize : bool, optional
            Whether to normalize input quaternions to unit length. Default: True.
        eps : float, optional
            Numerical stability epsilon for arccos domain clamping. Default: 1e-6.
        **kwargs
            Ignored. Present for API consistency.

        Returns
        -------
        Tensor
            Angular distance in radians, range [0, π]. Shape: (...).

        Raises
        ------
        ValueError
            If `r1` and `r2` have mismatched shapes.

        Notes
        -----
        The eps parameter is crucial for gradient-based optimization as arccos
        has infinite derivative at domain boundaries ±1.
        """
        if eps <= 1e-8:
            warnings.warn(
                "Using a very small epsilon value can lead to numerical instability. "
                "Consider using a larger value like 1e-6 or 1e-5."
            )

        self._check_rotations_shape("quat", r1)
        self._check_rotations_shape("quat", r2)

        if r1.shape != r2.shape:
            raise ValueError(f"Shape mismatch: {r1.shape} != {r2.shape}")

        if normalize:
            r1 = r1 / torch.norm(r1, dim=-1, keepdim=True)
            r2 = r2 / torch.norm(r2, dim=-1, keepdim=True)

        dot = torch.sum(r1 * r2, dim=-1)
        abs_dot = torch.abs(dot)
        clipped_dot = torch.clamp(abs_dot, min=0.0 + eps, max=1.0 - eps)
        distance = 2.0 * torch.acos(clipped_dot)

        return distance

    def rotation_matrix_distance(
        self, r1: Tensor, r2: Tensor, eps: float = 1e-6, **kwargs
    ) -> Tensor:
        """Compute geodesic distance between rotation matrix representations.

        Uses the formula: theta = arccos((trace(R1 @ R2^T) - 1) / 2).

        Parameters
        ----------
        r1 : Tensor
            First rotation matrix. Shape: (..., 3, 3).
        r2 : Tensor
            Second rotation matrix. Shape: (..., 3, 3).
        eps : float, optional
            Numerical stability epsilon for arccos domain clamping. Default: 1e-6.
        **kwargs
            Ignored. Present for API consistency.

        Returns
        -------
        Tensor
            Angular distance in radians, range [0, π]. Shape: (...).

        Raises
        ------
        ValueError
            If `r1` and `r2` have mismatched shapes.
        """
        if eps <= 1e-8:
            warnings.warn(
                "Using a very small epsilon value can lead to numerical instability. "
                "Consider using a larger value like 1e-6 or 1e-5."
            )

        self._check_rotations_shape("rmt", r1)
        self._check_rotations_shape("rmt", r2)

        if r1.shape != r2.shape:
            raise ValueError(f"Shape mismatch: {r1.shape} != {r2.shape}")

        R_relative = torch.matmul(r1, torch.transpose(r2, -2, -1))
        trace = torch.diagonal(R_relative, dim1=-2, dim2=-1).sum(-1)
        argument = (trace - 1.0) / 2.0
        argument = torch.clamp(argument, min=-1.0 + eps, max=1.0 - eps)
        distance = torch.acos(argument)

        return distance


def _validate_prediction_ground_truth_pair(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    *,
    expected_ndim: int = 3,
    expected_last_dim: int = 3,
    dtype: np.dtype | type | None = None,
    require_non_empty_batch: bool = False,
    require_non_empty_points: bool = False,
    context: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Assert prediction and ground truth arrays have compatible shapes and types."""
    prefix = f"{context}: " if context else ""

    if dtype is not None:
        predictions_np = np.asarray(predictions, dtype=dtype)
        ground_truth_np = np.asarray(ground_truth, dtype=dtype)
    else:
        predictions_np = np.asarray(predictions)
        ground_truth_np = np.asarray(ground_truth)

    if (
        predictions_np.ndim != expected_ndim
        or predictions_np.shape[-1] != expected_last_dim
    ):
        raise ValueError(
            f"{prefix}`predictions` must have shape (..., {expected_last_dim}) with ndim={expected_ndim}, "
            f"but got {predictions_np.shape}."
        )
    if (
        ground_truth_np.ndim != expected_ndim
        or ground_truth_np.shape[-1] != expected_last_dim
    ):
        raise ValueError(
            f"{prefix}`ground_truth` must have shape (..., {expected_last_dim}) with ndim={expected_ndim}, "
            f"but got {ground_truth_np.shape}."
        )
    if predictions_np.shape != ground_truth_np.shape:
        raise ValueError(
            f"{prefix}`predictions` and `ground_truth` must have identical shapes, "
            f"but got {predictions_np.shape} and {ground_truth_np.shape}."
        )

    if require_non_empty_batch and predictions_np.shape[0] == 0:
        raise ValueError(
            f"{prefix}`predictions` and `ground_truth` must contain at least one sample."
        )
    if require_non_empty_points and predictions_np.shape[1] == 0:
        raise ValueError(
            f"{prefix}`predictions` and `ground_truth` must contain at least one point."
        )

    return predictions_np, ground_truth_np


def _validate_root_point_index(
    root_joint_idx: int, num_points: int, context: str
) -> None:
    """Assert root joint index is within valid range."""
    if root_joint_idx < 0 or root_joint_idx >= num_points:
        raise ValueError(
            f"{context}: root_joint_idx {root_joint_idx} out of range for {num_points} points"
        )


def _validate_valid_vector(
    valid: np.ndarray | None, *, expected_length: int, context: str
) -> np.ndarray | None:
    """Assert optional validity mask is 1D and matches expected length."""
    if valid is None:
        return None

    valid_np = np.asarray(valid)
    if valid_np.ndim != 1:
        raise ValueError(
            f"{context}: `valid` must be a 1D mask, but got {valid_np.shape}."
        )
    if len(valid_np) != expected_length:
        raise ValueError(
            f"{context}: `valid` length ({len(valid_np)}) != number of samples ({expected_length})."
        )
    return valid_np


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


def compute_procrustes_aligned_euc(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    valid: np.ndarray | None = None,
    return_aligned: bool | None = False,
) -> tuple[np.ndarray, float]:
    """Compute Procrustes-aligned Mean Per Joint Position Error (PA-MPJPE).

    Computes pose error after rigid alignment (scale, rotation, and translation),
    often referred to as "Protocol #2" in pose estimation literature.

    Parameters
    ----------
    predictions : np.ndarray
        Predicted joint positions. Shape: (B, N, 3).
    ground_truth : np.ndarray
        Ground truth joint positions. Shape: (B, N, 3).
    valid : Optional[np.ndarray], optional
        Validity mask for batch elements. Shape: (B,). Values > 0 indicate valid samples.
        Default: None.
    return_aligned : Optional[bool], optional
        Whether to return the aligned predictions. Default: False.

    Returns
    -------
    Tuple[np.ndarray, float]
        - Aligned predictions if `return_aligned` is True, otherwise an empty array.
          Shape: (B, N, 3).
        - PA-MPJPE scalar value.

    Raises
    ------
    ValueError
        If input shapes are invalid or mismatched between predictions and ground truth.

    Notes
    -----
    Uses SVD-based Procrustes analysis. Handles improper rotations (reflections)
    by ensuring det(R) = 1.
    """
    predictions, ground_truth = _validate_prediction_ground_truth_pair(
        predictions,
        ground_truth,
        expected_ndim=3,
        expected_last_dim=3,
        context="compute_procrustes_aligned_euc",
    )
    valid = _validate_valid_vector(
        valid,
        expected_length=len(predictions),
        context="compute_procrustes_aligned_euc",
    )

    try:
        # Calculate centroids
        muX = np.mean(ground_truth, axis=1, keepdims=True)
        muY = np.mean(predictions, axis=1, keepdims=True)

        # Center the point clouds
        X0 = ground_truth - muX
        Y0 = predictions - muY

        # Normalize point clouds
        normX = np.sqrt(np.sum(X0**2, axis=(1, 2), keepdims=True))
        normY = np.sqrt(np.sum(Y0**2, axis=(1, 2), keepdims=True))

        # Prevent division by zero
        eps = np.finfo(float).eps
        normX = np.maximum(normX, eps)
        normY = np.maximum(normY, eps)

        X0 /= normX
        Y0 /= normY

        # Calculate cross-covariance matrix
        H = np.matmul(X0.transpose(0, 2, 1), Y0)

        # Singular Value Decomposition
        U, s, Vt = np.linalg.svd(H)
        V = Vt.transpose(0, 2, 1)

        # Handle improper rotations (reflections) by ensuring det(R) = 1
        sign_detR = np.sign(
            np.expand_dims(np.linalg.det(np.matmul(V, U.transpose(0, 2, 1))), axis=1)
        )
        V[:, :, -1] *= sign_detR
        s[:, -1] *= sign_detR.flatten()

        # Calculate rotation matrix
        R = np.matmul(V, U.transpose(0, 2, 1))

        # Calculate scale factor
        tr = np.expand_dims(np.sum(s, axis=1, keepdims=True), axis=2)
        a = tr * normX / normY

        # Calculate translation vector
        t = muX - a * np.matmul(muY, R)

        # Apply rigid transformation to predicted points
        predicted_aligned = a * np.matmul(predictions, R) + t

        # Calculate per-point Euclidean error
        error = np.linalg.norm(
            predicted_aligned - ground_truth, axis=len(ground_truth.shape) - 1
        )

        # Calculate mean error based on valid mask if provided
        if valid is not None:
            valid_samples = valid > 0
            if np.sum(valid_samples) > 0:
                pampjpe = np.mean(error[valid_samples])
            else:
                pampjpe = 0.0  # No valid samples
        else:
            pampjpe = np.mean(error)

    except np.linalg.LinAlgError as e:
        # Handle SVD convergence issues
        print(f"Warning: SVD computation failed: {e}")
        pampjpe = np.nan
        predicted_aligned = predictions.copy()

    # Return results
    if return_aligned:
        return predicted_aligned, pampjpe
    else:
        return np.empty_like(predictions), pampjpe


def compute_points_pck_auc(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    valid: np.ndarray | None = None,
    threshold_min: float = 0.0,
    threshold_max: float = 50.0,
    num_thresholds: int = 100,
    align_root: bool = True,
    root_joint_idx: int = 0,
) -> float:
    """Compute Area Under Curve (AUC) for joint position accuracy evaluation.

    Calculates AUC based on Percentage of Correct Keypoints (PCK) across multiple
    error thresholds. Supports both absolute and root-relative evaluation.

    Parameters
    ----------
    predictions : np.ndarray
        Predicted joint positions. Shape: (N, J, 3).
    ground_truth : np.ndarray
        Ground truth joint positions. Shape: (N, J, 3).
    valid : Optional[np.ndarray], optional
        Binary mask for valid samples. Shape: (N,). Default: None.
    threshold_min : float, optional
        Minimum error threshold in millimeters. Default: 0.0.
    threshold_max : float, optional
        Maximum error threshold in millimeters. Default: 50.0.
    num_thresholds : int, optional
        Number of threshold steps for AUC calculation. Default: 100.
    align_root : bool, optional
        Whether to perform root-relative alignment. Default: True.
    root_joint_idx : int, optional
        Index of the root joint for alignment. Default: 0.

    Returns
    -------
    float
        Normalized AUC score in range [0, 1].

    Raises
    ------
    ValueError
        If input shapes are invalid, or if `threshold_min` >= `threshold_max`.

    References
    ----------
    https://github.com/shreyashampali/ho3d/blob/master/utils/eval_util.py
    """
    predictions, ground_truth = _validate_prediction_ground_truth_pair(
        predictions,
        ground_truth,
        expected_ndim=3,
        expected_last_dim=3,
        context="compute_points_pck_auc",
    )

    if threshold_min >= threshold_max:
        raise ValueError(
            f"Invalid threshold range: min ({threshold_min}) >= max ({threshold_max})"
        )

    valid = _validate_valid_vector(
        valid, expected_length=len(predictions), context="compute_points_pck_auc"
    )

    if align_root:
        _validate_root_point_index(
            root_joint_idx=root_joint_idx,
            num_points=predictions.shape[1],
            context="compute_points_pck_auc",
        )

    # Generate threshold array for AUC computation
    thresholds = np.linspace(
        threshold_min, threshold_max, num_thresholds, retstep=False
    )

    # Process validity mask
    if valid is not None:
        valid_samples = valid > 0
        if not np.any(valid_samples):
            return 0.0
    else:
        valid_samples = np.ones(len(predictions), dtype=bool)

    # Filter valid samples
    valid_preds = predictions[valid_samples]
    valid_gts = ground_truth[valid_samples]

    if len(valid_preds) == 0:
        return 0.0

    num_valid_samples = len(valid_preds)
    num_points = predictions.shape[1]

    # Root-relative alignment (optional)
    if align_root:
        # Subtract root joint position from all joints
        # Broadcasting: [N_valid, J, 3] - [N_valid, 1, 3] = [N_valid, J, 3]
        aligned_preds = (
            valid_preds - valid_preds[:, root_joint_idx : root_joint_idx + 1, :]
        )
        aligned_gts = (
            valid_gts - valid_gts[:, root_joint_idx : root_joint_idx + 1, :]
        )
    else:
        aligned_preds = valid_preds
        aligned_gts = valid_gts

    # Compute per-joint Euclidean errors for all samples
    # Shape: [N_valid, J, 3] -> [N_valid, J]
    joint_errors = np.sqrt(np.sum((aligned_preds - aligned_gts) ** 2, axis=-1))

    # Per-threshold PCK computation (avoids [N_valid, J, num_thresholds]
    # broadcast which would consume ~778x more memory for vertices)
    total_correct_per_threshold = np.empty(num_thresholds, dtype=np.int64)
    for t_idx in range(num_thresholds):
        total_correct_per_threshold[t_idx] = np.count_nonzero(
            joint_errors <= thresholds[t_idx]
        )

    # Compute PCK curve: percentage of correct keypoints at each threshold
    pck_curve = total_correct_per_threshold / (num_points * num_valid_samples)

    # Calculate AUC using trapezoidal integration
    auc_raw = np.trapezoid(pck_curve, thresholds)

    # Normalize AUC to [0, 1] range
    auc_normalized = auc_raw / (threshold_max - threshold_min)

    return float(auc_normalized)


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


def compute_points_fscore(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    valid: np.ndarray | None = None,
    threshold: float = 0.01,
    batch_size: int | None = None,
    verbose: bool = False,
) -> tuple[float, float, float]:
    """Compute nearest-neighbor F-score for batched 3D joint predictions.

    This implementation follows the F-score logic embedded in `temp.py`: it measures
    the nearest predicted joint for every ground-truth joint and the nearest ground-truth
    joint for every predicted joint, then combines precision and recall with their
    harmonic mean.

    Parameters
    ----------
    predictions : np.ndarray
        Predicted 3D joints. Shape: (N, J, 3). Must have the same shape as `ground_truth`.
    ground_truth : np.ndarray
        Ground-truth 3D joints. Shape: (N, J, 3). Must have the same shape as `predictions`.
    threshold : float, optional
        Distance threshold in the same coordinate unit as the inputs. Must be a
        non-negative Python `float`. Default: 0.01.
    batch_size : Optional[int], optional
        Number of samples processed per chunk along the batch dimension. When `None`, all
        samples are processed in a single chunk. Must be a positive Python `int` when
        provided. Default: None.
    valid : Optional[np.ndarray], optional
        Binary validity mask with shape `(N,)`. Samples with `valid <= 0` are excluded
        from precision/recall/F-score computation. Default: None.

    Returns
    -------
    Tuple[float, float, float]
        Batch-mean `(fscore, precision, recall)` values.

    Raises
    ------
    TypeError
        If `threshold` is not a Python `float`, or if `batch_size` is not `None` and is
        not a Python `int`.
    ValueError
        If `predictions` or `ground_truth` do not have shape `(N, J, 3)`, if their
        shapes do not match, if no sample or joint is provided, if `threshold` is
        negative, or if `batch_size` is not positive.

    Notes
    -----
    The legacy snippet in `temp.py` swapped the variable names of precision and recall.
    This function preserves the same F-score values while returning precision and recall
    with their standard definitions.
    """
    predictions, ground_truth = _validate_prediction_ground_truth_pair(
        predictions,
        ground_truth,
        expected_ndim=3,
        expected_last_dim=3,
        dtype=np.float32,
        require_non_empty_batch=True,
        require_non_empty_points=True,
        context="compute_points_fscore",
    )

    valid = _validate_valid_vector(
        valid, expected_length=predictions.shape[0], context="compute_points_fscore"
    )

    if valid is not None:
        valid_samples = valid > 0
        if not np.any(valid_samples):
            return 0.0, 0.0, 0.0
        predictions = predictions[valid_samples]
        ground_truth = ground_truth[valid_samples]

    num_samples = predictions.shape[0]
    if batch_size is None:
        effective_batch_size = num_samples
    else:
        if type(batch_size) is not int:
            raise TypeError(
                f"`batch_size` must be an int or None, but got {type(batch_size).__name__}."
            )
        if batch_size <= 0:
            raise ValueError(f"`batch_size` must be positive, but got {batch_size}.")
        effective_batch_size = batch_size

    if type(threshold) is not float:
        raise TypeError(
            f"`threshold` must be a float, but got {type(threshold).__name__}."
        )
    if threshold < 0.0:
        raise ValueError(f"`threshold` must be non-negative, but got {threshold}.")

    fscore_sum = 0.0
    precision_sum = 0.0
    recall_sum = 0.0

    for batch_start in tqdm(
        range(0, num_samples, effective_batch_size), disable=not verbose, ascii=True
    ):
        batch_end = min(batch_start + effective_batch_size, num_samples)
        pred_batch = predictions[batch_start:batch_end]
        gt_batch = ground_truth[batch_start:batch_end]

        pairwise_distances = np.linalg.norm(
            gt_batch[:, :, np.newaxis, :] - pred_batch[:, np.newaxis, :, :], axis=-1
        )
        # Shape: (B, J_gt, J_pred) -> (B, J_gt)
        gt_to_pred_min = np.min(pairwise_distances, axis=2)
        # Shape: (B, J_gt, J_pred) -> (B, J_pred)
        pred_to_gt_min = np.min(pairwise_distances, axis=1)

        recall_batch = np.mean(gt_to_pred_min < threshold, axis=1)
        precision_batch = np.mean(pred_to_gt_min < threshold, axis=1)

        denominator = precision_batch + recall_batch
        with np.errstate(divide="ignore", invalid="ignore"):
            fscore_batch = np.where(
                denominator > 0.0,
                2.0 * precision_batch * recall_batch / denominator,
                0.0,
            )

        fscore_sum += float(fscore_batch.sum())
        precision_sum += float(precision_batch.sum())
        recall_sum += float(recall_batch.sum())

    return (
        fscore_sum / num_samples,
        precision_sum / num_samples,
        recall_sum / num_samples,
    )
