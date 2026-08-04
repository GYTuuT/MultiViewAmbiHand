import os
import sys

sys.path.append(os.getcwd())

import warnings

import cv2
import numpy as np
import torch

__all__ = [
    "perspective_projection",
    "inverse_perspective_projection",
    "compute_relative_camera_transform",
    "OpenCVCameraCalibrator",
    "estimate_perspective_projection_params",
    "estimate_orthogonal_projection_params",
]


Arr = np.ndarray | torch.Tensor


# --------------------------
def _validate_and_broadcast_intrinsics(
    intrinsics: Arr, batch_size: int, is_tensor: bool
) -> Arr:
    """
    Validate and broadcast camera intrinsic matrices to match batch size.

    Args:
        intrinsics: Camera intrinsic matrices. Shape: [3, 3], [1, 3, 3], or [B, 3, 3].
        batch_size: Target batch size.
        is_tensor: Whether inputs are torch.Tensor (True) or np.ndarray (False).

    Returns:
        Broadcasted intrinsic matrices. Shape: [batch_size, 3, 3].

    Raises:
        AssertionError: If intrinsics shape is invalid or batch size mismatch.
    """
    if intrinsics.ndim == 2:
        # Single intrinsic matrix [3, 3], expand to batch dimension
        if intrinsics.shape != (3, 3):
            raise AssertionError(
                f"intrinsics should have shape [3, 3], [1, 3, 3], or [B, 3, 3], got {intrinsics.shape}"
            )
        if is_tensor:
            intrinsics_t = intrinsics  # type: ignore
            return intrinsics_t.unsqueeze(0).expand(batch_size, -1, -1)  # type: ignore
        else:
            return np.tile(intrinsics[None, ...], (batch_size, 1, 1))
    elif intrinsics.ndim == 3:
        if intrinsics.shape[-2:] != (3, 3):
            raise AssertionError(
                f"intrinsics should have shape [3, 3], [1, 3, 3], or [B, 3, 3], got {intrinsics.shape}"
            )
        intrinsics_batch = intrinsics.shape[0]
        if intrinsics_batch != batch_size and intrinsics_batch != 1:
            raise AssertionError(
                f"Batch size mismatch: expected {batch_size} or 1, got {intrinsics_batch}"
            )
        # Broadcast if needed
        if intrinsics_batch == 1 and batch_size > 1:
            if is_tensor:
                intrinsics_t = intrinsics  # type: ignore
                return intrinsics_t.expand(batch_size, -1, -1)  # type: ignore
            else:
                return np.tile(intrinsics, (batch_size, 1, 1))
        return intrinsics
    else:
        raise AssertionError(
            f"intrinsics should have shape [3, 3], [1, 3, 3], or [B, 3, 3], got {intrinsics.shape}"
        )


# --------------------------
def perspective_projection(xyz: Arr, intrinsics: Arr, epsilon: float = 1e-5) -> Arr:
    """
    Compute the 2D projection using 3D coordinates and camera intrinsic matrix.

    This function performs perspective projection: projects 3D points (X, Y, Z) to 2D image
    coordinates (u, v) using the camera intrinsic matrix K:
        [u]     [fx  0  cx]   [X/Z]
        [v] = K [0  fy  cy] * [Y/Z]
        [1]     [0   0   1]   [ 1 ]

    Args:
        xyz: 3D coordinates. Shape: [B, N, 3] where B is batch size, N is number of points.
        intrinsics: Camera intrinsic matrices. Shape: [B, 3, 3] or [3, 3] (broadcastable).
            Each matrix should be of the form:
            [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]
        epsilon: Small value to prevent division by zero. Default: 1e-5.

    Returns:
        Projected 2D coordinates. Shape: [B, N, 2] where the last dimension is [u, v].

    Raises:
        AssertionError: If input shapes are invalid.
        ValueError: If inputs are not of the same type (both numpy or both torch).
    """
    # Type checking
    is_tensor = isinstance(xyz, torch.Tensor)
    if is_tensor:
        if not isinstance(intrinsics, torch.Tensor):
            raise ValueError("Both xyz and intrinsics must be torch.Tensor")
    else:
        if not isinstance(intrinsics, np.ndarray):
            raise ValueError("Both xyz and intrinsics must be np.ndarray")

    # Validate input shapes
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise AssertionError(f"xyz should have shape [B, N, 3], got {xyz.shape}")

    # Validate and broadcast intrinsics to match batch size
    intrinsics = _validate_and_broadcast_intrinsics(
        intrinsics, xyz.shape[0], is_tensor
    )

    # Perspective division: normalize by depth (Z coordinate)
    # Add epsilon to prevent division by zero
    z = xyz[..., 2:3] + epsilon  # [B, N, 1]
    xyz_normalized = xyz / z  # [B, N, 3]

    # Apply intrinsic matrix: uv = K @ xyz_normalized
    # For batch matrix multiplication: [B, N, 3] @ [B, 3, 3]^T -> [B, N, 3]
    if is_tensor:
        # Use @ operator for batch matrix multiplication
        uv = xyz_normalized @ intrinsics.transpose(-1, -2)
    else:
        # For numpy, use einsum for batch matrix multiplication
        intrinsics_T = np.transpose(
            intrinsics, (0, 2, 1)
        )  # [B, 3, 3] -> [B, 3, 3]^T
        uv = np.einsum("bnj,bjk->bnk", xyz_normalized, intrinsics_T)

    # Extract u, v coordinates (first two components)
    return uv[..., :2]


# --------------------------
def inverse_perspective_projection(uv: Arr, depth: Arr, intrinsics: Arr) -> Arr:
    """
    Compute 3D coordinates from 2D image coordinates, depth, and camera intrinsic matrix.

    This function performs inverse perspective projection: reconstructs 3D points from 2D
    image coordinates (u, v) and depth Z using the camera intrinsic matrix K:
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        Z = depth

    Args:
        uv: 2D image coordinates. Shape: [B, N, 2] where B is batch size, N is number of points.
            The last dimension is [u, v].
        depth: Depth values (Z coordinates). Shape: [B, N, 1].
        intrinsics: Camera intrinsic matrices. Shape: [B, 3, 3] or [3, 3] (broadcastable).
            Each matrix should be of the form:
            [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]

    Returns:
        3D coordinates. Shape: [B, N, 3] where the last dimension is [X, Y, Z].

    Raises:
        AssertionError: If input shapes are invalid.
        ValueError: If inputs are not of the same type (both numpy or both torch).
    """
    # Type checking
    is_tensor = isinstance(uv, torch.Tensor)
    if is_tensor:
        if not isinstance(depth, torch.Tensor) or not isinstance(
            intrinsics, torch.Tensor
        ):
            raise ValueError("All inputs must be torch.Tensor")
    else:
        if not isinstance(depth, np.ndarray) or not isinstance(
            intrinsics, np.ndarray
        ):
            raise ValueError("All inputs must be np.ndarray")

    # Validate input shapes - only support batched inputs
    if uv.ndim != 3 or uv.shape[-1] != 2:
        raise AssertionError(f"uv should have shape [B, N, 2], got {uv.shape}")
    batch_size, num_points = uv.shape[:2]

    if depth.ndim != 3 or depth.shape[-1] != 1:
        raise AssertionError(f"depth should have shape [B, N, 1], got {depth.shape}")
    if depth.shape[:2] != (batch_size, num_points):
        raise AssertionError(
            f"Shape mismatch: uv has shape {uv.shape[:2]}, depth has shape {depth.shape[:2]}"
        )

    # Validate and broadcast intrinsics to match batch size
    intrinsics = _validate_and_broadcast_intrinsics(
        intrinsics, batch_size, is_tensor
    )

    # Extract intrinsic parameters
    # fx = intrinsics[:, 0, 0], fy = intrinsics[:, 1, 1]
    # cx = intrinsics[:, 0, 2], cy = intrinsics[:, 1, 2]
    fx = intrinsics[:, 0:1, 0:1]  # [B, 1, 1]
    fy = intrinsics[:, 1:2, 1:2]  # [B, 1, 1]
    cx = intrinsics[:, 0:1, 2:3]  # [B, 1, 1]
    cy = intrinsics[:, 1:2, 2:3]  # [B, 1, 1]

    # Compute 3D coordinates
    # X = (u - cx) * Z / fx
    # Y = (v - cy) * Z / fy
    # Z = depth
    u = uv[..., 0:1]  # [B, N, 1]
    v = uv[..., 1:2]  # [B, N, 1]

    x = (u - cx) * depth / fx  # [B, N, 1]
    y = (v - cy) * depth / fy  # [B, N, 1]
    z = depth  # [B, N, 1]

    # Concatenate to form [X, Y, Z]
    if is_tensor:
        xyz = torch.cat([x, y, z], dim=-1)  # type: ignore  # [B, N, 3]
    else:
        xyz = np.concatenate([x, y, z], axis=-1)  # [B, N, 3]

    return xyz


# --------------------------
def compute_relative_camera_transform(extrinsic_a: Arr, extrinsic_b: Arr) -> Arr:
    """Compute the relative camera transform from camera A to camera B.

    Given two world-to-camera 4×4 extrinsic matrices, compute the homogeneous
    transform that maps points from camera A's coordinate system to camera B's
    coordinate system.

    Derivation::

        x_a = E_a @ x_world
        x_b = E_b @ x_world
        =>  x_b = E_b @ inv(E_a) @ x_a

    Therefore: ``T_{A→B} = E_b @ inv(E_a)``.

    Args:
        extrinsic_a: World-to-camera extrinsic matrix for camera A.
            Shape: (..., 4, 4).
        extrinsic_b: World-to-camera extrinsic matrix for camera B.
            Shape: (..., 4, 4).

    Returns:
        Homogeneous transform from camera A to camera B coordinates.
        Shape: (..., 4, 4). The returned type matches the input type.

    Raises:
        TypeError: If the two inputs are not of the same type (both
            ``torch.Tensor`` or both ``np.ndarray``).
    """
    if type(extrinsic_a) is not type(extrinsic_b):
        raise TypeError(
            f"extrinsic_a and extrinsic_b must have the same type, "
            f"got {type(extrinsic_a)} and {type(extrinsic_b)}."
        )

    if isinstance(extrinsic_a, torch.Tensor):
        return extrinsic_b @ torch.linalg.inv(extrinsic_a)
    return extrinsic_b @ np.linalg.inv(extrinsic_a)


## =============================
class OpenCVCameraCalibrator:
    """
    A tool class for camera calibration using OpenCV.
    Based on 3D-2D point correspondences, it estimates the camera intrinsic matrix K, rotation vector rvec, and translation vector tvec.

    By default, it assumes no camera distortion (zero distortion), and the distortion estimation can be enabled via the consider_distortion parameter.
    """

    CALIBRATION_SUCCESS = 1
    CALIBRATION_FAILED = 0

    def __init__(self, consider_distortion: bool = False):
        """
        Initialize the calibrator.

        Parameters:
        -----------
            consider_distortion : bool, default=False
                Whether to consider camera distortion. False forces zero distortion, True allows estimation of distortion parameters.
        """
        self.default_max_iter = 100
        self.default_convergence_eps = 1e-7
        self.max_focal_length = 100000
        self.max_rms_error = 1000
        self.min_focal_length = 0.1
        self.consider_distortion = consider_distortion

    def perform_calibration(
        self,
        point3d: np.ndarray,
        point2d: np.ndarray,
        max_iter: int | None = None,
        image_size_wh: tuple[int, int] | None = None,
    ) -> tuple[
        np.ndarray | None, np.ndarray | None, np.ndarray | None, float | None, int
    ]:
        """
        Estimate camera projection parameters (intrinsic and extrinsic).

        Parameters:
        -----------
            point3d : np.ndarray
                3D object points. Shape: [N, 3]
            point2d : np.ndarray
                2D image points. Shape: [N, 2]
            max_iter : int, optional
                Maximum optimization iterations. None uses default value 100
            image_size_wh : tuple of int or None, default=None
                Image size (width, height). None infers from point2d coordinates

        Returns:
        --------
            proj_K : np.ndarray or None
                Camera intrinsic matrix. Shape: [3, 3]. None on failure
            rvec : np.ndarray or None
                Rotation vector (Rodrigues format). Shape: [3,]. None on failure
            tvec : np.ndarray or None
                Translation vector. Shape: [3,]. None on failure
            reproj_err : float or None
                RMS reprojection error (pixels). None on failure
            status : int
                Calibration status: 1 for success, 0 for failed

        Raises:
        -------
            ValueError : If input validation fails (empty arrays, shape mismatch, invalid values, etc.)
        """
        # Validate input parameters - raise exceptions for invalid inputs
        if max_iter is None:
            max_iter = self.default_max_iter

        # Check if point arrays are empty
        if point3d.size == 0 or point2d.size == 0:
            raise ValueError("Point arrays are empty")

        # Check if point counts match
        if point3d.shape[0] != point2d.shape[0]:
            raise ValueError(
                f"3D and 2D point counts do not match: {point3d.shape[0]} vs {point2d.shape[0]}"
            )

        # Check if point dimensions are correct
        if point3d.shape[1] != 3 or point2d.shape[1] != 2:
            raise ValueError(
                "Point dimensions error: point3d should be [N, 3], point2d should be [N, 2]"
            )

        # Check if point arrays contain invalid values (NaN or Inf)
        if not (np.isfinite(point3d).all() and np.isfinite(point2d).all()):
            raise ValueError("Point arrays contain NaN or infinite values")

        # Check if point counts are sufficient (at least 4 points)
        num_points = point3d.shape[0]
        if num_points < 4:
            raise ValueError(
                f"Point counts are too few ({num_points}), at least 4 points are required"
            )

        # Infer image size from point2d coordinates
        if image_size_wh is None:
            # Infer image size from point2d coordinates with 10 pixel margin
            img_w = int(np.ceil(np.max(point2d[:, 0]))) + 10
            img_h = int(np.ceil(np.max(point2d[:, 1]))) + 10
            image_size_wh = (img_w, img_h)
        else:
            # Validate provided image size
            if (
                not isinstance(image_size_wh, (tuple, list))
                or len(image_size_wh) != 2
                or not all(isinstance(x, int) and x > 0 for x in image_size_wh)
            ):
                raise ValueError(
                    "image_size_wh must be a tuple of positive integers (width, height)"
                )
            image_size_wh = (int(image_size_wh[0]), int(image_size_wh[1]))

        # Prepare calibration data
        # OpenCV requires list format input for object and image points
        object_points = [point3d.astype(np.float32)]  # 3D points
        image_points = [point2d.astype(np.float32)]  # 2D points

        # Initialize camera parameters
        # Initialize intrinsic matrix: focal length using image diagonal length, principal point at image center
        img_w, img_h = image_size_wh
        diagonal = np.sqrt(img_w**2 + img_h**2)
        fx_init = fy_init = diagonal
        cx_init = (img_w - 1) / 2.0
        cy_init = (img_h - 1) / 2.0

        K_init = np.array(
            [[fx_init, 0, cx_init], [0, fy_init, cy_init], [0, 0, 1]],
            dtype=np.float32,
        )

        # Distortion coefficients (default all zeros, i.e. no distortion)
        dist_coeffs = np.zeros((5, 1), dtype=np.float32)

        # Configure calibration flags: whether to consider distortion
        if self.consider_distortion:
            # Allow estimation of distortion parameters
            flags = cv2.CALIB_USE_INTRINSIC_GUESS
        else:
            # Force zero distortion (fix all distortion parameters)
            flags = (
                cv2.CALIB_USE_INTRINSIC_GUESS
                | cv2.CALIB_FIX_K1
                | cv2.CALIB_FIX_K2
                | cv2.CALIB_FIX_K3
                | cv2.CALIB_ZERO_TANGENT_DIST
            )

        # Set optimization termination criteria: maximum iterations + convergence tolerance
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            max_iter,
            self.default_convergence_eps,
        )

        # Perform calibration
        try:
            ret, K_optimal, dist_coeffs_optimal, rvecs_optimal, tvecs_optimal = (
                cv2.calibrateCamera(
                    object_points,
                    image_points,
                    image_size_wh,
                    K_init,
                    dist_coeffs,
                    flags=flags,
                    criteria=criteria,
                )
            )
        except cv2.error:
            # Calibration failed - return failure status without warning
            return None, None, None, None, self.CALIBRATION_FAILED

        # Validate calibration results - return failure status without warning
        # Check if RMS reprojection error is reasonable
        if not np.isfinite(ret) or ret <= 0 or ret > self.max_rms_error:
            return None, None, None, None, self.CALIBRATION_FAILED

        # Check if intrinsic matrix is valid
        if not np.isfinite(K_optimal).all():
            return None, None, None, None, self.CALIBRATION_FAILED

        # Check if focal lengths are within reasonable range
        fx, fy = K_optimal[0, 0], K_optimal[1, 1]
        if (
            fx <= self.min_focal_length
            or fy <= self.min_focal_length
            or fx > self.max_focal_length
            or fy > self.max_focal_length
        ):
            return None, None, None, None, self.CALIBRATION_FAILED

        # Check if extrinsic parameters (rotation and translation) are valid
        if (
            not rvecs_optimal
            or not tvecs_optimal
            or not np.isfinite(rvecs_optimal[0]).all()
            or not np.isfinite(tvecs_optimal[0]).all()
        ):
            return None, None, None, None, self.CALIBRATION_FAILED

        # Extract and return results
        proj_K = K_optimal.astype(np.float32)
        rvec = rvecs_optimal[0].flatten().astype(np.float32)
        tvec = tvecs_optimal[0].flatten().astype(np.float32)
        reproj_err = float(ret)

        return proj_K, rvec, tvec, reproj_err, self.CALIBRATION_SUCCESS


# --------------------------
def estimate_perspective_projection_params(
    point3d: np.ndarray,
    point2d: np.ndarray,
    max_iter: int = 100,
    image_size_wh: tuple[int, int] | None = None,
) -> tuple[
    np.ndarray | None, np.ndarray | None, np.ndarray | None, float | None, int
]:
    """
    Convenience function that maintains the original API.

    Returns:
    --------
        proj_K, rvec, tvec, reproj_err, status : tuple
            Same as OpenCVCameraCalibrator.perform_calibration()
    """
    calibrator = OpenCVCameraCalibrator()
    return calibrator.perform_calibration(point3d, point2d, max_iter, image_size_wh)


# --------------------------
def estimate_orthogonal_projection_params(
    keypoints_3d: torch.Tensor, keypoints_2d: torch.Tensor, iterations: int = 1
) -> torch.Tensor:
    """
    Estimates weak perspective projection parameters using least squares.

    This function finds the optimal scale (s) and translation (tx, ty)
    that minimize the reprojection error between 3D keypoints and their
    corresponding 2D keypoints. The projection is modeled as:
        u = s * X + tx
        v = s * Y + ty

    The solution is found by solving the overdetermined linear system Ax = b
    using least squares, where x = [s, tx, ty].

    If iterations > 1, it uses Iteratively Reweighted Least Squares (IRLS)
    to improve robustness against outliers.

    Args:
        keypoints_3d (torch.Tensor): A tensor of shape (B, N, 3) containing
            the 3D keypoints (X, Y, Z), where B is the batch size and N is
            the number of keypoints.
        keypoints_2d (torch.Tensor): A tensor of shape (B, N, 2) containing
            the corresponding 2D keypoints (u, v).
        iterations (int, optional): The number of fitting iterations.
            If > 1, uses IRLS. Defaults to 1.

    Returns:
        torch.Tensor: A tensor of shape (B, 3) containing the estimated
            projection parameters [scale, tx, ty] for each item in the batch.

    Raises:
        ValueError: If input tensor shapes are incorrect or batch sizes
            do not match.
    """
    # --- 1. Input Validation ---
    if keypoints_3d.dim() != 3 or keypoints_3d.shape[2] != 3:
        raise ValueError("keypoints_3d must have shape (B, N, 3)")
    if keypoints_2d.dim() != 3 or keypoints_2d.shape[2] != 2:
        raise ValueError("keypoints_2d must have shape (B, N, 2)")
    if (
        keypoints_3d.shape[0] != keypoints_2d.shape[0]
        or keypoints_3d.shape[1] != keypoints_2d.shape[1]
    ):
        raise ValueError("Batch size (B) and number of keypoints (N) must match.")

    batch_size, num_keypoints, _ = keypoints_3d.shape
    device = keypoints_3d.device
    dtype = keypoints_3d.dtype

    # --- 2. Construct the linear system Ax = b ---
    # The system is structured as follows for each item in the batch:
    # [ X_1  1  0 ]   [ s   ]   [ u_1 ]
    # [ Y_1  0  1 ]   [ t_x ] = [ v_1 ]
    # [ X_2  1  0 ]   [ t_y ]   [ u_2 ]
    # [ Y_2  0  1 ]             [ v_2 ]
    # [ ...  .  . ]             [ ... ]

    # Extract X, Y from 3D points and u, v from 2D points
    xy_3d = keypoints_3d[:, :, :2]  # Shape: (B, N, 2)
    uv_2d = keypoints_2d  # Shape: (B, N, 2)

    # Construct matrix A of shape (B, 2*N, 3)
    A = torch.zeros((batch_size, 2 * num_keypoints, 3), device=device, dtype=dtype)
    A[:, ::2, 0] = xy_3d[:, :, 0]  # Set X for u equations
    A[:, 1::2, 0] = xy_3d[:, :, 1]  # Set Y for v equations
    A[:, ::2, 1] = 1.0  # Set 1 for tx in u equations
    A[:, 1::2, 2] = 1.0  # Set 1 for ty in v equations

    # Construct vector b of shape (B, 2*N, 1) by flattening u,v coordinates
    b = uv_2d.reshape(batch_size, 2 * num_keypoints, 1)

    # Initialize weights for IRLS
    # Start with uniform weights (all ones)
    weights = torch.ones(
        (batch_size, 2 * num_keypoints, 1), device=device, dtype=dtype
    )

    # --- 3. Solve the system iteratively ---
    solution = torch.zeros((batch_size, 3), device=device, dtype=dtype)
    for i in range(iterations):
        # Apply weights to the system for weighted least squares
        # The goal is to solve (W*A)x = (W*b) where W is sqrt of weights matrix
        A_w = A * weights
        b_w = b * weights

        # Use torch.linalg.lstsq for a numerically stable solution
        try:
            solution = torch.linalg.lstsq(A_w, b_w).solution
        except RuntimeError as e:
            # Handle cases where the matrix might be singular or linalg failed
            # Return NaNs or raise a more specific error
            warnings.warn(
                f"Linear algebra error during lstsq solve: {e}", UserWarning
            )
            return torch.full(
                (batch_size, 3), float("nan"), device=device, dtype=dtype
            )

        # If it's the last iteration, we don't need to re-calculate weights
        if i == iterations - 1:
            break

        # --- 4. Update weights for the next iteration (IRLS part) ---
        # Get current parameters
        params = solution.squeeze(-1)  # Shape: (B, 3)
        s, tx, ty = params[:, 0:1], params[:, 1:2], params[:, 2:3]

        # Project 3D points using the current parameters
        projected_x = s * keypoints_3d[..., 0] + tx
        projected_y = s * keypoints_3d[..., 1] + ty
        projected_2d = torch.stack([projected_x, projected_y], dim=-1)

        # Calculate reprojection error for each keypoint
        errors = torch.linalg.norm(
            projected_2d - keypoints_2d, dim=-1
        )  # Shape: (B, N)

        # Convert errors to weights for the next iteration using a robust kernel
        # We use a Gaussian-like influence function.
        # sigma is a scale parameter, here we use the median error
        median_error = torch.median(errors, dim=1, keepdim=True).values
        # Add a small epsilon to prevent division by zero if median_error is 0
        sigma = median_error + 1e-6

        # Calculate keypoint weights: points with smaller error get higher weight
        keypoint_weights = torch.exp(-(errors**2) / (2 * sigma**2))  # Shape: (B, N)

        # The weight for each keypoint applies to both its u and v equations
        # So we repeat each weight twice
        weights = keypoint_weights.repeat_interleave(2, dim=1).unsqueeze(
            -1
        )  # Shape: (B, 2*N, 1)

    return solution.squeeze(-1)  # Final shape: (B, 3)
