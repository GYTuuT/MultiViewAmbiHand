"""
Math utilities module containing mathematical operations for 3D geometry,
quaternions, rotations, Gaussian operations, and spatial transformations.
"""

# Gaussian operations
# Spatial geometries
from .camera_geometries import (
    OpenCVCameraCalibrator,
    compute_relative_camera_transform,
    estimate_orthogonal_projection_params,
    estimate_perspective_projection_params,
    inverse_perspective_projection,
    perspective_projection,
)
from .gaussian_ops import (
    HighDimGaussianKDE,
    compute_gaussian_kl_divergence,
    compute_multivariate_covariance,
)

# kalman filters
from .position3d_kalman import (
    PositionKalmanFilterBase,
    PositionKalmanFilterKF,
    PositionKalmanFilterRTS,
)

# Quaternion operations
from .quaternion_ops import QuaternionOperations

# Rotation conversions
from .rotation_cvts import (
    RotationCvt,
    quaternion_apply,
    quaternion_invert,
    quaternion_multiply,
    quaternion_raw_multiply,
    random_quaternions,
    random_rotations,
    standardize_quaternion,
)

# Spatial align
from .spatial_alignments import apply_procrustes_alignment

# Triangulation
from .triangulation import triangulate_points_dlt, triangulate_points_ransac_dlt

__all__ = [
    # Gaussian operations
    "compute_multivariate_covariance",
    "compute_gaussian_kl_divergence",
    "HighDimGaussianKDE",
    # Quaternion operations
    "QuaternionOperations",
    # Rotation conversions - PyTorch3D functions
    "random_quaternions",
    "random_rotations",
    "standardize_quaternion",
    "quaternion_raw_multiply",
    "quaternion_multiply",
    "quaternion_invert",
    "quaternion_apply",
    # Rotation conversions - Custom wrapper functions
    "RotationCvt",
    # Spatial geometries
    "perspective_projection",
    "inverse_perspective_projection",
    "apply_procrustes_alignment",
    "OpenCVCameraCalibrator",
    "estimate_perspective_projection_params",
    "estimate_orthogonal_projection_params",
    "compute_relative_camera_transform",
    # Triangulation
    "triangulate_points_dlt",
    "triangulate_points_ransac_dlt",
    # Kalman filters
    "PositionKalmanFilterBase",
    "PositionKalmanFilterKF",
    "PositionKalmanFilterRTS",
]
