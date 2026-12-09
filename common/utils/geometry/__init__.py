"""Shared geometry utilities."""

from .camera_calibration import (
    OpenCVCameraCalibrator,
    estimate_orthogonal_projection_params,
    estimate_perspective_projection_params,
)
from .camera_models import (
    DoubleSphereCamera,
    DoubleSphereCameraNumpy,
    PinholeCamera,
    PinholeCameraNumpy,
    ProjectionModel,
)
from .camera_projection import (
    compute_relative_camera_transform,
    inverse_perspective_projection,
    perspective_projection,
)
from .quaternion_ops import (
    QuaternionOperations,
    quaternion_apply,
    quaternion_invert,
    quaternion_multiply,
    quaternion_raw_multiply,
    standardize_quaternion,
)
from .rotation_conversions import RotationCvt
from .rotation_sampling import (
    random_quaternions,
    random_rotations,
)
from .spatial_alignments import apply_procrustes_alignment
from .triangulation import (
    triangulate_points_dlt,
    triangulate_points_ransac_dlt,
)

__all__ = [
    "PinholeCamera",
    "DoubleSphereCamera",
    "PinholeCameraNumpy",
    "DoubleSphereCameraNumpy",
    "ProjectionModel",
    "OpenCVCameraCalibrator",
    "estimate_orthogonal_projection_params",
    "estimate_perspective_projection_params",
    "compute_relative_camera_transform",
    "inverse_perspective_projection",
    "perspective_projection",
    "QuaternionOperations",
    "quaternion_apply",
    "quaternion_invert",
    "quaternion_multiply",
    "quaternion_raw_multiply",
    "standardize_quaternion",
    "RotationCvt",
    "random_quaternions",
    "random_rotations",
    "apply_procrustes_alignment",
    "triangulate_points_dlt",
    "triangulate_points_ransac_dlt",
]
