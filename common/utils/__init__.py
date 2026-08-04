# ----------------------------------------------------
# IO helpers: GIF export, HDF5 store, pickle store
from .io import (
    AtomicH5Writer,
    # HDF5 store
    DatasetCreationOptions,
    H5ReadOnlyStore,
    H5ReadWriteStore,
    # HDF5 dataset reader mixin
    ProcessLocalH5HandleMixin,
    atomic_replace_h5,
    # GIF export
    create_gif_from_images,
    create_h5_file,
    # Pickle store
    dump_pickle,
    load_h5_tree,
    load_mapping,
    load_pickle,
    open_h5_readonly,
    open_h5_readwrite,
    read_h5_tree,
    save_h5_tree,
    write_h5_tree,
)
from .math import (
    HighDimGaussianKDE,
    OpenCVCameraCalibrator,
    PositionKalmanFilterBase,
    PositionKalmanFilterKF,
    PositionKalmanFilterRTS,
    QuaternionOperations,
    RotationCvt,
    apply_procrustes_alignment,
    compute_gaussian_kl_divergence,
    compute_multivariate_covariance,
    compute_relative_camera_transform,
    estimate_orthogonal_projection_params,
    estimate_perspective_projection_params,
    inverse_perspective_projection,
    perspective_projection,
    quaternion_apply,
    quaternion_invert,
    quaternion_multiply,
    quaternion_raw_multiply,
    random_quaternions,
    random_rotations,
    standardize_quaternion,
    triangulate_points_dlt,
    triangulate_points_ransac_dlt,
)

# ----------------------------------------------------
# Performance profiling; Pose estimation metrics
from .metrics import (
    RotationDistance,
    compute_points_acceleration_error,
    compute_points_fscore,
    compute_points_pck_auc,
    compute_procrustes_aligned_euc,
)

# ----------------------------------------------------
# Browser plotting; 3D rendering
from .visualization import (
    Pytorch3DRenderer,
    ViserPlot,
    WebPlot,
    normalize_points_to_ndc,
)

__all__ = [
    # Utils - IO - GIF export
    "create_gif_from_images",
    # Utils - IO - HDF5 store
    "DatasetCreationOptions",
    "AtomicH5Writer",
    "H5ReadWriteStore",
    "H5ReadOnlyStore",
    "create_h5_file",
    "save_h5_tree",
    "load_h5_tree",
    "open_h5_readonly",
    "open_h5_readwrite",
    "read_h5_tree",
    "atomic_replace_h5",
    "write_h5_tree",
    # Utils - IO - HDF5 dataset reader mixin
    "ProcessLocalH5HandleMixin",
    # Utils - IO - Pickle store
    "dump_pickle",
    "load_pickle",
    "load_mapping",
    # Utils - Math - Gaussian operations
    "compute_multivariate_covariance",
    "compute_gaussian_kl_divergence",
    "HighDimGaussianKDE",
    # Utils - Math - Quaternion operations
    "QuaternionOperations",
    # Utils - Math - Rotation conversions - PyTorch3D functions
    "random_quaternions",
    "random_rotations",
    "standardize_quaternion",
    "quaternion_raw_multiply",
    "quaternion_multiply",
    "quaternion_invert",
    "quaternion_apply",
    # Utils - Math - Rotation conversions - Custom wrapper functions
    "RotationCvt",
    # Utils - Math - Spatial geometries
    "OpenCVCameraCalibrator",
    "estimate_orthogonal_projection_params",
    "estimate_perspective_projection_params",
    "compute_relative_camera_transform",
    "apply_procrustes_alignment",
    "perspective_projection",
    "inverse_perspective_projection",
    "triangulate_points_dlt",
    "triangulate_points_ransac_dlt",
    # Utils - Math - Kalman filters
    "PositionKalmanFilterBase",
    "PositionKalmanFilterKF",
    "PositionKalmanFilterRTS",
    # Utils - Metrics - Pose estimation metrics
    "RotationDistance",
    "compute_procrustes_aligned_euc",
    "compute_points_pck_auc",
    "compute_points_acceleration_error",
    "compute_points_fscore",
    # Utils - Visualization - Browser plotting
    "WebPlot",
    "ViserPlot",
    # Utils - Visualization - 3D rendering
    "Pytorch3DRenderer",
    "normalize_points_to_ndc",
]
