"""Independent HO3Dv3-Mv reader, index, frame dataset, and geometry API."""

from .dataset_frame import Ho3dv3MvFrameDataset
from .dataset_index import Ho3dv3MvDatasetIndex
from .dataset_reader_h5 import (
    MANO_POSE_DIM,
    Ho3dv3MvCameraGroundTruth,
    Ho3dv3MvCompactGroundTruthReader,
    Ho3dv3MvGroundTruth,
    Ho3dv3MvGroundTruthReader,
    Ho3dv3MvHandGroundTruth,
    Ho3dv3MvObjectGroundTruth,
    Ho3dv3MvPackedGroundTruthReader,
    Ho3dv3MvYcbModel,
    is_ho3dv3_mv_compact_layout,
    open_ho3dv3_mv_ground_truth_reader,
)
from .frame_ops import (
    compute_joint_validity,
    project_camera_points,
    transform_object_vertices,
)

__all__ = [
    "MANO_POSE_DIM",
    "Ho3dv3MvCameraGroundTruth",
    "Ho3dv3MvCompactGroundTruthReader",
    "Ho3dv3MvDatasetIndex",
    "Ho3dv3MvFrameDataset",
    "Ho3dv3MvGroundTruth",
    "Ho3dv3MvGroundTruthReader",
    "Ho3dv3MvHandGroundTruth",
    "Ho3dv3MvObjectGroundTruth",
    "Ho3dv3MvPackedGroundTruthReader",
    "Ho3dv3MvYcbModel",
    "compute_joint_validity",
    "is_ho3dv3_mv_compact_layout",
    "open_ho3dv3_mv_ground_truth_reader",
    "project_camera_points",
    "transform_object_vertices",
]
