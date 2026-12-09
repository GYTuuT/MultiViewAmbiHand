"""Public HOT3D GroundTruth, index, frame, and geometry interfaces."""

from .dataset_frame import HOT3DFrameDataset
from .dataset_index import HOT3DDatasetIndex
from .dataset_reader_h5 import (
    CAMERA_PAYLOAD_SIZE,
    FISHEYE624_PARAM_SIZE,
    HAND_PAYLOAD_SIZE,
    MANO_POSE_DIM,
    HOT3DCameraGroundTruth,
    HOT3DCropCameraGroundTruth,
    HOT3DGroundTruth,
    HOT3DGroundTruthReader,
    HOT3DHandGroundTruth,
    HOT3DPackedGroundTruthReader,
    open_hot3d_ground_truth_reader,
    pack_hot3d_camera_payload,
    pack_hot3d_hand_payload,
    unpack_hot3d_camera_payload,
    unpack_hot3d_hand_payload,
)
from .dataset_temporal import HOT3DTemporalChunkDataset
from .frame_ops import (
    build_fisheye624_crop_map,
    compute_joint_validity,
    crop_camera_intrinsics,
    fisheye624_project_points,
)

__all__ = [
    "CAMERA_PAYLOAD_SIZE",
    "FISHEYE624_PARAM_SIZE",
    "HAND_PAYLOAD_SIZE",
    "MANO_POSE_DIM",
    "HOT3DCameraGroundTruth",
    "HOT3DCropCameraGroundTruth",
    "HOT3DDatasetIndex",
    "HOT3DFrameDataset",
    "HOT3DGroundTruth",
    "HOT3DGroundTruthReader",
    "HOT3DHandGroundTruth",
    "HOT3DPackedGroundTruthReader",
    "HOT3DTemporalChunkDataset",
    "build_fisheye624_crop_map",
    "compute_joint_validity",
    "crop_camera_intrinsics",
    "fisheye624_project_points",
    "open_hot3d_ground_truth_reader",
    "pack_hot3d_camera_payload",
    "pack_hot3d_hand_payload",
    "unpack_hot3d_camera_payload",
    "unpack_hot3d_hand_payload",
]
