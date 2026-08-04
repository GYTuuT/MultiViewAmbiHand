"""OakInk global readers, split indices, and model frame wrapper."""

from .dataset_frame import OakInkFrameDataset
from .dataset_index import OakInkDatasetIndex, normalize_split_protocol
from .dataset_reader_h5 import (
    CAMERA_PAYLOAD_SIZE,
    HAND_PAYLOAD_SIZE,
    OBJ_PAYLOAD_SIZE,
    OakInkCameraGroundTruth,
    OakInkCompactGroundTruthReader,
    OakInkGroundTruth,
    OakInkGroundTruthReader,
    OakInkHandGroundTruth,
    OakInkObjectGroundTruth,
    OakInkObjectModel,
    OakInkPackedGroundTruthReader,
    is_oakink_compact_layout,
    open_oakink_ground_truth_reader,
    pack_oakink_camera_payload,
    pack_oakink_hand_payload,
    pack_oakink_obj_payload,
    unpack_oakink_camera_payload,
    unpack_oakink_hand_payload,
    unpack_oakink_obj_payload,
)
from .frame_ops import (
    compute_joint_validity,
    project_camera_points,
    transform_object_vertices,
)

__all__ = [
    "CAMERA_PAYLOAD_SIZE",
    "HAND_PAYLOAD_SIZE",
    "OBJ_PAYLOAD_SIZE",
    "OakInkFrameDataset",
    "OakInkDatasetIndex",
    "OakInkCameraGroundTruth",
    "OakInkHandGroundTruth",
    "OakInkObjectGroundTruth",
    "OakInkObjectModel",
    "OakInkGroundTruth",
    "OakInkGroundTruthReader",
    "OakInkCompactGroundTruthReader",
    "OakInkPackedGroundTruthReader",
    "is_oakink_compact_layout",
    "open_oakink_ground_truth_reader",
    "normalize_split_protocol",
    "compute_joint_validity",
    "project_camera_points",
    "transform_object_vertices",
    "pack_oakink_camera_payload",
    "unpack_oakink_camera_payload",
    "pack_oakink_hand_payload",
    "unpack_oakink_hand_payload",
    "pack_oakink_obj_payload",
    "unpack_oakink_obj_payload",
]
