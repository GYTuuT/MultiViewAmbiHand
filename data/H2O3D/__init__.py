"""H2O3D ground-truth access layer.

The package splits responsibilities the same way as the other GroundTruth
datasets: a global HDF5 reader with owner-aware payloads, a metadata-only
dataset index, owner-specific frame wrappers, and stateless frame operations.
"""

from .dataset_frame import (
    H2O3DBaseFrameDataset,
    H2O3DEvalFrameDataset,
    H2O3DTrainFrameDataset,
)
from .dataset_index import H2O3DDatasetIndex
from .dataset_reader_h5 import (
    H2O3D_MANO_FINGERTIP_VERTEX_INDICES,
    H2O3DAnnotationSplit,
    H2O3DCameraGroundTruth,
    H2O3DEvaluationGroundTruth,
    H2O3DEvaluationHandGroundTruth,
    H2O3DGroundTruth,
    H2O3DGroundTruthReader,
    H2O3DObjectGroundTruth,
    H2O3DPackedGroundTruthReader,
    H2O3DTrainGroundTruth,
    H2O3DTrainHandGroundTruth,
    open_h2o3d_ground_truth_reader,
    pack_h2o3d_camera_payload,
    pack_h2o3d_eval_hand_payload,
    pack_h2o3d_obj_payload,
    pack_h2o3d_train_hand_payload,
    unpack_h2o3d_camera_payload,
    unpack_h2o3d_eval_hand_payload,
    unpack_h2o3d_obj_payload,
    unpack_h2o3d_train_hand_payload,
)
from .dataset_temporal import H2O3DTrainTemporalChunkDataset
from .frame_ops import (
    compute_joint_validity,
    project_camera_points,
    transform_object_vertices,
)

__all__ = [
    "H2O3D_MANO_FINGERTIP_VERTEX_INDICES",
    "H2O3DAnnotationSplit",
    "H2O3DBaseFrameDataset",
    "H2O3DCameraGroundTruth",
    "H2O3DDatasetIndex",
    "H2O3DEvalFrameDataset",
    "H2O3DEvaluationGroundTruth",
    "H2O3DEvaluationHandGroundTruth",
    "H2O3DGroundTruth",
    "H2O3DGroundTruthReader",
    "H2O3DObjectGroundTruth",
    "H2O3DPackedGroundTruthReader",
    "H2O3DTrainFrameDataset",
    "H2O3DTrainTemporalChunkDataset",
    "H2O3DTrainGroundTruth",
    "H2O3DTrainHandGroundTruth",
    "compute_joint_validity",
    "open_h2o3d_ground_truth_reader",
    "pack_h2o3d_camera_payload",
    "pack_h2o3d_eval_hand_payload",
    "pack_h2o3d_obj_payload",
    "pack_h2o3d_train_hand_payload",
    "project_camera_points",
    "transform_object_vertices",
    "unpack_h2o3d_camera_payload",
    "unpack_h2o3d_eval_hand_payload",
    "unpack_h2o3d_obj_payload",
    "unpack_h2o3d_train_hand_payload",
]
