"""Read global H2O3D ground truth and source RGB images.

The readers expose the global row order stored by ``metadata/frame_names``.
Each frame's annotation payload lives in a group whose full path is the frame
key, i.e. the frame image's path relative to the dataset root. Split
membership, subset views, sequence grouping, augmentation, and hypothesis
sampling belong to the index and frame-wrapper layers.

Official-train frames carry complete named two-hand MANO annotations; official
evaluation frames carry only the published per-hand root position and bounding
box. The owner is derived from the first frame-key component.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
from numpy import ndarray
from numpy.typing import NDArray

from common.utils.io import open_h5_readonly, read_image_rgb
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin

from .._base.joint_supervision import complete_hand_annotation_valid

NUM_JOINTS = 21
MANO_POSE_DIM = 16
MANO_SHAPE_DIM = 10
NUM_OBJECT_CORNERS = 8

#: H2O3D fingertip vertices in natural thumb-to-pinky order. The official
#: ground truth attaches tip joints at these MANO vertices, which differ from
#: both the ``manopth`` and ``smplx`` fingertip conventions.
H2O3D_MANO_FINGERTIP_VERTEX_INDICES = (744, 333, 444, 555, 672)

CAMERA_INTRINSICS_SIZE = 3 * 3
CAMERA_TO_WORLD_SIZE = 4 * 4
CAMERA_PAYLOAD_SIZE = CAMERA_INTRINSICS_SIZE + CAMERA_TO_WORLD_SIZE
OBJ_INDEX_SIZE = 1
OBJ_TRANSFORM_SIZE = 4 * 4
OBJ_CORNERS3D_SIZE = NUM_OBJECT_CORNERS * 3
OBJ_PAYLOAD_SIZE = OBJ_INDEX_SIZE + OBJ_TRANSFORM_SIZE + 2 * OBJ_CORNERS3D_SIZE
TRAIN_HAND_IS_RIGHT_SIZE = 1
TRAIN_HAND_JOINT3D_SIZE = NUM_JOINTS * 3
TRAIN_HAND_JOINT_VALID_SIZE = NUM_JOINTS
TRAIN_HAND_MANO_POSE_SIZE = MANO_POSE_DIM * 3
TRAIN_HAND_POSE_VALID_SIZE = MANO_POSE_DIM * 3
TRAIN_HAND_MANO_SHAPE_SIZE = MANO_SHAPE_DIM
TRAIN_HAND_MANO_TRANS_SIZE = 3
TRAIN_HAND_PAYLOAD_SIZE = (
    TRAIN_HAND_IS_RIGHT_SIZE
    + TRAIN_HAND_JOINT3D_SIZE
    + TRAIN_HAND_JOINT_VALID_SIZE
    + TRAIN_HAND_MANO_POSE_SIZE
    + TRAIN_HAND_POSE_VALID_SIZE
    + TRAIN_HAND_MANO_SHAPE_SIZE
    + TRAIN_HAND_MANO_TRANS_SIZE
)
EVAL_HAND_IS_RIGHT_SIZE = 1
EVAL_HAND_JOINT3D_SIZE = 3
EVAL_HAND_BBOX_SIZE = 4
EVAL_HAND_PAYLOAD_SIZE = (
    EVAL_HAND_IS_RIGHT_SIZE + EVAL_HAND_JOINT3D_SIZE + EVAL_HAND_BBOX_SIZE
)

H2O3DAnnotationSplit = Literal["train", "evaluation"]


class H2O3DCameraGroundTruth(TypedDict):
    """Frame-local OpenCV camera annotations."""

    intrinsics: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


class H2O3DTrainHandGroundTruth(TypedDict):
    """Official-train native named-hand annotations."""

    is_right: bool
    joint3d: NDArray[np.float32]
    joint_valid: NDArray[np.bool_]
    mano_pose: NDArray[np.float32]
    pose_valid: NDArray[np.bool_]
    mano_shape: NDArray[np.float32]
    mano_trans: NDArray[np.float32]


class H2O3DEvaluationHandGroundTruth(TypedDict):
    """Official-evaluation native named-hand annotations."""

    is_right: bool
    joint3d: NDArray[np.float32]
    bbox: NDArray[np.float32]


class H2O3DObjectGroundTruth(TypedDict):
    """Frame-local object identity and pose facts."""

    object_index: int
    object_id: str
    transform: NDArray[np.float32]
    corners3d: NDArray[np.float32]
    corners3d_rest: NDArray[np.float32]


class H2O3DTrainGroundTruth(TypedDict):
    """Storage-layout-independent official-train frame ground truth."""

    annotation_split: Literal["train"]
    camera: H2O3DCameraGroundTruth
    hand_left: H2O3DTrainHandGroundTruth
    hand_right: H2O3DTrainHandGroundTruth
    obj: H2O3DObjectGroundTruth


class H2O3DEvaluationGroundTruth(TypedDict):
    """Storage-layout-independent official-evaluation frame ground truth."""

    annotation_split: Literal["evaluation"]
    camera: H2O3DCameraGroundTruth
    hand_left: H2O3DEvaluationHandGroundTruth
    hand_right: H2O3DEvaluationHandGroundTruth
    obj: H2O3DObjectGroundTruth


H2O3DGroundTruth = H2O3DTrainGroundTruth | H2O3DEvaluationGroundTruth

__all__ = [
    "H2O3D_MANO_FINGERTIP_VERTEX_INDICES",
    "H2O3DAnnotationSplit",
    "H2O3DCameraGroundTruth",
    "H2O3DTrainHandGroundTruth",
    "H2O3DEvaluationHandGroundTruth",
    "H2O3DObjectGroundTruth",
    "H2O3DTrainGroundTruth",
    "H2O3DEvaluationGroundTruth",
    "H2O3DGroundTruth",
    "H2O3DGroundTruthReader",
    "H2O3DPackedGroundTruthReader",
    "open_h2o3d_ground_truth_reader",
    "pack_h2o3d_camera_payload",
    "unpack_h2o3d_camera_payload",
    "pack_h2o3d_train_hand_payload",
    "unpack_h2o3d_train_hand_payload",
    "pack_h2o3d_eval_hand_payload",
    "unpack_h2o3d_eval_hand_payload",
    "pack_h2o3d_obj_payload",
    "unpack_h2o3d_obj_payload",
]


class H2O3DGroundTruthReader(ProcessLocalH5HandleMixin, ABC):
    """Read one complete H2O3D GroundTruth HDF5 by global row index.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact packed GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        H2O3D root containing paths from ``metadata/frame_names``.

    Attributes
    ----------
    frame_names : tuple[str, ...]
        Global frame keys aligned with ``annotation_idx``.
    object_names : tuple[str, ...]
        Stable object-name table indexed by ``object_index``.

    Notes
    -----
    ``annotation_idx`` is independent of official split or subset membership.
    Train and evaluation rows return owner-specific hand payloads; evaluation
    rows never expose MANO or full-joint fields. Per-frame HDF5 handles are
    opened lazily and remain process-local.
    """

    def __init__(
        self, annotation_h5_path: str | Path, dataset_root: str | Path
    ) -> None:
        annotation_path = Path(annotation_h5_path)
        if not annotation_path.is_file():
            raise FileNotFoundError(
                f"Missing H2O3D GroundTruth HDF5: {annotation_path}"
            )

        with open_h5_readonly(annotation_path) as store:
            frame_names = _str_tuple(store.read("metadata/frame_names", asstr=True))
            object_names = _str_tuple(
                store.read("metadata/object_names", asstr=True)
            )

        self.dataset_root = Path(dataset_root)
        self.frame_names = frame_names
        self.object_names = object_names
        super().__init__(annotation_path)

    def __len__(self) -> int:
        """Return the number of global annotation rows."""
        return len(self.frame_names)

    def frame_name(self, annotation_idx: int) -> str:
        """Return the frame key for one global annotation row."""
        if annotation_idx < 0 or annotation_idx >= len(self):
            raise IndexError(
                f"annotation_idx {annotation_idx} out of range [0, {len(self)})"
            )
        return self.frame_names[annotation_idx]

    def frame_owner(self, annotation_idx: int) -> H2O3DAnnotationSplit:
        """Return the official annotation owner for one global row."""
        return _frame_owner(self.frame_name(annotation_idx))

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve the source RGB path for one global annotation row."""
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read one source image as RGB uint8 HWC data."""
        return read_image_rgb(self.get_image_path(annotation_idx))

    def read_ground_truth(self, annotation_idx: int) -> H2O3DGroundTruth:
        """Read normalized owner-aware native ground truth."""
        frame_name = self.frame_name(annotation_idx)
        return self._read_ground_truth(frame_name, _frame_owner(frame_name))

    @abstractmethod
    def read_train_hand_validity(
        self, annotation_idx: int, hand_type: Literal["left", "right"]
    ) -> bool:
        """Read one official-train hand's complete-pose eligibility.

        Both its 21 joint flags and 48 pose flags must be valid. Only the
        selected hand is decoded; images, camera, object and the other hand
        are not read. ``annotation_idx`` addresses an official-train global
        row, as established by the train frame index.
        """

    def read_all_train_hand_validity(
        self, hand_type: Literal["left", "right"]
    ) -> NDArray[np.bool_]:
        """Read one hand's complete-pose eligibility for every global row.

        The vector aligns with ``frame_names`` in one read of the derived
        ``derived/hand_{hand_type}_validity`` dataset; evaluation rows are
        false. Train rows agree with :meth:`read_train_hand_validity`.
        """
        return np.asarray(
            self.h5_handle.read(f"derived/hand_{hand_type}_validity"), dtype=np.bool_
        )

    @abstractmethod
    def _read_ground_truth(
        self, frame_name: str, owner: H2O3DAnnotationSplit
    ) -> H2O3DGroundTruth:
        """Read and normalize one layout-specific frame payload."""


class H2O3DPackedGroundTruthReader(H2O3DGroundTruthReader):
    """Read and decode the vector-packed H2O3D GroundTruth layout."""

    def read_train_hand_validity(
        self, annotation_idx: int, hand_type: Literal["left", "right"]
    ) -> bool:
        path = f"{self.frame_name(annotation_idx)}/hand_{hand_type}"
        hand = unpack_h2o3d_train_hand_payload(self.h5_handle.read(path))
        return complete_hand_annotation_valid(
            hand["joint_valid"], hand["pose_valid"]
        )

    def _read_ground_truth(
        self, frame_name: str, owner: H2O3DAnnotationSplit
    ) -> H2O3DGroundTruth:
        if frame_name not in self.h5_handle:
            raise FileNotFoundError(f"Frame group {frame_name!r} is missing")
        camera = unpack_h2o3d_camera_payload(
            np.asarray(self.h5_handle.read(f"{frame_name}/camera"), dtype=np.float32)
        )
        obj = unpack_h2o3d_obj_payload(
            np.asarray(self.h5_handle.read(f"{frame_name}/obj"), dtype=np.float32)
        )
        native: dict[str, Any] = {"camera": camera, "obj": obj}
        for hand_name in ("hand_left", "hand_right"):
            hand_payload = np.asarray(
                self.h5_handle.read(f"{frame_name}/{hand_name}"), dtype=np.float32
            )
            if owner == "train":
                native[hand_name] = unpack_h2o3d_train_hand_payload(hand_payload)
            else:
                native[hand_name] = unpack_h2o3d_eval_hand_payload(hand_payload)
        return _normalize_ground_truth(native, owner, self.object_names)


def open_h2o3d_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> H2O3DGroundTruthReader:
    """Open the concrete reader matching the physical frame payload."""
    annotation_path = Path(annotation_h5_path)
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing H2O3D GroundTruth HDF5: {annotation_path}")
    with open_h5_readonly(annotation_path) as store:
        frame_names = _str_tuple(store.read("metadata/frame_names", asstr=True))
        store.get_dataset(f"{frame_names[0]}/camera")

    return H2O3DPackedGroundTruthReader(annotation_path, dataset_root)


def _normalize_ground_truth(
    native: dict[str, Any],
    owner: H2O3DAnnotationSplit,
    object_names: tuple[str, ...],
) -> H2O3DGroundTruth:
    camera = _normalize_camera_ground_truth(native["camera"])
    obj = _normalize_object_ground_truth(native["obj"], object_names)
    if owner == "train":
        return {
            "annotation_split": "train",
            "camera": camera,
            "hand_left": _normalize_train_hand_ground_truth(
                native["hand_left"], field_name="hand_left"
            ),
            "hand_right": _normalize_train_hand_ground_truth(
                native["hand_right"], field_name="hand_right"
            ),
            "obj": obj,
        }
    return {
        "annotation_split": "evaluation",
        "camera": camera,
        "hand_left": _normalize_evaluation_hand_ground_truth(
            native["hand_left"], field_name="hand_left"
        ),
        "hand_right": _normalize_evaluation_hand_ground_truth(
            native["hand_right"], field_name="hand_right"
        ),
        "obj": obj,
    }


def _normalize_camera_ground_truth(camera: dict[str, Any]) -> H2O3DCameraGroundTruth:
    return {
        "intrinsics": _normalize_float_array(
            camera["intrinsics"],
            field_name="camera/intrinsics",
            allowed_shapes=((3, 3),),
        ),
        "camera_to_world": _normalize_float_array(
            camera["camera_to_world"],
            field_name="camera/camera_to_world",
            allowed_shapes=((4, 4),),
        ),
    }


def _normalize_train_hand_ground_truth(
    hand: dict[str, Any], *, field_name: str
) -> H2O3DTrainHandGroundTruth:
    return {
        "is_right": _normalize_binary_scalar(
            hand["is_right"], field_name=f"{field_name}/is_right"
        ),
        "joint3d": _normalize_float_array(
            hand["joint3d"],
            field_name=f"{field_name}/joint3d",
            allowed_shapes=((NUM_JOINTS, 3),),
        ),
        "joint_valid": _normalize_binary_array(
            hand["joint_valid"],
            field_name=f"{field_name}/joint_valid",
            allowed_shapes=((NUM_JOINTS,),),
        ),
        "mano_pose": _normalize_float_array(
            hand["mano_pose"],
            field_name=f"{field_name}/mano_pose",
            allowed_shapes=((MANO_POSE_DIM * 3,),),
        ),
        "pose_valid": _normalize_binary_array(
            hand["pose_valid"],
            field_name=f"{field_name}/pose_valid",
            allowed_shapes=((MANO_POSE_DIM * 3,),),
        ),
        "mano_shape": _normalize_float_array(
            hand["mano_shape"],
            field_name=f"{field_name}/mano_shape",
            allowed_shapes=((MANO_SHAPE_DIM,),),
        ),
        "mano_trans": _normalize_float_array(
            hand["mano_trans"],
            field_name=f"{field_name}/mano_trans",
            allowed_shapes=((3,),),
        ),
    }


def _normalize_evaluation_hand_ground_truth(
    hand: dict[str, Any], *, field_name: str
) -> H2O3DEvaluationHandGroundTruth:
    return {
        "is_right": _normalize_binary_scalar(
            hand["is_right"], field_name=f"{field_name}/is_right"
        ),
        "joint3d": _normalize_float_array(
            hand["joint3d"],
            field_name=f"{field_name}/joint3d",
            allowed_shapes=((1, 3),),
        ),
        "bbox": _normalize_float_array(
            hand["bbox"], field_name=f"{field_name}/bbox", allowed_shapes=((4,),)
        ),
    }


def _normalize_object_ground_truth(
    obj: dict[str, Any], object_names: tuple[str, ...]
) -> H2O3DObjectGroundTruth:
    object_index = _normalize_nonnegative_integer_scalar(
        obj["object_index"], field_name="obj/object_index"
    )
    if object_index >= len(object_names):
        raise ValueError(
            f"obj/object_index {object_index} exceeds metadata/object_names"
        )
    return {
        "object_index": object_index,
        "object_id": object_names[object_index],
        "transform": _normalize_float_array(
            obj["transform"], field_name="obj/transform", allowed_shapes=((4, 4),)
        ),
        "corners3d": _normalize_float_array(
            obj["corners3d"],
            field_name="obj/corners3d",
            allowed_shapes=((NUM_OBJECT_CORNERS, 3),),
        ),
        "corners3d_rest": _normalize_float_array(
            obj["corners3d_rest"],
            field_name="obj/corners3d_rest",
            allowed_shapes=((NUM_OBJECT_CORNERS, 3),),
        ),
    }


def _normalize_float_array(
    value: Any, *, field_name: str, allowed_shapes: tuple[tuple[int, ...], ...]
) -> NDArray[np.float32]:
    raw = np.asarray(value)
    if raw.shape not in allowed_shapes:
        raise ValueError(
            f"{field_name} must have shape {allowed_shapes}, got {raw.shape}"
        )
    if not np.issubdtype(raw.dtype, np.number) or np.issubdtype(
        raw.dtype, np.complexfloating
    ):
        raise ValueError(f"{field_name} must contain real numeric values")
    normalized = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError(f"{field_name} must contain only finite values")
    return normalized.copy()


def _normalize_binary_scalar(value: Any, *, field_name: str) -> bool:
    normalized = _normalize_binary_array(
        value, field_name=field_name, allowed_shapes=((),)
    )
    return bool(normalized.item())


def _normalize_binary_array(
    value: Any, *, field_name: str, allowed_shapes: tuple[tuple[int, ...], ...]
) -> NDArray[np.bool_]:
    raw = np.asarray(value)
    if raw.shape not in allowed_shapes:
        raise ValueError(
            f"{field_name} must have shape {allowed_shapes}, got {raw.shape}"
        )
    if np.issubdtype(raw.dtype, np.bool_):
        normalized = raw.astype(np.bool_, copy=True)
    else:
        if not np.issubdtype(raw.dtype, np.number) or np.issubdtype(
            raw.dtype, np.complexfloating
        ):
            raise ValueError(f"{field_name} must contain boolean or numeric values")
        if not np.isfinite(raw).all() or not np.isin(raw, (0, 1)).all():
            raise ValueError(f"{field_name} must contain only binary values")
        normalized = raw.astype(np.bool_, copy=True)
    return normalized


def _normalize_packed_float_payload(
    payload: Any, *, field_name: str, expected_size: int
) -> NDArray[np.float32]:
    raw = np.asarray(payload)
    if raw.ndim != 1:
        raise ValueError(f"{field_name} must be one-dimensional, got {raw.shape}")
    if len(raw) != expected_size:
        raise ValueError(
            f"{field_name} must contain exactly {expected_size} values, "
            f"got {len(raw)}"
        )
    if not np.issubdtype(raw.dtype, np.number) or np.issubdtype(
        raw.dtype, np.complexfloating
    ):
        raise ValueError(f"{field_name} must contain real numeric values")
    normalized = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError(f"{field_name} must contain only finite values")
    return normalized.copy()


def _normalize_nonnegative_integer_scalar(value: Any, *, field_name: str) -> int:
    raw = np.asarray(value)
    if raw.shape != ():
        raise ValueError(f"{field_name} must be scalar, got {raw.shape}")
    if (
        np.issubdtype(raw.dtype, np.bool_)
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        raise ValueError(f"{field_name} must be a real integer")
    scalar = raw.item()
    if not np.isfinite(scalar) or scalar != np.rint(scalar) or scalar < 0:
        raise ValueError(f"{field_name} must be a finite non-negative integer")
    return int(scalar)


def _frame_owner(frame_name: str) -> H2O3DAnnotationSplit:
    owner = frame_name.split("/", 1)[0]
    if owner == "train" or owner == "evaluation":
        return owner
    raise ValueError(f"Unknown H2O3D frame owner in {frame_name!r}")


def _str_tuple(values: Any) -> tuple[str, ...]:
    array = np.asarray(values)
    if array.ndim == 0:
        return (_as_str(array.item()),)
    return tuple(_as_str(value) for value in array.reshape(-1).tolist())


def _as_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def pack_h2o3d_camera_payload(camera: dict[str, Any]) -> ndarray:
    """Pack finite frame-local camera fields into exactly 25 values.

    Raises
    ------
    ValueError
        If a field has the wrong shape or contains non-finite values.
    """
    normalized = _normalize_camera_ground_truth(camera)
    parts = [
        normalized["intrinsics"].reshape(-1),
        normalized["camera_to_world"].reshape(-1),
    ]
    return np.concatenate(parts).astype(np.float32, copy=False)


def unpack_h2o3d_camera_payload(payload: ndarray) -> dict[str, ndarray]:
    """Unpack an exact, finite 25-value frame-local camera payload.

    Raises
    ------
    ValueError
        If the payload is not one-dimensional, has the wrong length, or
        contains non-finite values.
    """
    payload = _normalize_packed_float_payload(
        payload, field_name="packed camera", expected_size=CAMERA_PAYLOAD_SIZE
    )
    offset = CAMERA_INTRINSICS_SIZE
    return {
        "intrinsics": payload[:offset].reshape(3, 3).copy(),
        "camera_to_world": payload[offset : offset + CAMERA_TO_WORLD_SIZE]
        .reshape(4, 4)
        .copy(),
    }


def pack_h2o3d_train_hand_payload(hand: dict[str, Any]) -> ndarray:
    """Pack one valid native official-train hand payload into 194 values.

    Bools are stored as 0.0/1.0 and restored to bool on unpack.

    Raises
    ------
    ValueError
        If a field violates its shape, binary, or finite-value contract.
    """
    normalized = _normalize_train_hand_ground_truth(
        hand, field_name="packed source train hand"
    )
    parts = [
        np.asarray([normalized["is_right"]], dtype=np.float32),
        normalized["joint3d"].reshape(-1),
        normalized["joint_valid"].astype(np.float32),
        normalized["mano_pose"].reshape(-1),
        normalized["pose_valid"].astype(np.float32),
        normalized["mano_shape"].reshape(-1),
        normalized["mano_trans"].reshape(-1),
    ]
    return np.concatenate(parts).astype(np.float32, copy=False)


def unpack_h2o3d_train_hand_payload(payload: ndarray) -> dict[str, Any]:
    """Unpack an exact, finite official-train hand payload.

    Raises
    ------
    ValueError
        If the payload has the wrong length, contains non-finite values, or
        encodes a non-binary hand side.
    """
    payload = _normalize_packed_float_payload(
        payload,
        field_name="packed train hand",
        expected_size=TRAIN_HAND_PAYLOAD_SIZE,
    )
    offset = 0
    is_right = _normalize_binary_scalar(
        payload[offset], field_name="packed train hand/is_right"
    )
    offset += TRAIN_HAND_IS_RIGHT_SIZE
    joint3d = (
        payload[offset : offset + TRAIN_HAND_JOINT3D_SIZE]
        .reshape(NUM_JOINTS, 3)
        .copy()
    )
    offset += TRAIN_HAND_JOINT3D_SIZE
    joint_valid = _normalize_binary_array(
        payload[offset : offset + TRAIN_HAND_JOINT_VALID_SIZE],
        field_name="packed train hand/joint_valid",
        allowed_shapes=((TRAIN_HAND_JOINT_VALID_SIZE,),),
    )
    offset += TRAIN_HAND_JOINT_VALID_SIZE
    mano_pose = payload[offset : offset + TRAIN_HAND_MANO_POSE_SIZE].copy()
    offset += TRAIN_HAND_MANO_POSE_SIZE
    pose_valid = _normalize_binary_array(
        payload[offset : offset + TRAIN_HAND_POSE_VALID_SIZE],
        field_name="packed train hand/pose_valid",
        allowed_shapes=((TRAIN_HAND_POSE_VALID_SIZE,),),
    )
    offset += TRAIN_HAND_POSE_VALID_SIZE
    mano_shape = payload[offset : offset + TRAIN_HAND_MANO_SHAPE_SIZE].copy()
    offset += TRAIN_HAND_MANO_SHAPE_SIZE
    mano_trans = payload[offset:].copy()
    return {
        "is_right": is_right,
        "joint3d": joint3d,
        "joint_valid": joint_valid,
        "mano_pose": mano_pose,
        "pose_valid": pose_valid,
        "mano_shape": mano_shape,
        "mano_trans": mano_trans,
    }


def pack_h2o3d_eval_hand_payload(hand: dict[str, Any]) -> ndarray:
    """Pack one valid official-evaluation hand payload into 8 values.

    Raises
    ------
    ValueError
        If a field violates its shape, binary, or finite-value contract.
    """
    normalized = _normalize_evaluation_hand_ground_truth(
        hand, field_name="packed source evaluation hand"
    )
    parts = [
        np.asarray([normalized["is_right"]], dtype=np.float32),
        normalized["joint3d"].reshape(-1),
        normalized["bbox"].reshape(-1),
    ]
    return np.concatenate(parts).astype(np.float32, copy=False)


def unpack_h2o3d_eval_hand_payload(payload: ndarray) -> dict[str, Any]:
    """Unpack an exact, finite official-evaluation hand payload.

    Raises
    ------
    ValueError
        If the payload has the wrong length, contains non-finite values, or
        encodes a non-binary hand side.
    """
    payload = _normalize_packed_float_payload(
        payload,
        field_name="packed evaluation hand",
        expected_size=EVAL_HAND_PAYLOAD_SIZE,
    )
    offset = 0
    is_right = _normalize_binary_scalar(
        payload[offset], field_name="packed evaluation hand/is_right"
    )
    offset += EVAL_HAND_IS_RIGHT_SIZE
    joint3d = payload[offset : offset + EVAL_HAND_JOINT3D_SIZE].reshape(1, 3).copy()
    offset += EVAL_HAND_JOINT3D_SIZE
    bbox = payload[offset:].copy()
    return {"is_right": is_right, "joint3d": joint3d, "bbox": bbox}


def pack_h2o3d_obj_payload(obj: dict[str, Any]) -> ndarray:
    """Pack the frame object identity and pose facts into exactly 65 values.

    ``object_index`` is stored as its float value and restored to int on
    unpack.

    Raises
    ------
    ValueError
        If a field has the wrong shape or contains non-finite values.
    """
    object_index = _normalize_nonnegative_integer_scalar(
        obj["object_index"], field_name="obj/object_index"
    )
    corners3d = _normalize_float_array(
        obj["corners3d"],
        field_name="obj/corners3d",
        allowed_shapes=((NUM_OBJECT_CORNERS, 3),),
    )
    corners3d_rest = _normalize_float_array(
        obj["corners3d_rest"],
        field_name="obj/corners3d_rest",
        allowed_shapes=((NUM_OBJECT_CORNERS, 3),),
    )
    transform = _normalize_float_array(
        obj["transform"], field_name="obj/transform", allowed_shapes=((4, 4),)
    )
    parts = [
        np.asarray([object_index], dtype=np.float32),
        transform.reshape(-1),
        corners3d.reshape(-1),
        corners3d_rest.reshape(-1),
    ]
    return np.concatenate(parts).astype(np.float32, copy=False)


def unpack_h2o3d_obj_payload(payload: ndarray) -> dict[str, Any]:
    """Unpack an exact, finite 65-value frame object payload.

    Raises
    ------
    ValueError
        If the payload has the wrong length or contains non-finite values.
    """
    payload = _normalize_packed_float_payload(
        payload, field_name="packed object", expected_size=OBJ_PAYLOAD_SIZE
    )
    offset = 0
    object_index = _normalize_nonnegative_integer_scalar(
        payload[offset], field_name="packed object/object_index"
    )
    offset += OBJ_INDEX_SIZE
    transform = payload[offset : offset + OBJ_TRANSFORM_SIZE].reshape(4, 4).copy()
    offset += OBJ_TRANSFORM_SIZE
    corners3d = (
        payload[offset : offset + OBJ_CORNERS3D_SIZE]
        .reshape(NUM_OBJECT_CORNERS, 3)
        .copy()
    )
    offset += OBJ_CORNERS3D_SIZE
    corners3d_rest = (
        payload[offset : offset + OBJ_CORNERS3D_SIZE]
        .reshape(NUM_OBJECT_CORNERS, 3)
        .copy()
    )
    return {
        "object_index": object_index,
        "transform": transform,
        "corners3d": corners3d,
        "corners3d_rest": corners3d_rest,
    }
