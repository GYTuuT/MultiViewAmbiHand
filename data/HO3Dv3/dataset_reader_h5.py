"""Read global HO3Dv3 ground truth and source RGB images.

The readers expose the global row order stored by ``metadata/frame_names``.
Split membership, subset views, sequence grouping, augmentation, and hypothesis
sampling belong to the index and frame-wrapper layers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal, TypedDict

import cv2
import numpy as np
from numpy import ndarray
from numpy.typing import NDArray

from common.utils.io import H5ReadOnlyStore, open_h5_readonly, read_h5_tree
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin

CAMERA_INTRINSICS_SIZE = 3 * 3
CAMERA_TO_WORLD_SIZE = 4 * 4
CAMERA_PAYLOAD_SIZE = CAMERA_INTRINSICS_SIZE + CAMERA_TO_WORLD_SIZE
TRAIN_HAND_MANO_POSE_SIZE = 16 * 3
TRAIN_HAND_MANO_SHAPE_SIZE = 10
TRAIN_HAND_MANO_TRANS_SIZE = 3
TRAIN_HAND_JOINT3D_SIZE = 21 * 3
TRAIN_HAND_PAYLOAD_SIZE = (
    1
    + TRAIN_HAND_MANO_POSE_SIZE
    + TRAIN_HAND_MANO_SHAPE_SIZE
    + TRAIN_HAND_MANO_TRANS_SIZE
    + TRAIN_HAND_JOINT3D_SIZE
)
EVAL_HAND_JOINT3D_SIZE = 21 * 3
EVAL_HAND_VERT3D_SIZE = 778 * 3
EVAL_HAND_PAYLOAD_SIZE = 1 + EVAL_HAND_JOINT3D_SIZE + EVAL_HAND_VERT3D_SIZE
AMBIHAND_JVIS_SIZE = 5 * 4
AMBIHAND_FINGER_COUNT_SIZE = 5
OBJ_TRANSFORM_SIZE = 4 * 4

NUM_JOINTS = 21
NUM_FINGERS = 5
JOINTS_PER_FINGER = 4
MANO_POSE_DIM = 16
MANO_SHAPE_DIM = 10
NUM_VERTS = 778

Ho3dv3AnnotationSplit = Literal["train", "evaluation"]


class Ho3dv3CameraGroundTruth(TypedDict):
    """Frame-local OpenCV camera annotations."""

    intrinsics: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


class Ho3dv3TrainHandGroundTruth(TypedDict):
    """Official-train native hand annotations."""

    is_right: bool
    mano_pose: NDArray[np.float32]
    mano_shape: NDArray[np.float32]
    mano_trans: NDArray[np.float32]
    joint3d: NDArray[np.float32]


class Ho3dv3EvaluationHandGroundTruth(TypedDict):
    """Official-evaluation native hand annotations."""

    is_right: bool
    joint3d: NDArray[np.float32]
    vert3d: NDArray[np.float32]


class Ho3dv3ObjectGroundTruth(TypedDict):
    """Frame-local YCB identities and object-to-camera transforms."""

    ycb_ids: NDArray[np.int32]
    transforms: NDArray[np.float32]


class Ho3dv3YcbModel(TypedDict):
    """Canonical object-local YCB mesh."""

    name: str
    verts: NDArray[np.float32]
    faces: NDArray[np.int32]


class Ho3dv3TrainGroundTruth(TypedDict):
    """Storage-layout-independent native official-train ground truth."""

    annotation_split: Literal["train"]
    camera: Ho3dv3CameraGroundTruth
    hand: Ho3dv3TrainHandGroundTruth
    obj: Ho3dv3ObjectGroundTruth


class Ho3dv3EvaluationGroundTruth(TypedDict):
    """Storage-layout-independent official-evaluation frame ground truth."""

    annotation_split: Literal["evaluation"]
    camera: Ho3dv3CameraGroundTruth
    hand: Ho3dv3EvaluationHandGroundTruth
    obj: Ho3dv3ObjectGroundTruth


Ho3dv3GroundTruth = Ho3dv3TrainGroundTruth | Ho3dv3EvaluationGroundTruth

__all__ = [
    "MANO_POSE_DIM",
    "Ho3dv3AnnotationSplit",
    "Ho3dv3CameraGroundTruth",
    "Ho3dv3TrainHandGroundTruth",
    "Ho3dv3EvaluationHandGroundTruth",
    "Ho3dv3ObjectGroundTruth",
    "Ho3dv3YcbModel",
    "Ho3dv3TrainGroundTruth",
    "Ho3dv3EvaluationGroundTruth",
    "Ho3dv3GroundTruth",
    "Ho3dv3GroundTruthReader",
    "Ho3dv3CompactGroundTruthReader",
    "Ho3dv3PackedGroundTruthReader",
    "is_ho3dv3_compact_layout",
    "open_ho3dv3_ground_truth_reader",
    "pack_ho3dv3_camera_payload",
    "unpack_ho3dv3_camera_payload",
    "pack_ho3dv3_train_hand_payload",
    "unpack_ho3dv3_train_hand_payload",
    "pack_ho3dv3_eval_hand_payload",
    "unpack_ho3dv3_eval_hand_payload",
    "pack_ho3dv3_ambihand_payload",
    "pack_ho3dv3_obj_payload",
    "unpack_ho3dv3_obj_payload",
]


class Ho3dv3GroundTruthReader(ProcessLocalH5HandleMixin, ABC):
    """Read one complete HO3Dv3 GroundTruth HDF5 by global row index.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact compact or packed GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        HO3Dv3 root containing paths from ``metadata/frame_names``.

    Attributes
    ----------
    frame_names : tuple[str, ...]
        Global frame keys aligned with ``annotation_idx``.

    Notes
    -----
    ``annotation_idx`` is independent of official split or subset membership.
    Native ground truth, train-only AmbiHand fields, and RGB are separate reads.
    Per-frame HDF5 handles are opened lazily and remain process-local.
    """

    def __init__(
        self, annotation_h5_path: str | Path, dataset_root: str | Path
    ) -> None:
        annotation_path = Path(annotation_h5_path)
        if not annotation_path.is_file():
            raise FileNotFoundError(
                f"Missing HO3Dv3 GroundTruth HDF5: {annotation_path}"
            )

        with open_h5_readonly(annotation_path) as store:
            frame_names = _str_tuple(store.read("metadata/frame_names", asstr=True))

        self.dataset_root = Path(dataset_root)
        self.frame_names = frame_names
        self._ycb_model_cache: dict[int, Ho3dv3YcbModel] = {}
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

    def frame_owner(self, annotation_idx: int) -> Ho3dv3AnnotationSplit:
        """Return the official annotation owner for one global row."""
        return _frame_owner(self.frame_name(annotation_idx))

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve the source RGB path for one global annotation row."""
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read one source image as RGB uint8 HWC data."""
        image_path = self.get_image_path(annotation_idx)
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read HO3Dv3 image: {image_path}")
        return np.asarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)

    def read_ground_truth(self, annotation_idx: int) -> Ho3dv3GroundTruth:
        """Read normalized native ground truth without AmbiHand annotations."""
        frame_name = self.frame_name(annotation_idx)
        return self._read_ground_truth(frame_name, _frame_owner(frame_name))

    def read_joint_visibility(self, annotation_idx: int) -> NDArray[np.bool_]:
        """Read train-only AmbiHand finger-joint visibility.

        Parameters
        ----------
        annotation_idx : int
            Global row in ``metadata/frame_names``. The row must belong to the
            official train owner.

        Returns
        -------
        numpy.ndarray
            Visibility in thumb-to-pinky, root-to-tip order.
            Shape: (5, 4). Dtype: bool.

        Raises
        ------
        ValueError
            If the row belongs to official evaluation, which has no AmbiHand
            annotations.
        """
        frame_name = self.frame_name(annotation_idx)
        if _frame_owner(frame_name) != "train":
            raise ValueError(
                "AmbiHand visibility is available only for HO3Dv3 train frames, "
                f"got {frame_name!r}"
            )
        return self._read_joint_visibility(frame_name)

    def read_amb_finger_pose(
        self, annotation_idx: int
    ) -> tuple[NDArray[np.float32], ...]:
        """Read train-only AmbiHand per-finger pose hypothesis banks.

        Parameters
        ----------
        annotation_idx : int
            Global row in ``metadata/frame_names``. The row must belong to the
            official train owner.

        Returns
        -------
        tuple[numpy.ndarray, ...]
            Five pose banks in thumb-to-pinky order. Each bank has shape
            ``(H_i, 3, 3)`` and dtype float32.

        Raises
        ------
        ValueError
            If the row belongs to official evaluation, which has no AmbiHand
            annotations.
        """
        frame_name = self.frame_name(annotation_idx)
        if _frame_owner(frame_name) != "train":
            raise ValueError(
                "AmbiHand pose banks are available only for HO3Dv3 train frames, "
                f"got {frame_name!r}"
            )
        return self._read_amb_finger_pose(frame_name)

    def read_ycb_model(self, ycb_id: int) -> Ho3dv3YcbModel:
        """Read and cache one canonical object-local YCB mesh."""
        if ycb_id not in self._ycb_model_cache:
            model = read_h5_tree(self.h5_handle, f"metadata/ycb_models/{ycb_id}")
            self._ycb_model_cache[ycb_id] = {
                "name": _as_str(model["name"]),
                "verts": np.asarray(model["verts"], dtype=np.float32),
                "faces": np.asarray(model["faces"], dtype=np.int32),
            }
        return self._ycb_model_cache[ycb_id]

    @abstractmethod
    def _read_ground_truth(
        self, frame_name: str, owner: Ho3dv3AnnotationSplit
    ) -> Ho3dv3GroundTruth:
        """Read and normalize one layout-specific frame payload."""

    @abstractmethod
    def _read_joint_visibility(self, frame_name: str) -> NDArray[np.bool_]:
        """Read one layout-specific train visibility payload."""

    @abstractmethod
    def _read_amb_finger_pose(
        self, frame_name: str
    ) -> tuple[NDArray[np.float32], ...]:
        """Read one layout-specific train finger-pose payload."""


class Ho3dv3CompactGroundTruthReader(Ho3dv3GroundTruthReader):
    """Read the field-oriented HO3Dv3 GroundTruth layout."""

    def _read_ground_truth(
        self, frame_name: str, owner: Ho3dv3AnnotationSplit
    ) -> Ho3dv3GroundTruth:
        if frame_name not in self.h5_handle:
            raise FileNotFoundError(f"Frame group {frame_name!r} is missing")
        native = read_h5_tree(self.h5_handle, frame_name)
        if owner == "train":
            return _normalize_train_ground_truth(native)
        return _normalize_evaluation_ground_truth(native)

    def _read_joint_visibility(self, frame_name: str) -> NDArray[np.bool_]:
        path = f"fromAmbiHand/{frame_name}/jvis"
        return _normalize_joint_visibility(self.h5_handle.read(path))

    def _read_amb_finger_pose(
        self, frame_name: str
    ) -> tuple[NDArray[np.float32], ...]:
        root = f"fromAmbiHand/{frame_name}/amb_finger_pose"
        finger_poses = (
            self.h5_handle.read(f"{root}/finger_{finger_idx}")
            for finger_idx in range(NUM_FINGERS)
        )
        return _normalize_amb_finger_pose(finger_poses)


class Ho3dv3PackedGroundTruthReader(Ho3dv3GroundTruthReader):
    """Read and decode the vector-packed HO3Dv3 GroundTruth layout."""

    def _read_ground_truth(
        self, frame_name: str, owner: Ho3dv3AnnotationSplit
    ) -> Ho3dv3GroundTruth:
        if frame_name not in self.h5_handle:
            raise FileNotFoundError(f"Frame group {frame_name!r} is missing")
        camera = unpack_ho3dv3_camera_payload(
            np.asarray(self.h5_handle.read(f"{frame_name}/camera"), dtype=np.float32)
        )
        hand_payload = np.asarray(
            self.h5_handle.read(f"{frame_name}/hand"), dtype=np.float32
        )
        obj = unpack_ho3dv3_obj_payload(
            np.asarray(self.h5_handle.read(f"{frame_name}/obj"), dtype=np.float32)
        )
        native = {"camera": camera, "obj": obj}
        if owner == "train":
            native["hand"] = unpack_ho3dv3_train_hand_payload(hand_payload)
            return _normalize_train_ground_truth(native)
        native["hand"] = unpack_ho3dv3_eval_hand_payload(hand_payload)
        return _normalize_evaluation_ground_truth(native)

    def _read_joint_visibility(self, frame_name: str) -> NDArray[np.bool_]:
        path = f"fromAmbiHand/{frame_name}/annotations"
        payload = self.h5_handle.read(path, selection=slice(0, AMBIHAND_JVIS_SIZE))
        return _normalize_joint_visibility(payload)

    def _read_amb_finger_pose(
        self, frame_name: str
    ) -> tuple[NDArray[np.float32], ...]:
        path = f"fromAmbiHand/{frame_name}/annotations"
        payload = np.asarray(
            self.h5_handle.read(path, selection=slice(AMBIHAND_JVIS_SIZE, None)),
            dtype=np.float32,
        )
        return _unpack_ho3dv3_finger_pose_payload(payload)


def is_ho3dv3_compact_layout(store: H5ReadOnlyStore, frame_name: str) -> bool:
    """Determine the HO3Dv3 layout from one physical frame payload.

    Compact GroundTruth stores camera fields below a group, while packed
    GroundTruth stores the camera block as one dataset. Inspecting that semantic
    node keeps parsing independent of writer-stamped layout labels.

    Parameters
    ----------
    store : H5ReadOnlyStore
        Open HO3Dv3 GroundTruth store.
    frame_name : str
        Semantic frame key from ``metadata/frame_names``.

    Returns
    -------
    bool
        True for the compact field-oriented layout and false for packed layout.
    """
    camera_path = f"{frame_name}/camera"
    if f"{camera_path}/intrinsics" in store:
        store.get_group(camera_path)
        return True
    store.get_dataset(camera_path)
    return False


def open_ho3dv3_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> Ho3dv3GroundTruthReader:
    """Open the concrete reader matching the physical frame payload."""
    annotation_path = Path(annotation_h5_path)
    if not annotation_path.is_file():
        raise FileNotFoundError(
            f"Missing HO3Dv3 GroundTruth HDF5: {annotation_path}"
        )
    with open_h5_readonly(annotation_path) as store:
        frame_names = _str_tuple(store.read("metadata/frame_names", asstr=True))
        is_compact = is_ho3dv3_compact_layout(store, frame_names[0])

    reader_type: type[Ho3dv3GroundTruthReader] = (
        Ho3dv3CompactGroundTruthReader
        if is_compact
        else Ho3dv3PackedGroundTruthReader
    )
    return reader_type(annotation_path, dataset_root)


def _normalize_train_ground_truth(native: dict[str, Any]) -> Ho3dv3TrainGroundTruth:
    return {
        "annotation_split": "train",
        "camera": _normalize_camera_ground_truth(native["camera"]),
        "hand": _normalize_train_hand_ground_truth(native["hand"]),
        "obj": _normalize_object_ground_truth(native["obj"]),
    }


def _normalize_evaluation_ground_truth(
    native: dict[str, Any],
) -> Ho3dv3EvaluationGroundTruth:
    return {
        "annotation_split": "evaluation",
        "camera": _normalize_camera_ground_truth(native["camera"]),
        "hand": _normalize_evaluation_hand_ground_truth(native["hand"]),
        "obj": _normalize_object_ground_truth(native["obj"]),
    }


def _normalize_camera_ground_truth(
    camera: dict[str, Any],
) -> Ho3dv3CameraGroundTruth:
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
    hand: dict[str, Any],
) -> Ho3dv3TrainHandGroundTruth:
    return {
        "is_right": _normalize_binary_scalar(
            hand["is_right"], field_name="hand/is_right"
        ),
        "mano_pose": _normalize_float_array(
            hand["mano_pose"],
            field_name="hand/mano_pose",
            allowed_shapes=((MANO_POSE_DIM, 3), (MANO_POSE_DIM * 3,)),
            output_shape=(MANO_POSE_DIM * 3,),
        ),
        "mano_shape": _normalize_float_array(
            hand["mano_shape"],
            field_name="hand/mano_shape",
            allowed_shapes=((MANO_SHAPE_DIM,),),
        ),
        "mano_trans": _normalize_float_array(
            hand["mano_trans"],
            field_name="hand/mano_trans",
            allowed_shapes=((3,),),
        ),
        "joint3d": _normalize_float_array(
            hand["joint3d"],
            field_name="hand/joint3d",
            allowed_shapes=((NUM_JOINTS, 3),),
        ),
    }


def _normalize_evaluation_hand_ground_truth(
    hand: dict[str, Any],
) -> Ho3dv3EvaluationHandGroundTruth:
    return {
        "is_right": _normalize_binary_scalar(
            hand["is_right"], field_name="hand/is_right"
        ),
        "joint3d": _normalize_float_array(
            hand["joint3d"],
            field_name="hand/joint3d",
            allowed_shapes=((NUM_JOINTS, 3),),
        ),
        "vert3d": _normalize_float_array(
            hand["vert3d"],
            field_name="hand/vert3d",
            allowed_shapes=((NUM_VERTS, 3),),
        ),
    }


def _normalize_object_ground_truth(obj: dict[str, Any]) -> Ho3dv3ObjectGroundTruth:
    ycb_ids = _normalize_integer_array(
        obj["ycb_ids"], field_name="obj/ycb_ids", allowed_shapes=None
    )
    transforms = _normalize_float_array(
        obj["transforms"],
        field_name="obj/transforms",
        allowed_shapes=((len(ycb_ids), 4, 4),),
    )
    return {
        "ycb_ids": ycb_ids,
        "transforms": transforms,
    }


def _normalize_joint_visibility(joint_visibility: Any) -> NDArray[np.bool_]:
    return _normalize_binary_array(
        joint_visibility,
        field_name="AmbiHand/jvis",
        allowed_shapes=(
            (NUM_FINGERS, JOINTS_PER_FINGER),
            (NUM_FINGERS * JOINTS_PER_FINGER,),
        ),
        output_shape=(NUM_FINGERS, JOINTS_PER_FINGER),
    )


def _normalize_amb_finger_pose(finger_poses: Any) -> tuple[NDArray[np.float32], ...]:
    finger_poses = tuple(finger_poses)
    if len(finger_poses) != NUM_FINGERS:
        raise ValueError(
            f"HO3Dv3 AmbiHand payload requires {NUM_FINGERS} fingers, "
            f"got {len(finger_poses)}"
        )

    normalized = []
    for finger_idx, finger_pose in enumerate(finger_poses):
        raw_pose = np.asarray(finger_pose)
        if raw_pose.ndim != 3 or raw_pose.shape[1:] != (3, 3):
            raise ValueError(
                f"AmbiHand finger {finger_idx} pose bank must have shape "
                f"(H_i, 3, 3), got {raw_pose.shape}"
            )
        if len(raw_pose) == 0:
            raise ValueError(
                f"AmbiHand finger {finger_idx} pose bank must be non-empty"
            )
        normalized.append(
            _normalize_float_array(
                raw_pose,
                field_name=f"AmbiHand/finger_{finger_idx}",
                allowed_shapes=(raw_pose.shape,),
            )
        )
    return tuple(normalized)


def _normalize_float_array(
    value: Any,
    *,
    field_name: str,
    allowed_shapes: tuple[tuple[int, ...], ...],
    output_shape: tuple[int, ...] | None = None,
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
    if output_shape is not None:
        normalized = normalized.reshape(output_shape)
    return normalized.copy()


def _normalize_binary_scalar(value: Any, *, field_name: str) -> bool:
    normalized = _normalize_binary_array(
        value, field_name=field_name, allowed_shapes=((),)
    )
    return bool(normalized.item())


def _normalize_binary_array(
    value: Any,
    *,
    field_name: str,
    allowed_shapes: tuple[tuple[int, ...], ...],
    output_shape: tuple[int, ...] | None = None,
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
    if output_shape is not None:
        normalized = normalized.reshape(output_shape)
    return normalized


def _normalize_integer_array(
    value: Any,
    *,
    field_name: str,
    allowed_shapes: tuple[tuple[int, ...], ...] | None,
) -> NDArray[np.int32]:
    raw = np.asarray(value)
    shape_is_invalid = (
        raw.ndim != 1 if allowed_shapes is None else raw.shape not in allowed_shapes
    )
    if shape_is_invalid:
        expected = "one-dimensional" if allowed_shapes is None else str(allowed_shapes)
        raise ValueError(f"{field_name} must have shape {expected}, got {raw.shape}")
    if (
        np.issubdtype(raw.dtype, np.bool_)
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        raise ValueError(f"{field_name} must contain real integer values")
    if not np.isfinite(raw).all() or not np.equal(raw, np.rint(raw)).all():
        raise ValueError(f"{field_name} must contain only finite integer values")
    int32_info = np.iinfo(np.int32)
    if np.any(raw < int32_info.min) or np.any(raw > int32_info.max):
        raise ValueError(f"{field_name} values exceed int32 range")
    return raw.astype(np.int32, copy=True)


def _normalize_packed_float_payload(
    payload: Any, *, field_name: str, expected_size: int | None
) -> NDArray[np.float32]:
    raw = np.asarray(payload)
    if raw.ndim != 1:
        raise ValueError(f"{field_name} must be one-dimensional, got {raw.shape}")
    if expected_size is not None and len(raw) != expected_size:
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


def _frame_owner(frame_name: str) -> Ho3dv3AnnotationSplit:
    owner = frame_name.split("/", 1)[0]
    if owner == "train" or owner == "evaluation":
        return owner
    raise ValueError(f"Unknown HO3Dv3 frame owner in {frame_name!r}")


def _str_tuple(values: Any) -> tuple[str, ...]:
    array = np.asarray(values)
    if array.ndim == 0:
        return (_as_str(array.item()),)
    return tuple(_as_str(value) for value in array.reshape(-1).tolist())


def _as_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def pack_ho3dv3_camera_payload(camera: dict[str, Any]) -> ndarray:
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


def unpack_ho3dv3_camera_payload(payload: ndarray) -> dict[str, ndarray]:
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


def pack_ho3dv3_train_hand_payload(hand: dict[str, Any]) -> ndarray:
    """Pack one valid native official-train hand payload into 125 values.

    Raises
    ------
    ValueError
        If a field violates its shape, binary, or finite-value contract.
    """
    normalized = _normalize_train_hand_ground_truth(hand)
    parts = [
        np.asarray([normalized["is_right"]], dtype=np.float32),
        normalized["mano_pose"].reshape(-1),
        normalized["mano_shape"].reshape(-1),
        normalized["mano_trans"].reshape(-1),
        normalized["joint3d"].reshape(-1),
    ]
    return np.concatenate(parts).astype(np.float32, copy=False)


def unpack_ho3dv3_train_hand_payload(payload: ndarray) -> dict[str, Any]:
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
    offset += 1
    mano_pose = payload[offset : offset + TRAIN_HAND_MANO_POSE_SIZE].copy()
    offset += TRAIN_HAND_MANO_POSE_SIZE
    mano_shape = payload[offset : offset + TRAIN_HAND_MANO_SHAPE_SIZE].copy()
    offset += TRAIN_HAND_MANO_SHAPE_SIZE
    mano_trans = payload[offset : offset + TRAIN_HAND_MANO_TRANS_SIZE].copy()
    offset += TRAIN_HAND_MANO_TRANS_SIZE
    joint3d = (
        payload[offset : offset + TRAIN_HAND_JOINT3D_SIZE].reshape(21, 3).copy()
    )
    return {
        "is_right": is_right,
        "mano_pose": mano_pose,
        "mano_shape": mano_shape,
        "mano_trans": mano_trans,
        "joint3d": joint3d,
    }


def pack_ho3dv3_eval_hand_payload(hand: dict[str, Any]) -> ndarray:
    """Pack one valid official-evaluation hand payload into 2398 values.

    Raises
    ------
    ValueError
        If a field violates its shape, binary, or finite-value contract.
    """
    normalized = _normalize_evaluation_hand_ground_truth(hand)
    parts = [
        np.asarray([normalized["is_right"]], dtype=np.float32),
        normalized["joint3d"].reshape(-1),
        normalized["vert3d"].reshape(-1),
    ]
    return np.concatenate(parts).astype(np.float32, copy=False)


def unpack_ho3dv3_eval_hand_payload(payload: ndarray) -> dict[str, Any]:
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
    offset += 1
    joint3d = payload[offset : offset + EVAL_HAND_JOINT3D_SIZE].reshape(21, 3).copy()
    offset += EVAL_HAND_JOINT3D_SIZE
    vert3d = payload[offset : offset + EVAL_HAND_VERT3D_SIZE].reshape(778, 3).copy()
    return {"is_right": is_right, "joint3d": joint3d, "vert3d": vert3d}


def pack_ho3dv3_ambihand_payload(ambihand: dict[str, Any]) -> ndarray:
    """Pack binary visibility and five non-empty finite pose banks.

    Raises
    ------
    ValueError
        If visibility is not binary or a finger bank violates its shape,
        count, or finite-value contract.
    """
    finger_pose = ambihand["amb_finger_pose"]
    missing_fingers = [
        f"finger_{finger_idx}"
        for finger_idx in range(AMBIHAND_FINGER_COUNT_SIZE)
        if f"finger_{finger_idx}" not in finger_pose
    ]
    if missing_fingers:
        raise ValueError(
            f"HO3Dv3 AmbiHand payload is missing fingers {missing_fingers}"
        )
    finger_arrays = _normalize_amb_finger_pose(
        finger_pose[f"finger_{finger_idx}"]
        for finger_idx in range(AMBIHAND_FINGER_COUNT_SIZE)
    )
    finger_counts = np.asarray(
        [finger_array.shape[0] for finger_array in finger_arrays], dtype=np.float32
    )
    parts = [
        _normalize_joint_visibility(ambihand["jvis"])
        .astype(np.float32)
        .reshape(-1),
        finger_counts,
    ]
    parts.extend(finger_array.reshape(-1) for finger_array in finger_arrays)
    return np.concatenate(parts).astype(np.float32, copy=False)


def _unpack_ho3dv3_finger_pose_payload(
    payload: ndarray,
) -> tuple[NDArray[np.float32], ...]:
    """Unpack finger counts and pose banks after the visibility block."""
    payload = _normalize_packed_float_payload(
        payload, field_name="packed AmbiHand pose banks", expected_size=None
    )
    if len(payload) < AMBIHAND_FINGER_COUNT_SIZE:
        raise ValueError(
            "packed AmbiHand pose banks must contain five finger counts"
        )
    offset = 0
    raw_counts = payload[offset : offset + AMBIHAND_FINGER_COUNT_SIZE]
    finger_counts = _normalize_integer_array(
        raw_counts,
        field_name="packed AmbiHand/finger_counts",
        allowed_shapes=((AMBIHAND_FINGER_COUNT_SIZE,),),
    ).astype(np.int64)
    if np.any(finger_counts <= 0):
        raise ValueError("packed AmbiHand finger counts must be positive")
    offset += AMBIHAND_FINGER_COUNT_SIZE
    expected_size = AMBIHAND_FINGER_COUNT_SIZE + int(finger_counts.sum()) * 3 * 3
    if len(payload) != expected_size:
        raise ValueError(
            "packed AmbiHand pose banks have inconsistent counts: "
            f"expected {expected_size} values, got {len(payload)}"
        )

    finger_poses = []
    for finger_count in finger_counts.tolist():
        size = int(finger_count) * 3 * 3
        finger_poses.append(
            payload[offset : offset + size].reshape(int(finger_count), 3, 3).copy()
        )
        offset += size
    return _normalize_amb_finger_pose(finger_poses)


def pack_ho3dv3_obj_payload(obj: dict[str, Any]) -> ndarray:
    """Pack aligned canonical YCB IDs and finite object transforms.

    Object cardinality remains unrestricted; the leading count records the
    supplied object axis.

    Raises
    ------
    ValueError
        If IDs are non-integral or transforms do not align with the object axis.
    """
    normalized = _normalize_object_ground_truth(obj)
    ycb_ids = normalized["ycb_ids"]
    transforms = normalized["transforms"]
    parts = [
        np.asarray([len(ycb_ids)], dtype=np.float32),
        ycb_ids.astype(np.float32),
        transforms.reshape(-1),
    ]
    return np.concatenate(parts).astype(np.float32, copy=False)


def unpack_ho3dv3_obj_payload(payload: ndarray) -> dict[str, ndarray]:
    """Unpack an exact object-count, ID, and transform payload.

    Object cardinality remains unrestricted, including zero.

    Raises
    ------
    ValueError
        If the count or IDs are non-integral, the length is inconsistent, or
        any value is non-finite.
    """
    payload = _normalize_packed_float_payload(
        payload, field_name="packed object", expected_size=None
    )
    if len(payload) < 1:
        raise ValueError("packed object payload must contain an object count")
    object_count = _normalize_nonnegative_integer_scalar(
        payload[0], field_name="packed object/count"
    )
    expected_size = 1 + object_count + object_count * OBJ_TRANSFORM_SIZE
    if len(payload) != expected_size:
        raise ValueError(
            f"packed object must contain exactly {expected_size} values for "
            f"{object_count} objects, got {len(payload)}"
        )
    offset = 1
    ycb_ids = _normalize_integer_array(
        payload[offset : offset + object_count],
        field_name="packed object/ycb_ids",
        allowed_shapes=((object_count,),),
    )
    offset += object_count
    transforms = (
        payload[offset : offset + object_count * OBJ_TRANSFORM_SIZE]
        .reshape(object_count, 4, 4)
        .copy()
    )
    return {"ycb_ids": ycb_ids, "transforms": transforms}
