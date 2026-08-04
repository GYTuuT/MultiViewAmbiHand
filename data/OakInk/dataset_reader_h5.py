"""Read global OakInk ground truth and source RGB images.

The readers expose the complete row order stored by ``metadata/frame_names``.
Protocol splits, subsets, and multiview grouping belong to
:mod:`data.OakInk.dataset_index`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict

import cv2
import numpy as np
from numpy import ndarray
from numpy.typing import NDArray

from common.utils.io import H5ReadOnlyStore, open_h5_readonly, read_h5_tree
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin

CAMERA_INTRINSICS_SIZE = 3 * 3
CAMERA_TO_WORLD_SIZE = 4 * 4
CAMERA_PAYLOAD_SIZE = CAMERA_INTRINSICS_SIZE + CAMERA_TO_WORLD_SIZE
HAND_IS_RIGHT_SIZE = 1
HAND_JOINT3D_SIZE = 21 * 3
HAND_MANO_POSE_SIZE = 48
HAND_MANO_SHAPE_SIZE = 10
HAND_MANO_TRANS_SIZE = 3
HAND_PAYLOAD_SIZE = (
    HAND_IS_RIGHT_SIZE
    + HAND_JOINT3D_SIZE
    + HAND_MANO_POSE_SIZE
    + HAND_MANO_SHAPE_SIZE
    + HAND_MANO_TRANS_SIZE
)
OBJ_OBJECT_INDEX_SIZE = 1
OBJ_TRANSFORM_SIZE = 4 * 4
OBJ_PAYLOAD_SIZE = OBJ_OBJECT_INDEX_SIZE + OBJ_TRANSFORM_SIZE

NUM_JOINTS = 21
MANO_POSE_DIM = 16
MANO_SHAPE_DIM = 10


class OakInkCameraGroundTruth(TypedDict):
    """Frame-local camera annotations."""

    intrinsics: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


class OakInkHandGroundTruth(TypedDict):
    """One independent OakInk hand-slot annotation."""

    is_right: bool
    joint3d: NDArray[np.float32]
    mano_pose: NDArray[np.float32]
    mano_shape: NDArray[np.float32]
    mano_trans: NDArray[np.float32]


class OakInkObjectGroundTruth(TypedDict):
    """Frame-local object identity and object-to-camera transform."""

    object_index: int
    object_id: str
    transform: NDArray[np.float32]


class OakInkObjectModel(TypedDict):
    """Canonical object-local mesh stored in the annotation artifact."""

    object_id: str
    verts: NDArray[np.float32]
    faces: NDArray[np.int32]


class OakInkGroundTruth(TypedDict):
    """Storage-layout-independent ground truth for one OakInk leaf frame."""

    camera: OakInkCameraGroundTruth
    hands: dict[str, OakInkHandGroundTruth]
    obj: OakInkObjectGroundTruth


__all__ = [
    "CAMERA_PAYLOAD_SIZE",
    "HAND_PAYLOAD_SIZE",
    "OBJ_PAYLOAD_SIZE",
    "MANO_POSE_DIM",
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
    "pack_oakink_camera_payload",
    "unpack_oakink_camera_payload",
    "pack_oakink_hand_payload",
    "unpack_oakink_hand_payload",
    "pack_oakink_obj_payload",
    "unpack_oakink_obj_payload",
]


class OakInkGroundTruthReader(ProcessLocalH5HandleMixin, ABC):
    """Read one complete OakInk GroundTruth HDF5 by global row index.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact compact or packed GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        OakInk root containing paths from ``metadata/frame_names``.

    Attributes
    ----------
    frame_names : tuple[str, ...]
        Global frame keys aligned with ``annotation_idx``.
    object_ids : tuple[str, ...]
        Artifact-local object identity table.

    Notes
    -----
    ``annotation_idx`` always denotes a row in the complete HDF5 metadata. It is
    independent of SP1/SP2 membership and train, validation, or test splits.

    Raises
    ------
    FileNotFoundError
        If ``annotation_h5_path`` does not exist.
    ValueError
        If the frame-name or object-identity metadata table is malformed.
    """

    def __init__(
        self, annotation_h5_path: str | Path, dataset_root: str | Path
    ) -> None:
        annotation_path = Path(annotation_h5_path)
        if not annotation_path.is_file():
            raise FileNotFoundError(
                f"Missing OakInk GroundTruth HDF5: {annotation_path}"
            )

        with open_h5_readonly(annotation_path) as store:
            frame_names = _string_table(
                store.read("metadata/frame_names", asstr=True),
                "metadata/frame_names",
            )
            object_ids = _string_table(
                store.read("metadata/object_ids", asstr=True), "metadata/object_ids"
            )

        self.dataset_root = Path(dataset_root)
        self.frame_names = frame_names
        self.object_ids = object_ids
        self._object_model_cache: dict[str, OakInkObjectModel] = {}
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

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve the source RGB path for one global annotation row."""
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read one source image as an RGB uint8 HWC array."""
        image_path = self.get_image_path(annotation_idx)
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read OakInk image: {image_path}")
        return np.asarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)

    def read_ground_truth(self, annotation_idx: int) -> OakInkGroundTruth:
        """Read one storage-independent native GroundTruth payload.

        Normalizing at the reader boundary gives compact and packed artifacts
        the same typed camera, hand-slot, and object representation while
        preserving the global H5 row identity.

        Parameters
        ----------
        annotation_idx : int
            Global row in ``metadata/frame_names``.

        Returns
        -------
        OakInkGroundTruth
            Validated frame-local annotations with float32 continuous arrays.

        Raises
        ------
        IndexError
            If ``annotation_idx`` is outside the global row domain.
        FileNotFoundError
            If the row's frame group is absent.
        ValueError
            If the stored payload violates its structural or numeric contract.
        """
        native = self._read_ground_truth(self.frame_name(annotation_idx))
        return _normalize_ground_truth(native, self.object_ids)

    def read_object_model(self, object_id: str) -> OakInkObjectModel:
        """Read and cache one canonical OakInk object mesh.

        Parameters
        ----------
        object_id : str
            Identity from ``metadata/object_ids``.

        Returns
        -------
        OakInkObjectModel
            Canonical object-local vertices and triangular faces.

        Raises
        ------
        ValueError
            If ``object_id`` is unknown or its mesh payload is malformed.

        Notes
        -----
        The validated mesh is cached in the reader's process-local state.
        """
        if object_id not in self.object_ids:
            raise ValueError(f"Unknown OakInk object_id: {object_id!r}")
        if object_id not in self._object_model_cache:
            model_path = f"metadata/object_models/{object_id}"
            model = _mapping(read_h5_tree(self.h5_handle, model_path), model_path)
            _require_exact_keys(model, {"verts", "faces"}, model_path)
            verts = _object_vertices(model["verts"], f"{model_path}/verts")
            faces = _object_faces(model["faces"], len(verts), f"{model_path}/faces")
            self._object_model_cache[object_id] = {
                "object_id": object_id,
                "verts": verts,
                "faces": faces,
            }
        return self._object_model_cache[object_id]

    @abstractmethod
    def _read_ground_truth(self, frame_name: str) -> dict[str, Any]:
        """Read one physical-layout-specific native frame tree."""


class OakInkCompactGroundTruthReader(OakInkGroundTruthReader):
    """Read the field-oriented OakInk GroundTruth layout."""

    def _read_ground_truth(self, frame_name: str) -> dict[str, Any]:
        if frame_name not in self.h5_handle:
            raise FileNotFoundError(f"Frame group {frame_name!r} is missing")
        return read_h5_tree(self.h5_handle, frame_name)


class OakInkPackedGroundTruthReader(OakInkGroundTruthReader):
    """Read and decode the vector-packed OakInk GroundTruth layout."""

    def _read_ground_truth(self, frame_name: str) -> dict[str, Any]:
        if frame_name not in self.h5_handle:
            raise FileNotFoundError(f"Frame group {frame_name!r} is missing")
        native: dict[str, Any] = {
            "camera": unpack_oakink_camera_payload(
                np.asarray(self.h5_handle.read(f"{frame_name}/camera"))
            ),
            "obj": unpack_oakink_obj_payload(
                np.asarray(self.h5_handle.read(f"{frame_name}/obj"))
            ),
        }
        for hand_key in _frame_hand_keys(self.h5_handle, frame_name):
            native[hand_key] = unpack_oakink_hand_payload(
                np.asarray(self.h5_handle.read(f"{frame_name}/{hand_key}"))
            )
        return native


def is_oakink_compact_layout(store: H5ReadOnlyStore, frame_name: str) -> bool:
    """Return whether one OakInk frame uses the compact field layout.

    Compact files store ``camera`` as a group containing named fields, while
    packed files store the same semantic block as one dataset. The physical node
    type is therefore the layout authority for both labeled and unlabeled files.

    Parameters
    ----------
    store : H5ReadOnlyStore
        Open GroundTruth store containing the frame.
    frame_name : str
        Complete frame path from ``metadata/frame_names``.

    Returns
    -------
    bool
        ``True`` for the compact field layout and ``False`` for packed vectors.
    """
    camera_path = f"{frame_name}/camera"
    if f"{camera_path}/intrinsics" in store:
        store.get_group(camera_path)
        return True
    store.get_dataset(camera_path)
    return False


def open_oakink_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> OakInkGroundTruthReader:
    """Open the reader matching one artifact's physical frame layout.

    Layout selection derives from the first stored frame's ``camera`` node so
    writer labels cannot override the payload that the reader will decode.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact compact or packed GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        OakInk root containing paths from ``metadata/frame_names``.

    Returns
    -------
    OakInkGroundTruthReader
        Reader for the detected compact or packed layout.

    Raises
    ------
    FileNotFoundError
        If the GroundTruth HDF5 path does not exist.
    ValueError
        If frame-name metadata is malformed.
    """
    annotation_path = Path(annotation_h5_path)
    if not annotation_path.is_file():
        raise FileNotFoundError(
            f"Missing OakInk GroundTruth HDF5: {annotation_path}"
        )
    with open_h5_readonly(annotation_path) as store:
        frame_names = _string_table(
            store.read("metadata/frame_names", asstr=True), "metadata/frame_names"
        )
        is_compact_layout = is_oakink_compact_layout(store, frame_names[0])

    reader_type = (
        OakInkCompactGroundTruthReader
        if is_compact_layout
        else OakInkPackedGroundTruthReader
    )
    return reader_type(annotation_path, dataset_root)


def pack_oakink_camera_payload(camera: dict[str, Any]) -> ndarray:
    """Pack exact ``(3, 3)`` and ``(4, 4)`` camera fields as float32.

    This codec is shared by the builder and packed reader so the packed layout
    cannot diverge from compact camera semantics.

    Parameters
    ----------
    camera : dict[str, Any]
        Exact ``intrinsics`` and ``camera_to_world`` mapping. Shapes: ``(3, 3)``
        and ``(4, 4)``. Values must be finite and numeric.

    Returns
    -------
    numpy.ndarray
        Camera vector ordered as intrinsics then camera-to-world. Shape: (25,).
        Dtype: float32.

    Raises
    ------
    ValueError
        If fields are missing or extra, a shape or dtype is invalid, or data is
        non-finite.
    """
    _require_exact_keys(camera, {"intrinsics", "camera_to_world"}, "camera")
    return np.concatenate(
        [
            _float_array(camera["intrinsics"], (3, 3), "camera/intrinsics").reshape(
                -1
            ),
            _float_array(
                camera["camera_to_world"], (4, 4), "camera/camera_to_world"
            ).reshape(-1),
        ]
    ).astype(np.float32, copy=False)


def unpack_oakink_camera_payload(camera: ndarray) -> dict[str, ndarray]:
    """Unpack an exact finite camera vector into named calibration fields.

    Parameters
    ----------
    camera : numpy.ndarray
        Packed camera vector. Shape: (25,). Values must be finite and numeric.

    Returns
    -------
    dict[str, numpy.ndarray]
        Float32 ``intrinsics (3, 3)`` and ``camera_to_world (4, 4)`` arrays.

    Raises
    ------
    ValueError
        If the payload is not a finite numeric vector of the required length.
    """
    camera = _packed_vector(camera, CAMERA_PAYLOAD_SIZE, "camera")
    return {
        "intrinsics": camera[:CAMERA_INTRINSICS_SIZE].reshape(3, 3).copy(),
        "camera_to_world": camera[CAMERA_INTRINSICS_SIZE:CAMERA_PAYLOAD_SIZE]
        .reshape(4, 4)
        .copy(),
    }


def pack_oakink_hand_payload(hand: dict[str, Any]) -> ndarray:
    """Pack one structurally exact OakInk hand as a float32 vector.

    Keeping each slot in an independent vector preserves native multi-hand
    identity while giving packed and compact readers the same logical fields.

    Parameters
    ----------
    hand : dict[str, Any]
        Exact hand mapping with binary ``is_right``, ``joint3d (21, 3)``,
        ``mano_pose (48,)``, ``mano_shape (10,)``, and ``mano_trans (3,)``.
        Continuous values must be finite and numeric.

    Returns
    -------
    numpy.ndarray
        Vector ordered as handedness, joints, pose, shape, and translation.
        Shape: (125,). Dtype: float32.

    Raises
    ------
    ValueError
        If fields are missing or extra, shapes are wrong, numeric data is not
        finite, or ``is_right`` is not exactly binary.
    """
    _require_exact_keys(
        hand,
        {"is_right", "joint3d", "mano_pose", "mano_shape", "mano_trans"},
        "hand",
    )
    is_right = _binary_scalar(hand["is_right"], "hand/is_right")
    return np.concatenate(
        [
            np.asarray([is_right], dtype=np.float32),
            _float_array(hand["joint3d"], (21, 3), "hand/joint3d").reshape(-1),
            _float_array(hand["mano_pose"], (48,), "hand/mano_pose"),
            _float_array(hand["mano_shape"], (10,), "hand/mano_shape"),
            _float_array(hand["mano_trans"], (3,), "hand/mano_trans"),
        ]
    ).astype(np.float32, copy=False)


def unpack_oakink_hand_payload(hand: ndarray) -> dict[str, Any]:
    """Unpack one exact finite hand vector into annotation fields.

    Parameters
    ----------
    hand : numpy.ndarray
        Packed hand vector. Shape: (125,). Values must be finite and numeric.

    Returns
    -------
    dict[str, Any]
        Native hand mapping with bool handedness and float32 continuous arrays.

    Raises
    ------
    ValueError
        If the payload length is wrong, data is non-finite, or ``is_right`` is
        not exactly binary.
    """
    hand = _packed_vector(hand, HAND_PAYLOAD_SIZE, "hand")
    is_right = _binary_scalar(hand[0], "hand/is_right")
    offset = HAND_IS_RIGHT_SIZE
    joint3d = hand[offset : offset + HAND_JOINT3D_SIZE].reshape(21, 3).copy()
    offset += HAND_JOINT3D_SIZE
    mano_pose = hand[offset : offset + HAND_MANO_POSE_SIZE].copy()
    offset += HAND_MANO_POSE_SIZE
    mano_shape = hand[offset : offset + HAND_MANO_SHAPE_SIZE].copy()
    offset += HAND_MANO_SHAPE_SIZE
    mano_trans = hand[offset : offset + HAND_MANO_TRANS_SIZE].copy()
    return {
        "is_right": is_right,
        "joint3d": joint3d,
        "mano_pose": mano_pose,
        "mano_shape": mano_shape,
        "mano_trans": mano_trans,
    }


def pack_oakink_obj_payload(obj: dict[str, Any]) -> ndarray:
    """Pack one structurally exact OakInk object pose as float32.

    The artifact-local object index stays adjacent to its frame transform so a
    packed frame retains the same object identity semantics as compact storage.

    Parameters
    ----------
    obj : dict[str, Any]
        Exact mapping containing an integer ``object_index`` and finite numeric
        object-to-camera ``transform``. Transform shape: (4, 4).

    Returns
    -------
    numpy.ndarray
        Object index followed by the flattened transform. Shape: (17,).
        Dtype: float32.

    Raises
    ------
    ValueError
        If fields are missing or extra, the transform is invalid, or
        ``object_index`` is not an exact float32-representable integer.
    """
    _require_exact_keys(obj, {"object_index", "transform"}, "obj")
    object_index = _integer_scalar(obj["object_index"], "obj/object_index")
    try:
        packed_object_index = np.float32(object_index)
    except (OverflowError, ValueError) as exc:
        raise ValueError(
            "obj/object_index must be representable in the packed float32 "
            f"payload, got {object_index}"
        ) from exc
    if (
        not np.isfinite(packed_object_index)
        or int(packed_object_index) != object_index
    ):
        raise ValueError(
            "obj/object_index must be exactly representable in the packed "
            f"float32 payload, got {object_index}"
        )
    return np.concatenate(
        [
            np.asarray([packed_object_index], dtype=np.float32),
            _float_array(obj["transform"], (4, 4), "obj/transform").reshape(-1),
        ]
    ).astype(np.float32, copy=False)


def unpack_oakink_obj_payload(obj: ndarray) -> dict[str, Any]:
    """Unpack one exact finite object-pose vector into named fields.

    Parameters
    ----------
    obj : numpy.ndarray
        Packed object vector. Shape: (17,). Values must be finite and numeric.

    Returns
    -------
    dict[str, Any]
        Integer ``object_index`` and float32 ``transform (4, 4)``.

    Raises
    ------
    ValueError
        If the payload length is wrong, data is non-finite, or its object index
        is not an exact integer.
    """
    obj = _packed_vector(obj, OBJ_PAYLOAD_SIZE, "obj")
    return {
        "object_index": _integer_scalar(obj[0], "obj/object_index"),
        "transform": obj[OBJ_OBJECT_INDEX_SIZE:OBJ_PAYLOAD_SIZE]
        .reshape(4, 4)
        .copy(),
    }


def _normalize_ground_truth(
    native: dict[str, Any], object_ids: tuple[str, ...]
) -> OakInkGroundTruth:
    native_payload = _mapping(native, "OakInk frame payload")
    hand_keys = _hand_keys(native_payload, "OakInk frame payload")
    _require_exact_keys(
        native_payload, {"camera", "obj", *hand_keys}, "OakInk frame payload"
    )
    camera = _mapping(native_payload["camera"], "camera")
    obj = _mapping(native_payload["obj"], "obj")
    _require_exact_keys(camera, {"intrinsics", "camera_to_world"}, "camera")
    _require_exact_keys(obj, {"object_index", "transform"}, "obj")
    object_index = _integer_scalar(obj["object_index"], "obj/object_index")
    if object_index < 0 or object_index >= len(object_ids):
        raise ValueError(f"OakInk object_index {object_index} is outside object_ids")
    hands = {
        hand_key: _normalize_hand(
            _mapping(native_payload[hand_key], hand_key), hand_key
        )
        for hand_key in hand_keys
    }
    return {
        "camera": {
            "intrinsics": _float_array(
                camera["intrinsics"], (3, 3), "camera/intrinsics"
            ),
            "camera_to_world": _float_array(
                camera["camera_to_world"], (4, 4), "camera/camera_to_world"
            ),
        },
        "hands": hands,
        "obj": {
            "object_index": object_index,
            "object_id": object_ids[object_index],
            "transform": _float_array(obj["transform"], (4, 4), "obj/transform"),
        },
    }


def _normalize_hand(hand: Mapping[str, Any], path: str) -> OakInkHandGroundTruth:
    _require_exact_keys(
        hand, {"is_right", "joint3d", "mano_pose", "mano_shape", "mano_trans"}, path
    )
    return {
        "is_right": _binary_scalar(hand["is_right"], f"{path}/is_right"),
        "joint3d": _float_array(hand["joint3d"], (NUM_JOINTS, 3), f"{path}/joint3d"),
        "mano_pose": _float_array(
            hand["mano_pose"], (MANO_POSE_DIM * 3,), f"{path}/mano_pose"
        ),
        "mano_shape": _float_array(
            hand["mano_shape"], (MANO_SHAPE_DIM,), f"{path}/mano_shape"
        ),
        "mano_trans": _float_array(hand["mano_trans"], (3,), f"{path}/mano_trans"),
    }


def _frame_hand_keys(store: Any, frame_path: str) -> list[str]:
    return _hand_keys(store.keys(frame_path), f"frame {frame_path!r}")


def _hand_keys(values: Any, context: str) -> list[str]:
    hand_keys = [str(name) for name in values if str(name).startswith("hand_")]
    unexpected = sorted(set(hand_keys) - {"hand_0", "hand_1"})
    if unexpected:
        raise ValueError(f"{context} contains unsupported hand slots: {unexpected}")
    if not hand_keys:
        raise ValueError(f"{context} must contain hand_0 or hand_1")
    return sorted(hand_keys)


def _packed_vector(value: Any, size: int, path: str) -> NDArray[np.float32]:
    raw = np.asarray(value)
    if raw.shape != (size,):
        raise ValueError(
            f"{path} payload must have shape ({size},), got {raw.shape}"
        )
    return _float_array(raw, (size,), f"{path} payload")


def _float_array(
    value: Any, shape: tuple[int, ...], path: str
) -> NDArray[np.float32]:
    raw = np.asarray(value)
    if raw.shape != shape:
        raise ValueError(f"{path} must have shape {shape}, got {raw.shape}")
    if not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"{path} must use a numeric dtype, got {raw.dtype}")
    array = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{path} must contain only finite values")
    return array.copy()


def _binary_scalar(value: Any, path: str) -> bool:
    raw = np.asarray(value)
    if raw.shape != ():
        raise ValueError(f"{path} must be scalar, got {raw.shape}")
    if not (
        np.issubdtype(raw.dtype, np.bool_) or np.issubdtype(raw.dtype, np.number)
    ):
        raise ValueError(f"{path} must be boolean or numeric, got {raw.dtype}")
    numeric_value = float(raw.item())
    if not np.isfinite(numeric_value) or numeric_value not in {0.0, 1.0}:
        raise ValueError(f"{path} must be exactly 0 or 1, got {numeric_value!r}")
    return bool(int(numeric_value))


def _integer_scalar(value: Any, path: str) -> int:
    raw = np.asarray(value)
    if raw.shape != ():
        raise ValueError(f"{path} must be scalar, got {raw.shape}")
    if np.issubdtype(raw.dtype, np.integer):
        return int(raw.item())
    if not np.issubdtype(raw.dtype, np.floating):
        raise ValueError(f"{path} must use a numeric dtype, got {raw.dtype}")
    numeric_value = float(raw.item())
    if not np.isfinite(numeric_value) or numeric_value != round(numeric_value):
        raise ValueError(f"{path} must be an exact integer, got {numeric_value!r}")
    return int(numeric_value)


def _object_vertices(value: Any, path: str) -> NDArray[np.float32]:
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != 3:
        raise ValueError(f"{path} must have shape (V, 3), got {array.shape}")
    return _float_array(array, array.shape, path)


def _object_faces(value: Any, vertex_count: int, path: str) -> NDArray[np.int32]:
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] != 3:
        raise ValueError(f"{path} must have shape (F, 3), got {raw.shape}")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{path} must use an integer dtype, got {raw.dtype}")
    if np.any(raw < 0) or np.any(raw >= vertex_count):
        raise ValueError(f"{path} contains indices outside [0, {vertex_count})")
    return np.asarray(raw, dtype=np.int32).copy()


def _string_table(value: Any, path: str) -> tuple[str, ...]:
    array = np.asarray(value)
    if array.ndim != 1 or array.shape[0] == 0:
        raise ValueError(f"{path} must be a non-empty one-dimensional table")
    result = tuple(_as_str(item) for item in array.tolist())
    if any(not item for item in result):
        raise ValueError(f"{path} must not contain empty strings")
    if len(set(result)) != len(result):
        raise ValueError(f"{path} must not contain duplicates")
    return result


def _as_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, str):
        return value
    raise ValueError(f"String table values must be str or bytes, got {type(value)}")


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping, got {type(value).__name__}")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{path} keys must be strings")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], path: str
) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{path} fields disagree with the required payload: "
            f"missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
