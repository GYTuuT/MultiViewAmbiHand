"""Read global ARCTIC ground truth and cropped RGB images.

The readers expose the complete image-leaf row order stored by
``metadata/frame_names``. Protocol splits, subsets, decimation, and model
sampling belong to the index and frame layers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
from numpy import ndarray
from numpy.typing import NDArray

from common.utils.io import open_h5_readonly, read_h5_tree, read_image_rgb
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin

from .._base.joint_supervision import joints_inside_image, joints_outside_image
from .image_geometry import (
    EGO_IMAGE_SIZE,
    project_distorted_points,
    undistort_ego_image,
)

CAMERA_INTRINSICS_SIZE = 3 * 3
CAMERA_TO_WORLD_SIZE = 4 * 4
CAMERA_PAYLOAD_SIZE = CAMERA_INTRINSICS_SIZE + CAMERA_TO_WORLD_SIZE
HAND_IS_RIGHT_SIZE = 1
HAND_JOINT2D_SIZE = 21 * 2
HAND_JOINT3D_SIZE = 21 * 3
HAND_MANO_POSE_SIZE = 48
HAND_MANO_SHAPE_SIZE = 10
HAND_MANO_TRANS_SIZE = 3
HAND_PAYLOAD_SIZE = (
    HAND_IS_RIGHT_SIZE
    + HAND_JOINT2D_SIZE
    + HAND_JOINT3D_SIZE
    + HAND_MANO_POSE_SIZE
    + HAND_MANO_SHAPE_SIZE
    + HAND_MANO_TRANS_SIZE
)
HAND_JVIS_SIZE = 5 * 4
HAND_FINGER_COUNT_SIZE = 5
OBJ_OBJECT_INDEX_SIZE = 1
OBJ_TRANSFORMS_SIZE = 2 * 4 * 4
OBJ_PAYLOAD_SIZE = OBJ_OBJECT_INDEX_SIZE + OBJ_TRANSFORMS_SIZE

NUM_JOINTS = 21
NUM_FINGERS = 5
JOINTS_PER_FINGER = 4
MANO_POSE_DIM = 16
MANO_SHAPE_DIM = 10

HandType = Literal["left", "right"]
_HAND_VALID_INDEX: dict[HandType, int] = {"left": 0, "right": 1}


class ArcticCameraGroundTruth(TypedDict):
    """Frame-local cropped-camera calibration."""

    intrinsics: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


class ArcticHandGroundTruth(TypedDict):
    """One named left- or right-hand annotation in camera coordinates."""

    is_right: bool
    joint2d: NDArray[np.float32]
    joint3d: NDArray[np.float32]
    mano_pose: NDArray[np.float32]
    mano_shape: NDArray[np.float32]
    mano_trans: NDArray[np.float32]


class ArcticObjectGroundTruth(TypedDict):
    """Frame-local articulated object identity and part transforms."""

    object_index: int
    object_id: str
    transforms: NDArray[np.float32]


class ArcticObjectModel(TypedDict):
    """Canonical articulated object mesh stored once in metadata."""

    object_id: str
    verts: NDArray[np.float32]
    faces: NDArray[np.int32]
    is_top: NDArray[np.bool_]


class ArcticGroundTruth(TypedDict):
    """Layout-independent native ground truth for one single-subject frame."""

    camera: ArcticCameraGroundTruth
    hand_left: ArcticHandGroundTruth
    hand_right: ArcticHandGroundTruth
    obj: ArcticObjectGroundTruth


__all__ = [
    "CAMERA_PAYLOAD_SIZE",
    "HAND_PAYLOAD_SIZE",
    "OBJ_PAYLOAD_SIZE",
    "MANO_POSE_DIM",
    "ArcticCameraGroundTruth",
    "ArcticHandGroundTruth",
    "ArcticObjectGroundTruth",
    "ArcticObjectModel",
    "ArcticGroundTruth",
    "ArcticGroundTruthReader",
    "ArcticPackedGroundTruthReader",
    "open_arctic_ground_truth_reader",
    "pack_arctic_camera_payload",
    "unpack_arctic_camera_payload",
    "pack_arctic_hand_payload",
    "unpack_arctic_hand_payload",
    "pack_arctic_obj_payload",
    "unpack_arctic_obj_payload",
    "pack_arctic_ambihand_payload",
    "unpack_arctic_ambihand_payload",
]


class ArcticGroundTruthReader(ProcessLocalH5HandleMixin, ABC):
    """Read one complete ARCTIC GroundTruth HDF5 by global row index.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact packed GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        ARCTIC root containing the cropped RGB paths in ``frame_names``.

    Attributes
    ----------
    frame_names : tuple[str, ...]
        Global image-leaf keys aligned with ``annotation_idx``.
    object_ids : tuple[str, ...]
        Artifact-local articulated-object identity table.

    Notes
    -----
    Every frame belongs to one subject and contains both ``hand_left`` and
    ``hand_right``. ``frame_hand_valid`` uses the fixed ``[left, right]`` axis.
    P2 JPEGs are undistorted at this boundary. Three-dimensional quantities are metres
    in the OpenCV camera frame unless the field explicitly says camera-to-world.
    MANO pose arrays retain MANO parameter order; joints use natural order. Source
    joints correspond to the ``smplx`` fingertip convention.
    """

    def __init__(
        self, annotation_h5_path: str | Path, dataset_root: str | Path
    ) -> None:
        annotation_path = Path(annotation_h5_path)
        if not annotation_path.is_file():
            raise FileNotFoundError(
                f"Missing ARCTIC GroundTruth HDF5: {annotation_path}"
            )
        with open_h5_readonly(annotation_path) as store:
            frame_names = _string_table(
                store.read("metadata/frame_names", asstr=True),
                "metadata/frame_names",
            )
            object_ids = _string_table(
                store.read("metadata/object_ids", asstr=True), "metadata/object_ids"
            )
            frame_hand_valid = np.asarray(store.read("metadata/frame_hand_valid"))
        if frame_hand_valid.shape != (len(frame_names), 2):
            raise ValueError(
                "metadata/frame_hand_valid must have shape (N, 2), got "
                f"{frame_hand_valid.shape}"
            )
        if frame_hand_valid.dtype != np.dtype(np.bool_):
            raise ValueError(
                "metadata/frame_hand_valid must use bool dtype, got "
                f"{frame_hand_valid.dtype}"
            )

        self.dataset_root = Path(dataset_root)
        self.frame_names = frame_names
        self.object_ids = object_ids
        self.frame_hand_valid = frame_hand_valid.copy()
        self.frame_hand_valid.setflags(write=False)
        self._object_model_cache: dict[str, ArcticObjectModel] = {}
        self._ego_calibrations: dict[str, tuple[np.ndarray, np.ndarray]] | None = (
            None
        )
        super().__init__(annotation_path)

    def __len__(self) -> int:
        """Return the number of global image-leaf rows."""
        return len(self.frame_names)

    def frame_name(self, annotation_idx: int) -> str:
        """Return the HDF5 frame key for one global annotation row."""
        if annotation_idx < 0 or annotation_idx >= len(self):
            raise IndexError(
                f"annotation_idx {annotation_idx} out of range [0, {len(self)})"
            )
        return self.frame_names[annotation_idx]

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve the official JPEG path; P2 pixels still have lens distortion."""
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read RGB in the same pinhole space as the frame's GT intrinsics."""
        return self.read_image_by_name(self.frame_name(annotation_idx))

    def read_image_by_name(self, frame_name: str) -> NDArray[np.uint8]:
        """Read a selected frame key, including temporally mapped prepare inputs."""
        image = read_image_rgb(self.dataset_root / frame_name)
        subject, sequence, view, _ = frame_name.split("/")[-4:]
        if view == "0":
            source_k, distortion = self._ego_calibration(f"{subject}/{sequence}")
            image = undistort_ego_image(image, source_k, distortion)
        return image

    def _source_ego_joint_pixels(
        self, annotation_idx: int, joint3d: NDArray[np.floating]
    ) -> NDArray[np.floating] | None:
        subject, sequence, view, _ = self.frame_name(annotation_idx).split("/")[-4:]
        if view != "0":
            return None
        source_k, distortion = self._ego_calibration(f"{subject}/{sequence}")
        return project_distorted_points(joint3d, source_k, distortion)

    def read_source_joint_support(
        self, annotation_idx: int, joint3d: NDArray[np.floating]
    ) -> NDArray[np.bool_]:
        """Exclude ego rays outside the captured sensor, including black margins."""
        support, _ = self.read_source_joint_image_masks(annotation_idx, joint3d)
        return support

    def read_source_joint_image_masks(
        self, annotation_idx: int, joint3d: NDArray[np.floating]
    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_] | None]:
        """Return source support and finite exclusion in the original ego sensor."""
        points = self._source_ego_joint_pixels(annotation_idx, joint3d)
        if points is None:
            return np.ones(len(joint3d), dtype=np.bool_), None
        support = joints_inside_image(points, (EGO_IMAGE_SIZE[1], EGO_IMAGE_SIZE[0]))
        outside = joints_outside_image(
            points, (EGO_IMAGE_SIZE[1], EGO_IMAGE_SIZE[0])
        )
        return support, outside

    def _ego_calibration(self, sequence_name: str) -> tuple[np.ndarray, np.ndarray]:
        if self._ego_calibrations is None:
            names = self.h5_handle.read("metadata/sequence_names", asstr=True)
            source_k = self.h5_handle.read(
                "metadata/egocam_calibration/source_intrinsics"
            )
            distortion = self.h5_handle.read(
                "metadata/egocam_calibration/distortion"
            )
            self._ego_calibrations = {
                str(name): (
                    np.asarray(k, dtype=np.float32),
                    np.asarray(d, dtype=np.float32),
                )
                for name, k, d in zip(names, source_k, distortion, strict=True)
            }
        return self._ego_calibrations[sequence_name]

    def read_ground_truth(self, annotation_idx: int) -> ArcticGroundTruth:
        """Read camera, named hands, and articulated object for a global row."""
        native = self._read_ground_truth(self.frame_name(annotation_idx))
        return _normalize_ground_truth(native, self.object_ids)

    def read_hand_validity(
        self, annotation_idx: int, hand_type: HandType
    ) -> np.bool_:
        """Read official validity for one named hand.

        Parameters
        ----------
        annotation_idx : int
            Global row in ``metadata/frame_names``.
        hand_type : {"left", "right"}
            Intrinsic ARCTIC hand identity, never a numeric slot.
        """
        self.frame_name(annotation_idx)
        return np.bool_(
            self.frame_hand_valid[annotation_idx, _hand_index(hand_type)]
        )

    def read_joint_visibility(
        self, annotation_idx: int, hand_type: HandType
    ) -> NDArray[np.bool_]:
        """Read AmbiHand visibility in thumb-to-pinky, root-to-tip order."""
        return self._read_joint_visibility(
            self.frame_name(annotation_idx), _hand_name(hand_type)
        )

    def read_amb_finger_pose(
        self, annotation_idx: int, hand_type: HandType
    ) -> tuple[NDArray[np.float32], ...]:
        """Read five per-finger AmbiHand pose banks for one named hand."""
        return self._read_amb_finger_pose(
            self.frame_name(annotation_idx), _hand_name(hand_type)
        )

    def read_object_model(self, object_id: str) -> ArcticObjectModel:
        """Read and cache one canonical articulated object mesh."""
        if object_id not in self.object_ids:
            raise ValueError(f"Unknown ARCTIC object_id: {object_id!r}")
        if object_id not in self._object_model_cache:
            root = f"metadata/object_models/{object_id}"
            model = read_h5_tree(self.h5_handle, root)
            verts = np.asarray(model["verts"], dtype=np.float32).reshape(-1, 3)
            faces = np.asarray(model["faces"], dtype=np.int32).reshape(-1, 3)
            is_top = np.asarray(model["is_top"])
            if is_top.dtype != np.dtype(np.bool_) or is_top.shape != (len(verts),):
                raise ValueError(
                    f"{root}/is_top must be bool with shape ({len(verts)},), "
                    f"got {is_top.dtype} {is_top.shape}"
                )
            self._object_model_cache[object_id] = {
                "object_id": object_id,
                "verts": verts.copy(),
                "faces": faces.copy(),
                "is_top": is_top.copy(),
            }
        return self._object_model_cache[object_id]

    @abstractmethod
    def _read_ground_truth(self, frame_name: str) -> dict[str, Any]:
        """Read one physical-layout-specific native frame tree."""

    @abstractmethod
    def _read_joint_visibility(
        self, frame_name: str, hand_name: str
    ) -> NDArray[np.bool_]:
        """Read one physical-layout-specific visibility payload."""

    @abstractmethod
    def _read_amb_finger_pose(
        self, frame_name: str, hand_name: str
    ) -> tuple[NDArray[np.float32], ...]:
        """Read one physical-layout-specific finger-pose payload."""


class ArcticPackedGroundTruthReader(ArcticGroundTruthReader):
    """Read and decode the vector-packed ARCTIC GroundTruth layout."""

    def _read_ground_truth(self, frame_name: str) -> dict[str, Any]:
        if frame_name not in self.h5_handle:
            raise FileNotFoundError(f"Frame group {frame_name!r} is missing")
        return {
            "camera": unpack_arctic_camera_payload(
                np.asarray(self.h5_handle.read(f"{frame_name}/camera"))
            ),
            "hand_left": unpack_arctic_hand_payload(
                np.asarray(self.h5_handle.read(f"{frame_name}/hand_left"))
            ),
            "hand_right": unpack_arctic_hand_payload(
                np.asarray(self.h5_handle.read(f"{frame_name}/hand_right"))
            ),
            "obj": unpack_arctic_obj_payload(
                np.asarray(self.h5_handle.read(f"{frame_name}/obj"))
            ),
        }

    def _read_joint_visibility(
        self, frame_name: str, hand_name: str
    ) -> NDArray[np.bool_]:
        path = f"fromAmbiHand/{frame_name}/{hand_name}/annotations"
        payload = self.h5_handle.read(path, selection=slice(0, HAND_JVIS_SIZE))
        return _normalize_joint_visibility(payload)

    def _read_amb_finger_pose(
        self, frame_name: str, hand_name: str
    ) -> tuple[NDArray[np.float32], ...]:
        path = f"fromAmbiHand/{frame_name}/{hand_name}/annotations"
        payload = np.asarray(
            self.h5_handle.read(path, selection=slice(HAND_JVIS_SIZE, None)),
            dtype=np.float32,
        )
        return _unpack_finger_pose_payload(payload)


def open_arctic_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> ArcticGroundTruthReader:
    """Open the concrete reader matching an ARCTIC HDF5 physical layout."""
    annotation_path = Path(annotation_h5_path)
    if not annotation_path.is_file():
        raise FileNotFoundError(
            f"Missing ARCTIC GroundTruth HDF5: {annotation_path}"
        )
    with open_h5_readonly(annotation_path) as store:
        frame_names = _string_table(
            store.read("metadata/frame_names", asstr=True), "metadata/frame_names"
        )
        store.get_dataset(f"{frame_names[0]}/camera")
    return ArcticPackedGroundTruthReader(annotation_path, dataset_root)


def pack_arctic_camera_payload(camera: dict[str, Any]) -> ndarray:
    """Pack intrinsics then camera-to-world into one float32 vector."""
    return np.concatenate(
        [
            np.asarray(camera["intrinsics"], dtype=np.float32).reshape(3, 3).ravel(),
            np.asarray(camera["camera_to_world"], dtype=np.float32)
            .reshape(4, 4)
            .ravel(),
        ]
    ).astype(np.float32, copy=False)


def unpack_arctic_camera_payload(camera: ndarray) -> dict[str, ndarray]:
    """Unpack one 25-float camera vector into named calibration fields."""
    payload = np.asarray(camera, dtype=np.float32).reshape(CAMERA_PAYLOAD_SIZE)
    return {
        "intrinsics": payload[:CAMERA_INTRINSICS_SIZE].reshape(3, 3).copy(),
        "camera_to_world": payload[CAMERA_INTRINSICS_SIZE:].reshape(4, 4).copy(),
    }


def pack_arctic_hand_payload(hand: dict[str, Any]) -> ndarray:
    """Pack one DexYCB-shaped named hand into a 167-float vector."""
    return np.concatenate(
        [
            np.asarray([hand["is_right"]], dtype=np.float32),
            np.asarray(hand["joint2d"], dtype=np.float32).reshape(21, 2).ravel(),
            np.asarray(hand["joint3d"], dtype=np.float32).reshape(21, 3).ravel(),
            np.asarray(hand["mano_pose"], dtype=np.float32).reshape(48),
            np.asarray(hand["mano_shape"], dtype=np.float32).reshape(10),
            np.asarray(hand["mano_trans"], dtype=np.float32).reshape(3),
        ]
    ).astype(np.float32, copy=False)


def unpack_arctic_hand_payload(hand: ndarray) -> dict[str, Any]:
    """Unpack one 167-float vector into native named-hand fields."""
    payload = np.asarray(hand, dtype=np.float32).reshape(HAND_PAYLOAD_SIZE)
    offset = 0
    is_right = bool(round(float(payload[offset])))
    offset += HAND_IS_RIGHT_SIZE
    joint2d = payload[offset : offset + HAND_JOINT2D_SIZE].reshape(21, 2).copy()
    offset += HAND_JOINT2D_SIZE
    joint3d = payload[offset : offset + HAND_JOINT3D_SIZE].reshape(21, 3).copy()
    offset += HAND_JOINT3D_SIZE
    mano_pose = payload[offset : offset + HAND_MANO_POSE_SIZE].copy()
    offset += HAND_MANO_POSE_SIZE
    mano_shape = payload[offset : offset + HAND_MANO_SHAPE_SIZE].copy()
    offset += HAND_MANO_SHAPE_SIZE
    mano_trans = payload[offset : offset + HAND_MANO_TRANS_SIZE].copy()
    return {
        "is_right": is_right,
        "joint2d": joint2d,
        "joint3d": joint3d,
        "mano_pose": mano_pose,
        "mano_shape": mano_shape,
        "mano_trans": mano_trans,
    }


def pack_arctic_obj_payload(obj: dict[str, Any]) -> ndarray:
    """Pack object index and ``[top, bottom]`` transforms into 33 floats."""
    return np.concatenate(
        [
            np.asarray([obj["object_index"]], dtype=np.float32),
            np.asarray(obj["transforms"], dtype=np.float32).reshape(2, 4, 4).ravel(),
        ]
    ).astype(np.float32, copy=False)


def unpack_arctic_obj_payload(obj: ndarray) -> dict[str, Any]:
    """Unpack one 33-float articulated-object vector."""
    payload = np.asarray(obj, dtype=np.float32).reshape(OBJ_PAYLOAD_SIZE)
    return {
        "object_index": int(round(float(payload[0]))),
        "transforms": payload[1:].reshape(2, 4, 4).copy(),
    }


def pack_arctic_ambihand_payload(ambihand: dict[str, Any]) -> ndarray:
    """Pack visibility, five counts, and consecutive finger-pose banks."""
    finger_poses = ambihand["amb_finger_pose"]
    banks = [
        np.asarray(finger_poses[f"finger_{idx}"], dtype=np.float32).reshape(-1, 3, 3)
        for idx in range(NUM_FINGERS)
    ]
    counts = np.asarray([len(bank) for bank in banks], dtype=np.float32)
    parts = [
        np.asarray(ambihand["jvis"], dtype=np.float32).reshape(5, 4).ravel(),
        counts,
        *(bank.ravel() for bank in banks),
    ]
    return np.concatenate(parts).astype(np.float32, copy=False)


def unpack_arctic_ambihand_payload(
    payload: ndarray,
) -> tuple[NDArray[np.bool_], tuple[NDArray[np.float32], ...]]:
    """Unpack a complete visibility and variable-length finger payload."""
    values = np.asarray(payload, dtype=np.float32).reshape(-1)
    visibility = _normalize_joint_visibility(values[:HAND_JVIS_SIZE])
    finger_poses = _unpack_finger_pose_payload(values[HAND_JVIS_SIZE:])
    return visibility, finger_poses


def _unpack_finger_pose_payload(payload: ndarray) -> tuple[NDArray[np.float32], ...]:
    values = np.asarray(payload, dtype=np.float32).reshape(-1)
    raw_counts = values[:HAND_FINGER_COUNT_SIZE]
    counts = np.rint(raw_counts).astype(np.int64)
    if np.any(counts < 0) or not np.array_equal(raw_counts, counts):
        raise ValueError(
            "ARCTIC AmbiHand finger counts must be non-negative integers"
        )
    offset = HAND_FINGER_COUNT_SIZE
    banks = []
    for count in counts.tolist():
        size = int(count) * 3 * 3
        banks.append(values[offset : offset + size].reshape(int(count), 3, 3).copy())
        offset += size
    if offset != len(values):
        raise ValueError(
            "ARCTIC AmbiHand counts do not consume the packed pose payload"
        )
    return _normalize_amb_finger_pose(banks)


def _normalize_ground_truth(
    native: dict[str, Any], object_ids: tuple[str, ...]
) -> ArcticGroundTruth:
    obj = native["obj"]
    object_index = int(np.asarray(obj["object_index"]).item())
    if object_index < 0 or object_index >= len(object_ids):
        raise ValueError(f"ARCTIC object_index {object_index} is outside object_ids")
    return {
        "camera": _normalize_camera(native["camera"]),
        "hand_left": _normalize_hand(native["hand_left"]),
        "hand_right": _normalize_hand(native["hand_right"]),
        "obj": {
            "object_index": object_index,
            "object_id": object_ids[object_index],
            "transforms": np.asarray(obj["transforms"], dtype=np.float32)
            .reshape(2, 4, 4)
            .copy(),
        },
    }


def _normalize_camera(camera: dict[str, Any]) -> ArcticCameraGroundTruth:
    return {
        "intrinsics": np.asarray(camera["intrinsics"], dtype=np.float32)
        .reshape(3, 3)
        .copy(),
        "camera_to_world": np.asarray(camera["camera_to_world"], dtype=np.float32)
        .reshape(4, 4)
        .copy(),
    }


def _normalize_hand(hand: dict[str, Any]) -> ArcticHandGroundTruth:
    return {
        "is_right": bool(np.asarray(hand["is_right"]).item()),
        "joint2d": np.asarray(hand["joint2d"], dtype=np.float32)
        .reshape(NUM_JOINTS, 2)
        .copy(),
        "joint3d": np.asarray(hand["joint3d"], dtype=np.float32)
        .reshape(NUM_JOINTS, 3)
        .copy(),
        "mano_pose": np.asarray(hand["mano_pose"], dtype=np.float32)
        .reshape(MANO_POSE_DIM * 3)
        .copy(),
        "mano_shape": np.asarray(hand["mano_shape"], dtype=np.float32)
        .reshape(MANO_SHAPE_DIM)
        .copy(),
        "mano_trans": np.asarray(hand["mano_trans"], dtype=np.float32)
        .reshape(3)
        .copy(),
    }


def _normalize_joint_visibility(value: Any) -> NDArray[np.bool_]:
    return (
        np.asarray(value, dtype=np.bool_)
        .reshape(NUM_FINGERS, JOINTS_PER_FINGER)
        .copy()
    )


def _normalize_amb_finger_pose(value: Any) -> tuple[NDArray[np.float32], ...]:
    banks = tuple(value)
    if len(banks) != NUM_FINGERS:
        raise ValueError(
            f"ARCTIC AmbiHand payload requires five fingers, got {len(banks)}"
        )
    return tuple(
        np.asarray(bank, dtype=np.float32).reshape(-1, 3, 3).copy() for bank in banks
    )


def _hand_name(hand_type: HandType) -> str:
    _hand_index(hand_type)
    return f"hand_{hand_type}"


def _hand_index(hand_type: HandType) -> int:
    if hand_type not in _HAND_VALID_INDEX:
        raise ValueError(f"hand_type must be 'left' or 'right', got {hand_type!r}")
    return _HAND_VALID_INDEX[hand_type]


def _string_table(value: Any, path: str) -> tuple[str, ...]:
    array = np.asarray(value)
    if array.ndim != 1 or array.shape[0] == 0:
        raise ValueError(f"{path} must be a non-empty one-dimensional table")
    result = tuple(_as_str(item) for item in array.tolist())
    if any(not item for item in result) or len(set(result)) != len(result):
        raise ValueError(f"{path} must contain unique non-empty strings")
    return result


def _as_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)
