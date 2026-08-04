"""Read global DexYCB ground truth and source RGB images.

The readers in this module expose the global row order stored by
``metadata/frame_names``. Dataset splits, sampling policies, and sequence or
multiview grouping belong to :mod:`data.DexYCB.dataset_index`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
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
HAND_IS_RIGHT_SIZE = 1
HAND_JOINT2D_SIZE = 21 * 2
HAND_JOINT3D_SIZE = 21 * 3
HAND_MANO_POSE_SIZE = 48
HAND_MANO_SHAPE_SIZE = 10
HAND_MANO_TRANS_SIZE = 3
HAND_JVIS_SIZE = 5 * 4
HAND_FINGER_COUNT_SIZE = 5
OBJECT_TRANSFORM_SIZE = 4 * 4

NUM_JOINTS = 21
NUM_FINGERS = 5
JOINTS_PER_FINGER = 4
MANO_POSE_DIM = 16
MANO_SHAPE_DIM = 10


class DexycbCameraGroundTruth(TypedDict):
    """Frame-local camera annotations."""

    intrinsics: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


class DexycbHandGroundTruth(TypedDict):
    """Frame-local native hand annotations."""

    is_right: bool
    joint2d: NDArray[np.float32]
    joint3d: NDArray[np.float32]
    mano_pose: NDArray[np.float32]
    mano_shape: NDArray[np.float32]
    mano_trans: NDArray[np.float32]


class DexycbObjectGroundTruth(TypedDict):
    """Frame-local YCB object identities and object-to-camera transforms."""

    ycb_ids: NDArray[np.int32]
    transforms: NDArray[np.float32]


class DexycbGroundTruth(TypedDict):
    """Storage-layout-independent native ground truth for one DexYCB frame."""

    camera: DexycbCameraGroundTruth
    hand: DexycbHandGroundTruth
    obj: DexycbObjectGroundTruth


__all__ = [
    "HAND_FINGER_COUNT_SIZE",
    "MANO_POSE_DIM",
    "DexycbCameraGroundTruth",
    "DexycbHandGroundTruth",
    "DexycbObjectGroundTruth",
    "DexycbGroundTruth",
    "DexycbGroundTruthReader",
    "DexycbCompactGroundTruthReader",
    "DexycbPackedGroundTruthReader",
    "is_dexycb_compact_layout",
    "open_dexycb_ground_truth_reader",
    "unpack_dexycb_camera_payload",
    "unpack_dexycb_hand_payload",
    "unpack_dexycb_obj_payload",
]


class DexycbGroundTruthReader(ProcessLocalH5HandleMixin, ABC):
    """Read one complete DexYCB GroundTruth HDF5 file by global row index.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact compact or packed GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        DexYCB root containing the RGB paths stored in ``metadata/frame_names``.

    Attributes
    ----------
    frame_names : tuple[str, ...]
        Global frame group keys aligned with ``annotation_idx``.

    Notes
    -----
    ``annotation_idx`` always denotes a row in the complete HDF5 metadata. It is
    independent of train, validation, or test membership. Native ground truth,
    AmbiHand visibility, AmbiHand pose banks, and RGB are separate reads.
    """

    def __init__(
        self, annotation_h5_path: str | Path, dataset_root: str | Path
    ) -> None:
        annotation_path = Path(annotation_h5_path)
        if not annotation_path.is_file():
            raise FileNotFoundError(
                f"Missing DexYCB GroundTruth HDF5: {annotation_path}"
            )

        with open_h5_readonly(annotation_path) as store:
            frame_names = _str_tuple(store.read("metadata/frame_names", asstr=True))

        self.dataset_root = Path(dataset_root)
        self.frame_names = frame_names
        super().__init__(annotation_path)

    def __len__(self) -> int:
        """Return the number of global annotation rows."""
        return len(self.frame_names)

    def frame_name(self, annotation_idx: int) -> str:
        """Return the frame group key for one global annotation row."""
        if annotation_idx < 0 or annotation_idx >= len(self):
            raise IndexError(
                f"annotation_idx {annotation_idx} out of range [0, {len(self)})"
            )
        return self.frame_names[annotation_idx]

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve the source RGB path for one global annotation row."""
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read one source image as an RGB uint8 HWC array.

        Parameters
        ----------
        annotation_idx : int
            Global row in ``metadata/frame_names``.

        Returns
        -------
        numpy.ndarray
            RGB image. Shape: (H, W, 3). Dtype: uint8.

        Raises
        ------
        FileNotFoundError
            If OpenCV cannot read the resolved image path.
        """
        image_path = self.get_image_path(annotation_idx)
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read DexYCB image: {image_path}")
        return np.asarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)

    def read_ground_truth(self, annotation_idx: int) -> DexycbGroundTruth:
        """Read normalized native ground truth without AmbiHand annotations.

        Parameters
        ----------
        annotation_idx : int
            Global row in ``metadata/frame_names``.

        Returns
        -------
        DexycbGroundTruth
            Layout-independent camera, hand, and object annotations.
        """
        return self._read_ground_truth(self.frame_name(annotation_idx))

    def read_joint_visibility(self, annotation_idx: int) -> NDArray[np.bool_]:
        """Read AmbiHand finger-joint visibility for one global row.

        Parameters
        ----------
        annotation_idx : int
            Global row in ``metadata/frame_names``.

        Returns
        -------
        numpy.ndarray
            Visibility in thumb-to-pinky, root-to-tip order.
            Shape: (5, 4). Dtype: bool.
        """
        return self._read_joint_visibility(self.frame_name(annotation_idx))

    def read_amb_finger_pose(
        self, annotation_idx: int
    ) -> tuple[NDArray[np.float32], ...]:
        """Read AmbiHand per-finger pose hypothesis banks.

        Parameters
        ----------
        annotation_idx : int
            Global row in ``metadata/frame_names``.

        Returns
        -------
        tuple[numpy.ndarray, ...]
            Five pose banks in thumb-to-pinky order. Each bank has shape
            ``(H_i, 3, 3)`` and dtype float32.
        """
        return self._read_amb_finger_pose(self.frame_name(annotation_idx))

    @abstractmethod
    def _read_ground_truth(self, frame_name: str) -> DexycbGroundTruth:
        """Read and normalize one physical-layout-specific frame payload."""

    @abstractmethod
    def _read_joint_visibility(self, frame_name: str) -> NDArray[np.bool_]:
        """Read one physical-layout-specific visibility payload."""

    @abstractmethod
    def _read_amb_finger_pose(
        self, frame_name: str
    ) -> tuple[NDArray[np.float32], ...]:
        """Read one physical-layout-specific finger-pose payload."""


class DexycbCompactGroundTruthReader(DexycbGroundTruthReader):
    """Read the field-oriented DexYCB GroundTruth layout."""

    def _read_ground_truth(self, frame_name: str) -> DexycbGroundTruth:
        if frame_name not in self.h5_handle:
            raise FileNotFoundError(f"Frame group {frame_name!r} is missing")

        native = read_h5_tree(self.h5_handle, frame_name)
        return _normalize_ground_truth(native)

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


class DexycbPackedGroundTruthReader(DexycbGroundTruthReader):
    """Read and decode the vector-packed DexYCB GroundTruth layout."""

    def _read_ground_truth(self, frame_name: str) -> DexycbGroundTruth:
        if frame_name not in self.h5_handle:
            raise FileNotFoundError(f"Frame group {frame_name!r} is missing")

        camera = unpack_dexycb_camera_payload(
            np.asarray(self.h5_handle.read(f"{frame_name}/camera"), dtype=np.float32)
        )
        hand = unpack_dexycb_hand_payload(
            np.asarray(self.h5_handle.read(f"{frame_name}/hand"), dtype=np.float32)
        )
        obj = unpack_dexycb_obj_payload(
            np.asarray(self.h5_handle.read(f"{frame_name}/obj"), dtype=np.float32)
        )
        return _normalize_ground_truth({"camera": camera, "hand": hand, "obj": obj})

    def _read_joint_visibility(self, frame_name: str) -> NDArray[np.bool_]:
        path = f"fromAmbiHand/{frame_name}/annotations"
        payload = self.h5_handle.read(path, selection=slice(0, HAND_JVIS_SIZE))
        return _normalize_joint_visibility(payload)

    def _read_amb_finger_pose(
        self, frame_name: str
    ) -> tuple[NDArray[np.float32], ...]:
        path = f"fromAmbiHand/{frame_name}/annotations"
        payload = np.asarray(
            self.h5_handle.read(path, selection=slice(HAND_JVIS_SIZE, None)),
            dtype=np.float32,
        )
        return _unpack_dexycb_finger_pose_payload(payload)


def is_dexycb_compact_layout(store: H5ReadOnlyStore, frame_name: str) -> bool:
    """Determine the DexYCB physical layout from one frame payload.

    Compact GroundTruth stores camera fields below a group, while packed
    GroundTruth stores the camera block as one dataset. Deriving the layout from
    that payload keeps parsing independent of writer-stamped labels.

    Parameters
    ----------
    store : H5ReadOnlyStore
        Open DexYCB GroundTruth store.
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


def open_dexycb_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> DexycbGroundTruthReader:
    """Open the concrete reader matching the physical frame payload.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact DexYCB GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        Root used to resolve source RGB frame names.

    Returns
    -------
    DexycbGroundTruthReader
        Concrete compact or packed reader.
    """
    annotation_path = Path(annotation_h5_path)
    if not annotation_path.is_file():
        raise FileNotFoundError(
            f"Missing DexYCB GroundTruth HDF5: {annotation_path}"
        )
    with open_h5_readonly(annotation_path) as store:
        frame_names = _str_tuple(store.read("metadata/frame_names", asstr=True))
        is_compact = is_dexycb_compact_layout(store, frame_names[0])

    reader_type: type[DexycbGroundTruthReader] = (
        DexycbCompactGroundTruthReader
        if is_compact
        else DexycbPackedGroundTruthReader
    )
    return reader_type(annotation_path, dataset_root)


def unpack_dexycb_camera_payload(camera: ndarray) -> dict[str, ndarray]:
    """Unpack frame-local camera intrinsics and camera-to-world transform."""
    camera = np.asarray(camera, dtype=np.float32)
    offset = 0
    intrinsics = camera[offset : offset + CAMERA_INTRINSICS_SIZE].reshape(3, 3)
    offset += CAMERA_INTRINSICS_SIZE
    camera_to_world = camera[offset : offset + CAMERA_TO_WORLD_SIZE].reshape(4, 4)
    return {
        "intrinsics": intrinsics.copy(),
        "camera_to_world": camera_to_world.copy(),
    }


def unpack_dexycb_hand_payload(hand: ndarray) -> dict[str, Any]:
    """Unpack one packed native hand vector into logical annotation fields."""
    hand = np.asarray(hand, dtype=np.float32)
    offset = 0
    is_right = bool(round(float(hand[offset])))
    offset += HAND_IS_RIGHT_SIZE
    joint2d = hand[offset : offset + HAND_JOINT2D_SIZE].reshape(21, 2).copy()
    offset += HAND_JOINT2D_SIZE
    joint3d = hand[offset : offset + HAND_JOINT3D_SIZE].reshape(21, 3).copy()
    offset += HAND_JOINT3D_SIZE
    mano_pose = hand[offset : offset + HAND_MANO_POSE_SIZE].copy()
    offset += HAND_MANO_POSE_SIZE
    mano_shape = hand[offset : offset + HAND_MANO_SHAPE_SIZE].copy()
    offset += HAND_MANO_SHAPE_SIZE
    mano_trans = hand[offset : offset + HAND_MANO_TRANS_SIZE].copy()
    return {
        "is_right": is_right,
        "joint2d": joint2d,
        "joint3d": joint3d,
        "mano_pose": mano_pose,
        "mano_shape": mano_shape,
        "mano_trans": mano_trans,
    }


def unpack_dexycb_obj_payload(obj: ndarray) -> dict[str, Any]:
    """Unpack frame-local YCB IDs and homogeneous object transforms."""
    obj = np.asarray(obj, dtype=np.float32)
    obj_count = int(round(float(obj[0])))
    ids_start = 1
    transforms_start = ids_start + obj_count
    transforms_size = obj_count * OBJECT_TRANSFORM_SIZE
    return {
        "ycb_ids": np.rint(obj[ids_start:transforms_start]).astype(np.int32),
        "transforms": obj[transforms_start : transforms_start + transforms_size]
        .reshape(obj_count, 4, 4)
        .copy(),
    }


def _unpack_dexycb_finger_pose_payload(
    payload: ndarray,
) -> tuple[NDArray[np.float32], ...]:
    """Unpack finger counts and pose banks after the packed visibility block."""
    payload = np.asarray(payload, dtype=np.float32)
    offset = 0
    finger_counts = np.rint(
        payload[offset : offset + HAND_FINGER_COUNT_SIZE]
    ).astype(np.int64)
    offset += HAND_FINGER_COUNT_SIZE

    finger_poses = []
    for finger_count in finger_counts.tolist():
        size = int(finger_count) * 3 * 3
        finger_pose = payload[offset : offset + size].reshape(
            int(finger_count), 3, 3
        )
        finger_poses.append(finger_pose.copy())
        offset += size
    return _normalize_amb_finger_pose(finger_poses)


def _normalize_ground_truth(native: dict[str, Any]) -> DexycbGroundTruth:
    return {
        "camera": _normalize_camera(native["camera"]),
        "hand": _normalize_hand(native["hand"]),
        "obj": _normalize_object(native["obj"]),
    }


def _normalize_camera(camera: dict[str, Any]) -> DexycbCameraGroundTruth:
    return {
        "intrinsics": np.asarray(camera["intrinsics"], dtype=np.float32)
        .reshape(3, 3)
        .copy(),
        "camera_to_world": np.asarray(camera["camera_to_world"], dtype=np.float32)
        .reshape(4, 4)
        .copy(),
    }


def _normalize_hand(hand: dict[str, Any]) -> DexycbHandGroundTruth:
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


def _normalize_object(obj: dict[str, Any]) -> DexycbObjectGroundTruth:
    ycb_ids = np.asarray(obj["ycb_ids"], dtype=np.int32).reshape(-1).copy()
    transforms = (
        np.asarray(obj["transforms"], dtype=np.float32).reshape(-1, 4, 4).copy()
    )
    if len(ycb_ids) != len(transforms):
        raise ValueError(
            "DexYCB object IDs and transforms must have the same leading size"
        )
    return {"ycb_ids": ycb_ids, "transforms": transforms}


def _normalize_joint_visibility(joint_visibility: Any) -> NDArray[np.bool_]:
    return (
        np.asarray(joint_visibility, dtype=np.bool_)
        .reshape(NUM_FINGERS, JOINTS_PER_FINGER)
        .copy()
    )


def _normalize_amb_finger_pose(finger_poses: Any) -> tuple[NDArray[np.float32], ...]:
    finger_poses = tuple(finger_poses)
    if len(finger_poses) != NUM_FINGERS:
        raise ValueError(
            f"DexYCB AmbiHand payload requires {NUM_FINGERS} fingers, "
            f"got {len(finger_poses)}"
        )
    return tuple(
        np.asarray(finger_pose, dtype=np.float32).reshape(-1, 3, 3).copy()
        for finger_pose in finger_poses
    )


def _str_tuple(value: Any) -> tuple[str, ...]:
    array = np.asarray(value)
    return tuple(_as_str(item) for item in array.reshape(-1).tolist())


def _as_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)
