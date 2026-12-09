"""Read ReInterHand bimanual GroundTruth artifacts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from common.utils.io import H5ReadOnlyStore, open_h5_readonly, read_image_rgb
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin

NUM_JOINTS = 21
MANO_POSE_DIM = 16
MANO_POSE_SIZE = 48
MANO_SHAPE_SIZE = 10
CAMERA_PAYLOAD_SIZE = 25
HAND_PAYLOAD_SIZE = 188


class ReInterHandCameraGroundTruth(TypedDict):
    """Frame-local camera calibration for camera-coordinate hand truth."""

    intrinsics: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


class ReInterHandHandGroundTruth(TypedDict):
    """One named hand in repository MANO and natural-joint semantics."""

    is_right: bool
    joint2d: NDArray[np.float32]
    joint3d: NDArray[np.float32]
    joint_valid: NDArray[np.bool_]
    mano_pose: NDArray[np.float32]
    mano_shape: NDArray[np.float32]
    mano_trans: NDArray[np.float32]


class ReInterHandGroundTruth(TypedDict):
    """Layout-independent truth for one bimanual image leaf."""

    camera: ReInterHandCameraGroundTruth
    bbox: NDArray[np.float32]
    hand_type_valid: bool
    hand_left: ReInterHandHandGroundTruth
    hand_right: ReInterHandHandGroundTruth


__all__ = [
    "CAMERA_PAYLOAD_SIZE",
    "HAND_PAYLOAD_SIZE",
    "MANO_POSE_DIM",
    "ReInterHandCameraGroundTruth",
    "ReInterHandGroundTruth",
    "ReInterHandGroundTruthReader",
    "ReInterHandHandGroundTruth",
    "ReInterHandPackedGroundTruthReader",
    "open_reinterhand_ground_truth_reader",
    "pack_reinterhand_camera_payload",
    "pack_reinterhand_hand_payload",
    "unpack_reinterhand_camera_payload",
    "unpack_reinterhand_hand_payload",
]


class ReInterHandGroundTruthReader(ProcessLocalH5HandleMixin, ABC):
    """Read one complete ReInterHand GroundTruth HDF5 by global row index.

    The reader owns stable global frame identity, source-image resolution,
    and physical-layout normalization. Split membership and model-frame
    transforms remain separate concerns.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact packed GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        ReInterHand root containing the ``m--*`` capture directories.

    Attributes
    ----------
    frame_names : tuple[str, ...]
        Dataset-root-relative image paths aligned with global rows.

    Notes
    -----
    Three-dimensional values use metres in OpenCV camera coordinates with
    the wrist root as the MANO translation origin. Two-dimensional values
    and intrinsics use original source-image pixels. Joints come from
    repository MANO forward kinematics, not from the official ``orig_fits``
    keypoints, so ``joint_valid`` marks derivation validity only and is not
    an occlusion-visibility mask.
    """

    def __init__(
        self, annotation_h5_path: str | Path, dataset_root: str | Path
    ) -> None:
        annotation_path = Path(annotation_h5_path)
        with open_h5_readonly(annotation_path) as store:
            frame_names = _read_string_table(store, "metadata/frame_names")
        self.dataset_root = Path(dataset_root)
        self.frame_names = frame_names
        super().__init__(annotation_path)

    def __len__(self) -> int:
        """Return the number of global image-leaf rows."""
        return len(self.frame_names)

    def frame_name(self, annotation_idx: int) -> str:
        """Return the semantic frame key for one global annotation row."""
        if annotation_idx < 0 or annotation_idx >= len(self):
            raise IndexError(
                f"annotation_idx {annotation_idx} out of range [0, {len(self)})"
            )
        return self.frame_names[annotation_idx]

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve one global row to its source RGB image path."""
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read one source RGB image as uint8 HWC data."""
        return read_image_rgb(self.get_image_path(annotation_idx))

    def read_ground_truth(self, annotation_idx: int) -> ReInterHandGroundTruth:
        """Read layout-independent native truth for one global row."""
        return self._read_ground_truth(self.frame_name(annotation_idx))

    @abstractmethod
    def _read_ground_truth(self, frame_name: str) -> ReInterHandGroundTruth:
        """Read and normalize one layout-specific frame payload."""


class ReInterHandPackedGroundTruthReader(ReInterHandGroundTruthReader):
    """Read packed camera and hand vectors from the bimanual artifact."""

    def _read_ground_truth(self, frame_name: str) -> ReInterHandGroundTruth:
        return {
            "camera": unpack_reinterhand_camera_payload(
                self.h5_handle.read(f"{frame_name}/camera")
            ),
            "bbox": _float_array(
                self.h5_handle.read(f"{frame_name}/bbox"), (4,), f"{frame_name}/bbox"
            ),
            "hand_type_valid": _bool_scalar(
                self.h5_handle.read(f"{frame_name}/hand_type_valid"),
                f"{frame_name}/hand_type_valid",
            ),
            "hand_left": unpack_reinterhand_hand_payload(
                self.h5_handle.read(f"{frame_name}/hand_left")
            ),
            "hand_right": unpack_reinterhand_hand_payload(
                self.h5_handle.read(f"{frame_name}/hand_right")
            ),
        }


def open_reinterhand_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> ReInterHandGroundTruthReader:
    """Open the packed reader for a bimanual artifact."""
    annotation_path = Path(annotation_h5_path)
    with open_h5_readonly(annotation_path) as store:
        frame_names = _read_string_table(store, "metadata/frame_names")
        first_frame = frame_names[0]
        store.get_dataset(f"{first_frame}/camera")
        for child in (
            "camera",
            "bbox",
            "hand_type_valid",
            "hand_left",
            "hand_right",
        ):
            if f"{first_frame}/{child}" not in store:
                raise ValueError(
                    f"ReInterHand artifact must contain {child} frame nodes"
                )
        _require_frame_node(store, first_frame, "hand_left")
    return ReInterHandPackedGroundTruthReader(annotation_path, dataset_root)


def pack_reinterhand_camera_payload(
    intrinsics: NDArray[np.floating], camera_to_world: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Pack camera calibration into the fixed 25-value frame payload."""
    return np.concatenate(
        (
            np.asarray(intrinsics, dtype=np.float32).reshape(9),
            np.asarray(camera_to_world, dtype=np.float32).reshape(16),
        )
    ).astype(np.float32, copy=False)


def unpack_reinterhand_camera_payload(
    camera: NDArray[np.floating],
) -> ReInterHandCameraGroundTruth:
    """Unpack a 25-value camera payload into named matrices."""
    payload = _float_array(camera, (CAMERA_PAYLOAD_SIZE,), "camera payload")
    return {
        "intrinsics": payload[:9].reshape(3, 3),
        "camera_to_world": payload[9:25].reshape(4, 4),
    }


def pack_reinterhand_hand_payload(
    hand: ReInterHandHandGroundTruth,
) -> NDArray[np.float32]:
    """Pack one hand into the fixed 188-value frame payload."""
    return np.concatenate(
        (
            np.asarray([hand["is_right"]], dtype=np.float32),
            np.asarray(hand["joint2d"], dtype=np.float32).reshape(42),
            np.asarray(hand["joint3d"], dtype=np.float32).reshape(63),
            np.asarray(hand["joint_valid"], dtype=np.float32).reshape(21),
            np.asarray(hand["mano_pose"], dtype=np.float32).reshape(48),
            np.asarray(hand["mano_shape"], dtype=np.float32).reshape(10),
            np.asarray(hand["mano_trans"], dtype=np.float32).reshape(3),
        )
    ).astype(np.float32, copy=False)


def unpack_reinterhand_hand_payload(
    hand: NDArray[np.floating],
) -> ReInterHandHandGroundTruth:
    """Unpack one fixed 188-value hand payload into named fields."""
    payload = _float_array(hand, (HAND_PAYLOAD_SIZE,), "hand payload")
    return {
        "is_right": _bool_scalar(payload[0], "hand payload is_right"),
        "joint2d": payload[1:43].reshape(NUM_JOINTS, 2),
        "joint3d": payload[43:106].reshape(NUM_JOINTS, 3),
        "joint_valid": _bool_array(
            payload[106:127], (NUM_JOINTS,), "hand payload joint_valid"
        ),
        "mano_pose": payload[127:175].reshape(MANO_POSE_SIZE),
        "mano_shape": payload[175:185].reshape(MANO_SHAPE_SIZE),
        "mano_trans": payload[185:188].reshape(3),
    }


def _float_array(
    value: object, shape: tuple[int, ...], path: str
) -> NDArray[np.float32]:
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{path} must have shape {shape}, got {array.shape}")
    return np.asarray(array, dtype=np.float32)


def _bool_scalar(value: object, path: str) -> bool:
    array = np.asarray(value)
    if array.shape != ():
        raise ValueError(f"{path} must be a scalar, got {array.shape}")
    scalar = array.item()
    if scalar not in (0, 1, False, True):
        raise ValueError(f"{path} must be binary, got {scalar!r}")
    return bool(scalar)


def _bool_array(
    value: object, shape: tuple[int, ...], path: str
) -> NDArray[np.bool_]:
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{path} must have shape {shape}, got {array.shape}")
    if not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{path} must contain only binary values")
    return np.asarray(array, dtype=np.bool_)


def _read_string_table(store: H5ReadOnlyStore, path: str) -> tuple[str, ...]:
    values = np.asarray(store.read(path, asstr=True))
    if values.ndim != 1 or values.shape[0] == 0:
        raise ValueError(f"{path} must be a non-empty one-dimensional string table")
    result = tuple(str(value) for value in values.tolist())
    if len(set(result)) != len(result):
        raise ValueError(f"{path} must not contain duplicate frame names")
    return result


def _require_frame_node(store: H5ReadOnlyStore, frame_name: str, child: str) -> None:
    path = f"{frame_name}/{child}"
    store.get_dataset(path)
