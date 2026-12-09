"""Read HOT3D train_aria bimanual GroundTruth artifacts."""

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
FISHEYE624_PARAM_SIZE = 15
CAMERA_PAYLOAD_SIZE = 49
HAND_PAYLOAD_SIZE = 206


class HOT3DCameraGroundTruth(TypedDict):
    """Frame-local physical FISHEYE624 camera calibration."""

    projection_params: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]
    t_device_from_camera: NDArray[np.float32]
    image_width: int
    image_height: int


class HOT3DCropCameraGroundTruth(TypedDict):
    """Per-hand GT-conditioned virtual pinhole crop camera."""

    camera_to_world: NDArray[np.float32]
    fov: float


class HOT3DHandGroundTruth(TypedDict):
    """One named hand in repository MANO and natural-joint semantics."""

    is_right: bool
    joint2d: NDArray[np.float32]
    joint3d: NDArray[np.float32]
    joint_valid: NDArray[np.bool_]
    mano_pose: NDArray[np.float32]
    mano_shape: NDArray[np.float32]
    mano_trans: NDArray[np.float32]
    crop_valid: bool
    crop_camera: HOT3DCropCameraGroundTruth


class HOT3DGroundTruth(TypedDict):
    """Layout-independent truth for one bimanual stream image row."""

    camera: HOT3DCameraGroundTruth
    bbox: NDArray[np.float32]
    hand_type_valid: bool
    hand_left: HOT3DHandGroundTruth
    hand_right: HOT3DHandGroundTruth


__all__ = [
    "CAMERA_PAYLOAD_SIZE",
    "FISHEYE624_PARAM_SIZE",
    "HAND_PAYLOAD_SIZE",
    "HOT3DCameraGroundTruth",
    "HOT3DCropCameraGroundTruth",
    "HOT3DGroundTruth",
    "HOT3DGroundTruthReader",
    "HOT3DHandGroundTruth",
    "HOT3DPackedGroundTruthReader",
    "MANO_POSE_DIM",
    "open_hot3d_ground_truth_reader",
    "pack_hot3d_camera_payload",
    "pack_hot3d_hand_payload",
    "unpack_hot3d_camera_payload",
    "unpack_hot3d_hand_payload",
]


class HOT3DGroundTruthReader(ProcessLocalH5HandleMixin, ABC):
    """Read one complete HOT3D GroundTruth HDF5 by global row index.

    The reader owns stable global frame identity, source-image resolution,
    and physical-layout normalization. Split membership, per-hand
    availability filtering, and model-frame transforms remain separate
    concerns.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact packed GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        HOT3D dataset root containing ``train_aria`` clip directories.

    Attributes
    ----------
    frame_names : tuple[str, ...]
        Dataset-root-relative image paths aligned with global rows.

    Notes
    -----
    Three-dimensional values use metres in OpenCV coordinates of the
    physical FISHEYE624 stream camera with the wrist root as the MANO
    translation origin; two-dimensional values use original source-image
    pixels through the FISHEYE624 projection. The per-hand virtual crop
    camera is a separate GT-conditioned pinhole stored beside the hand
    payload and is never a multiview-extrinsic authority. Joints come from
    repository MANO forward kinematics, so ``joint_valid`` marks derivation
    validity only and is not an occlusion-visibility mask.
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
        """Return the number of global stream image rows."""
        return len(self.frame_names)

    def frame_name(self, annotation_idx: int) -> str:
        """Return the semantic frame key for one global annotation row."""
        if annotation_idx < 0 or annotation_idx >= len(self):
            raise IndexError(
                f"annotation_idx {annotation_idx} out of range [0, {len(self)})"
            )
        return self.frame_names[annotation_idx]

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve one global row to its source stream image path."""
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read one source stream image as uint8 HWC RGB data.

        Grayscale mono streams decode to replicated three-channel data.
        """
        return read_image_rgb(self.get_image_path(annotation_idx))

    def read_ground_truth(self, annotation_idx: int) -> HOT3DGroundTruth:
        """Read layout-independent native truth for one global row."""
        return self._read_ground_truth(self.frame_name(annotation_idx))

    @abstractmethod
    def _read_ground_truth(self, frame_name: str) -> HOT3DGroundTruth:
        """Read and normalize one layout-specific frame payload."""


class HOT3DPackedGroundTruthReader(HOT3DGroundTruthReader):
    """Read packed camera and hand vectors from the bimanual artifact."""

    def _read_ground_truth(self, frame_name: str) -> HOT3DGroundTruth:
        return {
            "camera": unpack_hot3d_camera_payload(
                self.h5_handle.read(f"{frame_name}/camera")
            ),
            "bbox": _float_array(
                self.h5_handle.read(f"{frame_name}/bbox"), (4,), f"{frame_name}/bbox"
            ),
            "hand_type_valid": _bool_scalar(
                self.h5_handle.read(f"{frame_name}/hand_type_valid"),
                f"{frame_name}/hand_type_valid",
            ),
            "hand_left": unpack_hot3d_hand_payload(
                self.h5_handle.read(f"{frame_name}/hand_left")
            ),
            "hand_right": unpack_hot3d_hand_payload(
                self.h5_handle.read(f"{frame_name}/hand_right")
            ),
        }


def open_hot3d_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> HOT3DGroundTruthReader:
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
                raise ValueError(f"HOT3D artifact must contain {child} frame nodes")
        _require_frame_node(store, first_frame, "hand_left")
    return HOT3DPackedGroundTruthReader(annotation_path, dataset_root)


def pack_hot3d_camera_payload(camera: HOT3DCameraGroundTruth) -> NDArray[np.float32]:
    """Pack the physical camera calibration into the fixed 49-value payload."""
    return np.concatenate(
        (
            np.asarray(camera["projection_params"], dtype=np.float32).reshape(
                FISHEYE624_PARAM_SIZE
            ),
            np.asarray(camera["camera_to_world"], dtype=np.float32).reshape(16),
            np.asarray(camera["t_device_from_camera"], dtype=np.float32).reshape(16),
            np.asarray(
                [camera["image_width"], camera["image_height"]], dtype=np.float32
            ),
        )
    ).astype(np.float32, copy=False)


def unpack_hot3d_camera_payload(
    camera: NDArray[np.floating],
) -> HOT3DCameraGroundTruth:
    """Unpack a 49-value camera payload into named calibration fields."""
    payload = _float_array(camera, (CAMERA_PAYLOAD_SIZE,), "camera payload")
    return {
        "projection_params": payload[:15],
        "camera_to_world": payload[15:31].reshape(4, 4),
        "t_device_from_camera": payload[31:47].reshape(4, 4),
        "image_width": int(round(float(payload[47]))),
        "image_height": int(round(float(payload[48]))),
    }


def pack_hot3d_hand_payload(hand: HOT3DHandGroundTruth) -> NDArray[np.float32]:
    """Pack one hand into the fixed 206-value frame payload.

    The first 188 values share the ReInterHand/InterHand field layout so
    hand-pose consumers stay layout-compatible; the trailing values carry
    the GT-conditioned crop camera.
    """
    crop_camera = hand["crop_camera"]
    return np.concatenate(
        (
            np.asarray([hand["is_right"]], dtype=np.float32),
            np.asarray(hand["joint2d"], dtype=np.float32).reshape(42),
            np.asarray(hand["joint3d"], dtype=np.float32).reshape(63),
            np.asarray(hand["joint_valid"], dtype=np.float32).reshape(21),
            np.asarray(hand["mano_pose"], dtype=np.float32).reshape(48),
            np.asarray(hand["mano_shape"], dtype=np.float32).reshape(10),
            np.asarray(hand["mano_trans"], dtype=np.float32).reshape(3),
            np.asarray([hand["crop_valid"]], dtype=np.float32),
            np.asarray(crop_camera["camera_to_world"], dtype=np.float32).reshape(16),
            np.asarray([crop_camera["fov"]], dtype=np.float32),
        )
    ).astype(np.float32, copy=False)


def unpack_hot3d_hand_payload(hand: NDArray[np.floating]) -> HOT3DHandGroundTruth:
    """Unpack one fixed 206-value hand payload into named fields.

    ``crop_camera`` fields are zero when ``crop_valid`` is false; callers
    must not interpret them as a pose.
    """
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
        "crop_valid": _bool_scalar(payload[188], "hand payload crop_valid"),
        "crop_camera": {
            "camera_to_world": payload[189:205].reshape(4, 4),
            "fov": float(payload[205]),
        },
    }


def _float_array(
    value: object, shape: tuple[int, ...], path: str
) -> NDArray[np.float32]:
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{path} must have shape {shape}, got {array.shape}")
    return np.asarray(array, dtype=np.float32)


def _int_scalar(value: object, path: str) -> int:
    array = np.asarray(value)
    if array.shape != ():
        raise ValueError(f"{path} must be a scalar, got {array.shape}")
    return int(array.item())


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
