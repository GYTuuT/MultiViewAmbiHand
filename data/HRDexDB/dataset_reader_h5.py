"""Decode the calibrated single-hand HRDexDB packed HDF5."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from common.utils.io import (
    ProcessLocalH5HandleMixin,
    open_h5_readonly,
    read_image_rgb,
)

from .._base.index import read_string_table

__all__ = ["HRDexDBGroundTruthReader", "open_hrdexdb_ground_truth_reader"]

PACKED_NAME = "HRDexDB_GroundTruth_packed.h5"
JPEG_DIRECTORY = "human_jpeg_1024x768_15fps_q90"
IMAGE_HW = (768, 1024)
EXO_VIEWS = ("22645026", "22684210", "22684737", "23028333", "23029839")
SOURCE_FPS = 30
FRAME_STRIDE = 2

_HAND_JOINT2D = slice(1, 43)
_HAND_JOINT3D = slice(43, 106)
_HAND_POSE = slice(106, 154)
_HAND_SHAPE = slice(154, 164)
_HAND_WRIST = slice(164, 167)


class _Camera(TypedDict):
    intrinsics: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


class _Hand(TypedDict):
    is_right: bool
    joint2d: NDArray[np.float32]
    joint3d: NDArray[np.float32]
    mano_pose: NDArray[np.float32]
    mano_shape: NDArray[np.float32]
    mano_trans: NDArray[np.float32]


class _Object(TypedDict):
    object_id: str
    object_to_camera: NDArray[np.float32]


class _GroundTruth(TypedDict):
    camera: _Camera
    hand: _Hand
    obj: _Object


class _ObjectModel(TypedDict):
    source_path: str
    verts: NDArray[np.float32]
    faces: NDArray[np.int32]


def pack_hand_payload(joint2d, joint3d, mano_pose, mano_shape):
    """Pack camera-space right-hand arrays with matching leading frame axes."""
    payload = np.empty((*joint3d.shape[:-2], _HAND_WRIST.stop), dtype=np.float32)
    payload[..., 0] = 1
    payload[..., _HAND_JOINT2D] = joint2d.reshape(*payload.shape[:-1], 42)
    payload[..., _HAND_JOINT3D] = joint3d.reshape(*payload.shape[:-1], 63)
    payload[..., _HAND_POSE] = mano_pose.reshape(*payload.shape[:-1], 48)
    payload[..., _HAND_SHAPE] = mano_shape
    payload[..., _HAND_WRIST] = joint3d[..., 0, :]
    return payload


class HRDexDBGroundTruthReader(ProcessLocalH5HandleMixin):
    """Address native observations by their global JPEG rows.

    Calibration is shared by sequence and view. Images live under the
    prepared JPEG root and HDF5 access uses a process-local read-only handle.

    Parameters
    ----------
    annotation_h5_path : str or Path
        Packed HRDexDB annotation file.
    dataset_root : str or Path
        Prepared JPEG root against which frame keys are resolved.
    """

    def __init__(self, annotation_h5_path: str | Path, dataset_root: str | Path):
        super().__init__(annotation_h5_path)
        self.dataset_root = Path(dataset_root)
        with open_h5_readonly(annotation_h5_path) as store:
            self.frame_names = read_string_table(store, "metadata/frame_names")
            self.object_ids = read_string_table(store, "metadata/object_ids")
            self._frame_indexmap = np.asarray(store.read("metadata/frame_indexmap"))
            self._cameras = np.asarray(
                store.read("metadata/camera"), dtype=np.float32
            )

    def __len__(self) -> int:
        return len(self.frame_names)

    def frame_name(self, annotation_idx: int) -> str:
        """Return the JPEG key for one nonnegative global annotation row."""
        if not 0 <= annotation_idx < len(self):
            raise IndexError(
                f"HRDexDB annotation row {annotation_idx} outside [0, {len(self)})"
            )
        return self.frame_names[annotation_idx]

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve a global row against the prepared JPEG root."""
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read a global row's uint8 RGB image with shape (768, 1024, 3)."""
        return read_image_rgb(self.get_image_path(annotation_idx))

    def read_ground_truth(self, annotation_idx: int) -> _GroundTruth:
        """Decode the native camera, hand and object geometry for a JPEG.

        Parameters
        ----------
        annotation_idx : int
            Global annotation row, independent of index subsets.

        Returns
        -------
        dict
            JPEG intrinsics and camera-to-world transform, natural-order
            joints in pixels and OpenCV camera metres, full MANO axis-angle
            and betas with camera-space wrist translation, and an object ID
            and object-to-camera transform in metres.
        """
        name = self.frame_name(annotation_idx)
        sequence_idx, view_idx, _ = self._frame_indexmap[annotation_idx]
        camera = self._cameras[sequence_idx, view_idx].copy()
        store = self.h5_handle
        hand = store.read(f"{name}/hand")
        obj = store.read(f"{name}/obj")
        return {
            "camera": {
                "intrinsics": camera[:9].reshape(3, 3),
                "camera_to_world": camera[9:].reshape(4, 4),
            },
            "hand": {
                "is_right": bool(hand[0]),
                "joint2d": hand[_HAND_JOINT2D].reshape(21, 2),
                "joint3d": hand[_HAND_JOINT3D].reshape(21, 3),
                "mano_pose": hand[_HAND_POSE],
                "mano_shape": hand[_HAND_SHAPE],
                "mano_trans": hand[_HAND_WRIST],
            },
            "obj": {
                "object_id": self.object_ids[int(obj[0])],
                "object_to_camera": obj[1:].reshape(4, 4),
            },
        }

    def read_object_model(self, object_id: str) -> _ObjectModel:
        """Read one shared canonical mesh independently of frame geometry.

        Parameters
        ----------
        object_id : str
            Canonical ID provided by the frame's object annotation.

        Returns
        -------
        dict
            Source-relative OBJ path, float32 vertices in canonical metres
            with shape (Nv, 3), and zero-based int32 face indices (Nf, 3).
        """
        path = f"metadata/object_models/{object_id}"
        store = self.h5_handle
        return {
            "source_path": store.read(f"{path}/source_path", asstr=True),
            "verts": store.read(f"{path}/verts"),
            "faces": store.read(f"{path}/faces"),
        }


def open_hrdexdb_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> HRDexDBGroundTruthReader:
    """Open a global-row reader with lazy RGB decoding.

    Parameters
    ----------
    annotation_h5_path, dataset_root : str or Path
        Packed annotations and their prepared JPEG root.

    Returns
    -------
    HRDexDBGroundTruthReader
        Reader using the native observation coordinate and identity contracts.
    """
    return HRDexDBGroundTruthReader(annotation_h5_path, dataset_root)
