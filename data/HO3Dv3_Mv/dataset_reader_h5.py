"""Read global HO3Dv3-Mv ground truth and shared source RGB images.

The readers expose the complete row order stored by ``metadata/frame_names``.
Split membership, subsets, and multiview grouping belong to
:mod:`data.HO3Dv3_Mv.dataset_index`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

from common.utils.io import (
    H5ReadOnlyStore,
    open_h5_readonly,
    read_h5_tree,
    read_image_rgb,
)
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin

from ..HO3Dv3.dataset_reader_h5 import (
    unpack_ho3dv3_camera_payload,
    unpack_ho3dv3_obj_payload,
    unpack_ho3dv3_train_hand_payload,
)

NUM_JOINTS = 21
MANO_POSE_DIM = 16
MANO_SHAPE_DIM = 10


class Ho3dv3MvCameraGroundTruth(TypedDict):
    """Frame-local camera calibration in the current camera coordinate frame."""

    intrinsics: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


class Ho3dv3MvHandGroundTruth(TypedDict):
    """Frame-local native hand annotations."""

    is_right: bool
    mano_pose: NDArray[np.float32]
    mano_shape: NDArray[np.float32]
    mano_trans: NDArray[np.float32]
    joint3d: NDArray[np.float32]


class Ho3dv3MvObjectGroundTruth(TypedDict):
    """Frame-local YCB identities and object-to-camera transforms."""

    ycb_ids: NDArray[np.int32]
    transforms: NDArray[np.float32]


class Ho3dv3MvYcbModel(TypedDict):
    """Canonical object-local YCB mesh stored in the annotation artifact."""

    name: str
    verts: NDArray[np.float32]
    faces: NDArray[np.int32]


class Ho3dv3MvGroundTruth(TypedDict):
    """Storage-layout-independent native ground truth for one frame."""

    camera: Ho3dv3MvCameraGroundTruth
    hand: Ho3dv3MvHandGroundTruth
    obj: Ho3dv3MvObjectGroundTruth


__all__ = [
    "MANO_POSE_DIM",
    "Ho3dv3MvCameraGroundTruth",
    "Ho3dv3MvGroundTruth",
    "Ho3dv3MvGroundTruthReader",
    "Ho3dv3MvHandGroundTruth",
    "Ho3dv3MvObjectGroundTruth",
    "Ho3dv3MvPackedGroundTruthReader",
    "Ho3dv3MvYcbModel",
    "open_ho3dv3_mv_ground_truth_reader",
]


class Ho3dv3MvGroundTruthReader(ProcessLocalH5HandleMixin, ABC):
    """Read one complete HO3Dv3-Mv GroundTruth HDF5 by global row index.

    HO3Dv3-Mv shares its physical RGB root with HO3Dv3, but its annotation
    rows, split views, and five-camera identities remain dataset-owned. Keeping
    native payload reads at this boundary lets packed artifacts
    expose one logical contract without coupling storage to sampling policy.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact packed HO3Dv3-Mv GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        HO3Dv3 root containing the RGB paths in ``metadata/frame_names``.

    Attributes
    ----------
    frame_names : tuple[str, ...]
        Global frame keys aligned with ``annotation_idx``.

    Notes
    -----
    ``annotation_idx`` always addresses the complete HDF5 metadata row order.
    Native 3D values use OpenCV camera coordinates and metres.
    """

    def __init__(
        self, annotation_h5_path: str | Path, dataset_root: str | Path
    ) -> None:
        annotation_path = Path(annotation_h5_path)
        if not annotation_path.is_file():
            raise FileNotFoundError(
                f"Missing HO3Dv3-Mv GroundTruth HDF5: {annotation_path}"
            )

        with open_h5_readonly(annotation_path) as store:
            frame_names = _read_string_table(store, "metadata/frame_names")

        self.dataset_root = Path(dataset_root)
        self.frame_names = frame_names
        self._ycb_model_cache: dict[int, Ho3dv3MvYcbModel] = {}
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
        """Resolve the shared source RGB for one global annotation row."""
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
            RGB source image. Shape: (H, W, 3). Dtype: uint8.
        """
        return read_image_rgb(self.get_image_path(annotation_idx))

    def read_ground_truth(self, annotation_idx: int) -> Ho3dv3MvGroundTruth:
        """Read normalized native ground truth without loading the RGB image."""
        return self._read_ground_truth(self.frame_name(annotation_idx))

    def read_ycb_model(self, ycb_id: int) -> Ho3dv3MvYcbModel:
        """Read and cache one canonical YCB object mesh.

        Parameters
        ----------
        ycb_id : int
            Dataset-local integer identity stored in the frame payload.

        Returns
        -------
        Ho3dv3MvYcbModel
            Object-local vertices and triangular faces.
        """
        if ycb_id not in self._ycb_model_cache:
            native = read_h5_tree(self.h5_handle, f"metadata/ycb_models/{ycb_id}")
            self._ycb_model_cache[ycb_id] = {
                "name": str(native.get("name", ycb_id)),
                "verts": np.asarray(native["verts"], dtype=np.float32).reshape(
                    -1, 3
                ),
                "faces": np.asarray(native["faces"], dtype=np.int32).reshape(-1, 3),
            }
        return self._ycb_model_cache[ycb_id]

    @abstractmethod
    def _read_ground_truth(self, frame_name: str) -> Ho3dv3MvGroundTruth:
        """Read and normalize one physical-layout-specific frame payload."""


class Ho3dv3MvPackedGroundTruthReader(Ho3dv3MvGroundTruthReader):
    """Read vector-packed HO3Dv3-Mv frame payloads."""

    def _read_ground_truth(self, frame_name: str) -> Ho3dv3MvGroundTruth:
        if frame_name not in self.h5_handle:
            raise FileNotFoundError(f"Frame group {frame_name!r} is missing")
        camera = unpack_ho3dv3_camera_payload(
            np.asarray(self.h5_handle.read(f"{frame_name}/camera"), dtype=np.float32)
        )
        hand = unpack_ho3dv3_train_hand_payload(
            np.asarray(self.h5_handle.read(f"{frame_name}/hand"), dtype=np.float32)
        )
        obj = unpack_ho3dv3_obj_payload(
            np.asarray(self.h5_handle.read(f"{frame_name}/obj"), dtype=np.float32)
        )
        return _normalize_ground_truth({"camera": camera, "hand": hand, "obj": obj})


def open_ho3dv3_mv_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> Ho3dv3MvGroundTruthReader:
    """Open the packed GroundTruth reader.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact packed GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        HO3Dv3 root used to resolve shared source RGB paths.

    Returns
    -------
    Ho3dv3MvGroundTruthReader
        Packed GroundTruth reader.
    """
    annotation_path = Path(annotation_h5_path)
    if not annotation_path.is_file():
        raise FileNotFoundError(
            f"Missing HO3Dv3-Mv GroundTruth HDF5: {annotation_path}"
        )
    with open_h5_readonly(annotation_path) as store:
        frame_names = _read_string_table(store, "metadata/frame_names")
        store.get_dataset(f"{frame_names[0]}/camera")

    return Ho3dv3MvPackedGroundTruthReader(annotation_path, dataset_root)


def _normalize_ground_truth(native: dict[str, Any]) -> Ho3dv3MvGroundTruth:
    camera = native["camera"]
    hand = native["hand"]
    obj = native["obj"]
    return {
        "camera": {
            "intrinsics": np.asarray(camera["intrinsics"], dtype=np.float32).reshape(
                3, 3
            ),
            "camera_to_world": np.asarray(
                camera["camera_to_world"], dtype=np.float32
            ).reshape(4, 4),
        },
        "hand": {
            "is_right": bool(hand["is_right"]),
            "mano_pose": np.asarray(hand["mano_pose"], dtype=np.float32).reshape(
                MANO_POSE_DIM * 3
            ),
            "mano_shape": np.asarray(hand["mano_shape"], dtype=np.float32).reshape(
                MANO_SHAPE_DIM
            ),
            "mano_trans": np.asarray(hand["mano_trans"], dtype=np.float32).reshape(
                3
            ),
            "joint3d": np.asarray(hand["joint3d"], dtype=np.float32).reshape(
                NUM_JOINTS, 3
            ),
        },
        "obj": {
            "ycb_ids": np.asarray(obj["ycb_ids"], dtype=np.int32).reshape(-1),
            "transforms": np.asarray(obj["transforms"], dtype=np.float32).reshape(
                -1, 4, 4
            ),
        },
    }


def _read_string_table(store: H5ReadOnlyStore, path: str) -> tuple[str, ...]:
    values = np.asarray(store.read(path, asstr=True))
    if values.ndim != 1 or values.shape[0] == 0:
        raise ValueError(f"{path} must be a non-empty one-dimensional string table")
    result = tuple(_as_str(value) for value in values.tolist())
    if any(not value for value in result):
        raise ValueError(f"{path} must not contain empty strings")
    return result


def _as_str(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)
