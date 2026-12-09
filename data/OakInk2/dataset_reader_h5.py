"""Read OakInk2 image-leaf ground truth, named hands and canonical objects."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from common.utils.io import open_h5_readonly, read_h5_tree, read_image_rgb
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin

from .._base.index import read_string_table
from ..OakInk.dataset_reader_h5 import (
    OakInkCameraGroundTruth,
    OakInkHandGroundTruth,
    OakInkObjectModel,
    unpack_oakink_camera_payload,
    unpack_oakink_hand_payload,
)

__all__ = [
    "OakInk2GroundTruth",
    "OakInk2GroundTruthReader",
    "OakInk2ObjectGroundTruth",
    "open_oakink2_ground_truth_reader",
    "pack_oakink2_obj_payload",
    "unpack_oakink2_obj_payload",
]


class OakInk2ObjectGroundTruth(TypedDict):
    """Aligned object identities and object-to-camera poses for one image."""

    object_indices: NDArray[np.int64]
    object_ids: tuple[str, ...]
    transforms: NDArray[np.float32]


class OakInk2GroundTruth(TypedDict):
    """OpenCV camera-space truth, with metric natural-order hand joints."""

    camera: OakInkCameraGroundTruth
    hand_left: OakInkHandGroundTruth
    hand_right: OakInkHandGroundTruth
    obj: OakInk2ObjectGroundTruth


def pack_oakink2_obj_payload(
    object_indices: NDArray[np.int64], transforms: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Pack aligned object indices and poses without fixing object cardinality.

    Parameters
    ----------
    object_indices : numpy.ndarray
        Indices into metadata/object_ids. Shape: (K,). Dtype: int64.
    transforms : numpy.ndarray
        Object-local to OpenCV-camera transforms in metres. Shape: (K,4,4).

    Returns
    -------
    numpy.ndarray
        Float32 vector containing K, K indices, then 16K transform values.
        Shape: (1+17K,). This is also the reader's physical object contract.
    """
    return np.concatenate(
        (
            np.asarray([len(object_indices)], dtype=np.float32),
            object_indices.astype(np.float32),
            transforms.reshape(-1),
        )
    )


def unpack_oakink2_obj_payload(payload: NDArray[np.float32]) -> dict[str, Any]:
    """Restore the count-prefixed object axis from one packed frame vector.

    Parameters
    ----------
    payload : numpy.ndarray
        Builder-produced float32 vector, shape (1+17K,).

    Returns
    -------
    dict
        object_indices (K,) int64 and transforms (K,4,4) float32.
    """
    count = int(payload[0])
    return {
        "object_indices": payload[1 : 1 + count].astype(np.int64),
        "transforms": payload[1 + count :].reshape(count, 4, 4).copy(),
    }


class OakInk2GroundTruthReader(ProcessLocalH5HandleMixin):
    """Access global image rows independently of local selection and transforms.

    The process-local H5 handle opens lazily. Native hand geometry uses the
    unmodified left MANO shape basis and manopth side-specific fingertips.
    Camera-to-world is frame-local, including for the moving ego camera.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Complete OakInk2_GroundTruth_packed.h5 file.
    dataset_root : str or pathlib.Path
        Root containing data/<sequence>/<serial>/<fid>.jpg.

    Attributes
    ----------
    frame_names : tuple[str, ...]
        Global JPEG keys; annotation_idx addresses this table.
    object_ids : tuple[str, ...]
        Canonical model identities, including independently tracked parts.
    image_size : numpy.ndarray
        Original [width,height] in pixels, shape (2,), int64.
    """

    def __init__(
        self, annotation_h5_path: str | Path, dataset_root: str | Path
    ) -> None:
        super().__init__(annotation_h5_path)
        self.dataset_root = Path(dataset_root)
        with open_h5_readonly(annotation_h5_path) as store:
            self.frame_names = read_string_table(store, "metadata/frame_names")
            self.object_ids = read_string_table(store, "metadata/object_ids")
            self.image_size = np.asarray(store.read("metadata/image_size"), np.int64)
        self._object_models: dict[str, OakInkObjectModel] = {}

    def __len__(self) -> int:
        """Return the complete number of JPEG annotation rows."""
        return len(self.frame_names)

    def frame_name(self, annotation_idx: int) -> str:
        """Resolve a global annotation row to its dataset-relative JPEG key."""
        if annotation_idx < 0 or annotation_idx >= len(self):
            raise IndexError(
                f"annotation_idx {annotation_idx} out of range [0, {len(self)})"
            )
        return self.frame_names[annotation_idx]

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve a global annotation row to its original JPEG path."""
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read a global row's uint8 RGB image with shape (480,848,3)."""
        return read_image_rgb(self.get_image_path(annotation_idx))

    def read_ground_truth(self, annotation_idx: int) -> OakInk2GroundTruth:
        """Decode one global row's camera, named hands and variable object set.

        Parameters
        ----------
        annotation_idx : int
            Global row in metadata/frame_names, independent of local selection.

        Returns
        -------
        OakInk2GroundTruth
            Camera intrinsics (3,3), camera_to_world (4,4); each hand has
            joint3d (21,3) in natural order, full axis-angle mano_pose (48,),
            mano_shape (10,), wrist mano_trans (3,), and is_right. Geometry
            is float32 in OpenCV camera coordinates and metres. Object IDs
            align with object-to-camera transforms (K,4,4).
        """
        name = self.frame_name(annotation_idx)
        store = self.h5_handle
        obj = unpack_oakink2_obj_payload(store.read(f"{name}/obj"))
        obj["object_ids"] = tuple(self.object_ids[i] for i in obj["object_indices"])
        return {
            "camera": cast(
                OakInkCameraGroundTruth,
                unpack_oakink_camera_payload(store.read(f"{name}/camera")),
            ),
            "hand_left": cast(
                OakInkHandGroundTruth,
                unpack_oakink_hand_payload(store.read(f"{name}/hand_left")),
            ),
            "hand_right": cast(
                OakInkHandGroundTruth,
                unpack_oakink_hand_payload(store.read(f"{name}/hand_right")),
            ),
            "obj": cast(OakInk2ObjectGroundTruth, obj),
        }

    def read_object_model(self, object_id: str) -> OakInkObjectModel:
        """Read and cache a metric object-local triangular mesh.

        Parameters
        ----------
        object_id : str
            Identity in metadata/object_ids, also used by read_ground_truth.

        Returns
        -------
        OakInkObjectModel
            object_id, float32 verts (V,3) and int32 faces (F,3). No centring,
            scaling or material changes are applied. Cached arrays are shared
            by subsequent calls and should be treated as read-only.
        """
        if object_id not in self._object_models:
            model = read_h5_tree(
                self.h5_handle, f"metadata/object_models/{object_id}"
            )
            self._object_models[object_id] = {
                "object_id": object_id,
                "verts": model["verts"],
                "faces": model["faces"],
            }
        return self._object_models[object_id]


def open_oakink2_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> OakInk2GroundTruthReader:
    """Open the packed OakInk2 reader; image decoding remains lazy.

    Parameters
    ----------
    annotation_h5_path, dataset_root : str or pathlib.Path
        Annotation file and the root used to resolve its JPEG frame keys.

    Returns
    -------
    OakInk2GroundTruthReader
        Global-row reader with a process-local HDF5 handle.
    """
    return OakInk2GroundTruthReader(annotation_h5_path, dataset_root)
