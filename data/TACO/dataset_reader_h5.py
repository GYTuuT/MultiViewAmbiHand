"""Read TACO image-leaf ground truth, named hands and canonical objects."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from common.utils.io import open_h5_readonly, read_h5_tree, read_image_rgb
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin

from .._base.index import read_string_table

__all__ = [
    "TACOCameraGroundTruth",
    "TACOHandGroundTruth",
    "TACOObjectModel",
    "TACOGroundTruth",
    "TACOGroundTruthReader",
    "TACOObjectGroundTruth",
    "open_taco_ground_truth_reader",
    "pack_taco_camera_payload",
    "unpack_taco_camera_payload",
    "pack_taco_hand_payload",
    "unpack_taco_hand_payload",
    "pack_taco_obj_payload",
    "unpack_taco_obj_payload",
]


class TACOCameraGroundTruth(TypedDict):
    """Pixel intrinsics (3,3) and metric camera-to-world transform (4,4)."""

    intrinsics: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


class TACOHandGroundTruth(TypedDict):
    """Native MANO side, natural camera-space joints and full axis-angle pose."""

    is_right: bool
    joint3d: NDArray[np.float32]
    mano_pose: NDArray[np.float32]
    mano_shape: NDArray[np.float32]
    mano_trans: NDArray[np.float32]


class TACOObjectModel(TypedDict):
    """Canonical metric vertices (V,3) and int32 triangle indices (F,3)."""

    object_id: str
    verts: NDArray[np.float32]
    faces: NDArray[np.int32]


class TACOObjectGroundTruth(TypedDict):
    """Aligned object identities and object-to-camera poses for one image."""

    object_indices: NDArray[np.int64]
    object_ids: tuple[str, ...]
    transforms: NDArray[np.float32]
    roles: tuple[str, ...]


class TACOGroundTruth(TypedDict):
    """OpenCV camera-space truth with metric natural-order named hand joints."""

    camera: TACOCameraGroundTruth
    hand_left: TACOHandGroundTruth
    hand_right: TACOHandGroundTruth
    obj: TACOObjectGroundTruth


def pack_taco_camera_payload(camera: TACOCameraGroundTruth) -> NDArray[np.float32]:
    """Encode one source camera for the TACO packed image leaf.

    Parameters
    ----------
    camera : TACOCameraGroundTruth
        Pixel intrinsics (3,3) and camera-to-world (4,4), with metres for
        translation. These are produced from the release calibration files.

    Returns
    -------
    numpy.ndarray
        Float32 (25,), row-major K followed by camera-to-world.

    Raises
    ------
    ValueError
        If source calibration contains non-finite values.
    """
    payload = np.concatenate(
        (
            np.asarray(camera["intrinsics"], np.float32).reshape(9),
            np.asarray(camera["camera_to_world"], np.float32).reshape(16),
        )
    )
    if not np.isfinite(payload).all():
        raise ValueError("Non-finite TACO source camera")
    return payload


def unpack_taco_camera_payload(
    payload: NDArray[np.float32],
) -> TACOCameraGroundTruth:
    """Restore camera fields without retaining HDF5 buffer references.

    Parameters
    ----------
    payload : numpy.ndarray
        Builder-owned float32 (25,), row-major K then camera-to-world.

    Returns
    -------
    TACOCameraGroundTruth
        Independent float32 intrinsics (3,3) in pixels and camera-to-world
        (4,4), with metric translation.
    """
    return {
        "intrinsics": payload[:9].reshape(3, 3).copy(),
        "camera_to_world": payload[9:].reshape(4, 4).copy(),
    }


def pack_taco_hand_payload(hand: TACOHandGroundTruth) -> NDArray[np.float32]:
    """Encode a native hand without changing its shape or pose convention.

    Parameters
    ----------
    hand : TACOHandGroundTruth
        Native is_right; natural-order camera joints (21,3) in metres;
        full axis-angle pose (48,) in radians, beta (10,), wrist (3,) in
        metres. The left shape basis remains unchanged.

    Returns
    -------
    numpy.ndarray
        Float32 (125,), side, joints, pose, shape, then translation.

    Raises
    ------
    ValueError
        If source hand geometry or MANO parameters contain non-finite values.
    """
    payload = np.concatenate(
        (
            np.asarray([hand["is_right"]], np.float32),
            np.asarray(hand["joint3d"], np.float32).reshape(63),
            np.asarray(hand["mano_pose"], np.float32).reshape(48),
            np.asarray(hand["mano_shape"], np.float32).reshape(10),
            np.asarray(hand["mano_trans"], np.float32).reshape(3),
        )
    )
    if not np.isfinite(payload).all():
        raise ValueError("Non-finite TACO source hand")
    return payload


def unpack_taco_hand_payload(payload: NDArray[np.float32]) -> TACOHandGroundTruth:
    """Restore a named native hand from one packed image leaf.

    Parameters
    ----------
    payload : numpy.ndarray
        Builder-owned float32 (125,), side, joints, pose, beta, translation.

    Returns
    -------
    TACOHandGroundTruth
        Bool native side and independent float32 arrays: natural joints
        (21,3), full axis-angle pose (48,), shape (10,), wrist (3,).
        Geometry is in OpenCV camera metres and rotations in radians.
    """
    return {
        "is_right": bool(payload[0]),
        "joint3d": payload[1:64].reshape(21, 3).copy(),
        "mano_pose": payload[64:112].copy(),
        "mano_shape": payload[112:122].copy(),
        "mano_trans": payload[122:].reshape(3).copy(),
    }


def pack_taco_obj_payload(
    object_indices: NDArray[np.int64], transforms: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Pack the two role-ordered TACO objects into one float32 vector.

    Parameters
    ----------
    object_indices : numpy.ndarray
        Tool and target indices into metadata/object_ids, shape (2,), int64.
        Identical model IDs in both roles remain two tracked instances.
    transforms : numpy.ndarray
        Tool/target object-local to camera matrices, (2,4,4), in metres.

    Returns
    -------
    numpy.ndarray
        Float32 (34,): two indices followed by two flattened transforms.
    """
    return np.concatenate(
        (object_indices.astype(np.float32), transforms.reshape(-1))
    )


def unpack_taco_obj_payload(payload: NDArray[np.float32]) -> dict[str, Any]:
    """Restore tool/target identity and camera-space poses from one frame.

    Parameters
    ----------
    payload : numpy.ndarray
        Builder-owned float32 vector, shape (34,).

    Returns
    -------
    dict
        object_indices (2,) int64 and transforms (2,4,4) float32, tool first.
    """
    return {
        "object_indices": payload[:2].astype(np.int64),
        "transforms": payload[2:].reshape(2, 4, 4).copy(),
    }


class TACOGroundTruthReader(ProcessLocalH5HandleMixin):
    """Access global image rows independently of local selection and transforms.

    The process-local H5 handle opens lazily. Native hand geometry uses the
    unmodified left MANO shape basis and manopth side-specific fingertips.
    Camera-to-world identifies one of the four fixed exocentric cameras.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Complete TACO_GroundTruth_packed.h5 file.
    dataset_root : str or pathlib.Path
        Root containing images/exo/ JPEG paths.

    Attributes
    ----------
    frame_names : tuple[str, ...]
        Global JPEG keys; annotation_idx addresses this table.
    object_ids : tuple[str, ...]
        Canonical model IDs; tool and target roles may reference the same ID.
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
        self._object_models: dict[str, TACOObjectModel] = {}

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
        """Read a global row's uint8 RGB image with shape (376,512,3)."""
        return read_image_rgb(self.get_image_path(annotation_idx))

    def read_ground_truth(self, annotation_idx: int) -> TACOGroundTruth:
        """Decode one global row's camera, named hands and tool/target poses.

        Parameters
        ----------
        annotation_idx : int
            Global row in metadata/frame_names, independent of local selection.

        Returns
        -------
        TACOGroundTruth
            Camera intrinsics (3,3), camera_to_world (4,4); each hand has
            joint3d (21,3) in natural order, full axis-angle mano_pose (48,),
            mano_shape (10,), wrist mano_trans (3,), and is_right. Geometry
            is float32 in OpenCV camera coordinates and metres. Object IDs
            align with tool/target object-to-camera transforms (2,4,4).
        """
        name = self.frame_name(annotation_idx)
        store = self.h5_handle
        obj = unpack_taco_obj_payload(store.read(f"{name}/obj"))
        obj["object_ids"] = tuple(self.object_ids[i] for i in obj["object_indices"])
        obj["roles"] = ("tool", "target")
        return {
            "camera": unpack_taco_camera_payload(store.read(f"{name}/camera")),
            "hand_left": unpack_taco_hand_payload(store.read(f"{name}/hand_left")),
            "hand_right": unpack_taco_hand_payload(store.read(f"{name}/hand_right")),
            "obj": cast(TACOObjectGroundTruth, obj),
        }

    def read_object_model(self, object_id: str) -> TACOObjectModel:
        """Read and cache a metric object-local triangular mesh.

        Parameters
        ----------
        object_id : str
            Identity in metadata/object_ids, also used by read_ground_truth.

        Returns
        -------
        TACOObjectModel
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


def open_taco_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> TACOGroundTruthReader:
    """Open the packed TACO reader; image decoding remains lazy.

    Parameters
    ----------
    annotation_h5_path, dataset_root : str or pathlib.Path
        Annotation file and the root used to resolve its JPEG frame keys.

    Returns
    -------
    TACOGroundTruthReader
        Global-row reader with a process-local HDF5 handle.
    """
    return TACOGroundTruthReader(annotation_h5_path, dataset_root)
