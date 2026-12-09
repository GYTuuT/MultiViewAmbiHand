"""Decode independent SHOW3D packed image rows with optional hands and object."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from common.utils.io import open_h5_readonly, read_h5_tree, read_image_rgb
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin

from .._base.index import read_string_table

__all__ = [
    "SHOW3DGroundTruthReader",
    "open_show3d_ground_truth_reader",
    "pack_show3d_hand_payload",
    "unpack_show3d_hand_payload",
]


def pack_show3d_hand_payload(hand: dict[str, Any]) -> NDArray[np.float32]:
    """Pack one native fit into 127 float32 values.

    Layout is side, accepted, confidence, natural-order camera joints (63),
    full MANO axis-angle pose (48), beta (10), camera wrist position (3).
    Distances are metres; fingers retain MANO parameter order and smplx tips.
    """
    return np.concatenate(
        (
            [hand["is_right"], hand["accepted"], hand["confidence"]],
            hand["joint3d"].reshape(-1),
            hand["mano_pose"],
            hand["mano_shape"],
            hand["mano_trans"],
        )
    ).astype(np.float32)


def unpack_show3d_hand_payload(payload: NDArray[np.float32]) -> dict[str, Any]:
    """Restore a builder-produced 127-value hand with camera-metric geometry."""
    return {
        "is_right": bool(payload[0]),
        "accepted": bool(payload[1]),
        "confidence": float(payload[2]),
        "joint3d": payload[3:66].reshape(21, 3).copy(),
        "mano_pose": payload[66:114].copy(),
        "mano_shape": payload[114:124].copy(),
        "mano_trans": payload[124:127].copy(),
    }


class SHOW3DGroundTruthReader(ProcessLocalH5HandleMixin):
    """Read global JPEG rows independently of model selection or augmentation.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        SHOW3D_GroundTruth_packed.h5, with all prepared image identities.
    dataset_root : str or pathlib.Path
        Prepared SHOW3D root used to resolve relative JPEG frame keys.

    Notes
    -----
    Handles open lazily per process. Native left fits use corrected shapedirs;
    tips are smplx vertices. A hand or object is None when its camera-space
    payload is unavailable. Source flags remain independent of that presence.
    World is a moving body-rig reference, not a static cross-frame world.
    """

    def __init__(
        self, annotation_h5_path: str | Path, dataset_root: str | Path
    ) -> None:
        super().__init__(annotation_h5_path)
        self.dataset_root = Path(dataset_root)
        with open_h5_readonly(annotation_h5_path) as store:
            self.frame_names = read_string_table(store, "metadata/frame_names")
            self.object_names = tuple(
                store.read("metadata/object_names", asstr=True)
            )
            self.view_names = read_string_table(store, "metadata/view_names")
            self.view_image_sizes_wh = store.read("metadata/view_image_sizes_wh")
            self.frame_indexmap = store.read("metadata/frame_indexmap")
            self.frame_timestamps_s = store.read("metadata/frame_timestamps_s")
            self.frame_agt_ids = store.read("metadata/frame_agt_ids")
            self.frame_image_valid = store.read("metadata/frame_image_valid")
            self.frame_camera_pose_valid = store.read(
                "metadata/frame_camera_pose_valid"
            )
            self.frame_hand_valid = store.read("metadata/frame_hand_valid")
            self.frame_object_valid = store.read("metadata/frame_object_valid")
            self.sequence_object_indices = store.read(
                "metadata/sequence_object_indices"
            )
            self.sequence_sampling_phases = store.read(
                "metadata/sequence_sampling_phases"
            )
            self.object_mesh_available = store.read("metadata/object_mesh_available")
        self._object_indices = {name: i for i, name in enumerate(self.object_names)}
        self._object_models: dict[str, dict[str, Any]] = {}

    def __len__(self) -> int:
        """Return the complete image-row count, including invalid observations."""
        return len(self.frame_names)

    def frame_name(self, annotation_idx: int) -> str:
        """Resolve a global annotation row, rejecting negative indexing."""
        if not 0 <= annotation_idx < len(self):
            raise IndexError(
                f"annotation_idx {annotation_idx} out of range [0, {len(self)})"
            )
        return self.frame_names[annotation_idx]

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve the original JPEG path without applying source validity."""
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read uint8 RGB (H,W,3), repeating the source grayscale channels."""
        return read_image_rgb(self.get_image_path(annotation_idx))

    def read_object_model(self, object_name: str) -> dict[str, Any] | None:
        """Read canonical metric geometry independently of per-frame pose.

        Parameters
        ----------
        object_name : str
            Alias in object_names; unknown aliases raise KeyError.

        Returns
        -------
        dict or None
            object_name, read-only float32 verts (V,3) in metres and int32
            faces (F,3). Known unavailable models return None. Arrays are
            cached per reader; callers must not mutate the returned mapping.
        """
        object_index = self._object_indices[object_name]
        if not self.object_mesh_available[object_index]:
            return None
        if object_name not in self._object_models:
            model = read_h5_tree(
                self.h5_handle, f"metadata/object_models/{object_name}"
            )
            vertices, faces = model["verts"], model["faces"]
            self._object_models[object_name] = {
                "object_name": object_name,
                "verts": vertices,
                "faces": faces,
            }
        result = self._object_models[object_name]
        result["verts"].setflags(write=False)
        result["faces"].setflags(write=False)
        return result

    def read_ground_truth(self, annotation_idx: int) -> dict[str, Any]:
        """Read native geometry and qualification without loading pixels.

        Parameters
        ----------
        annotation_idx : int
            Global row in frame_names, independent of selected local views.

        Returns
        -------
        dict
            camera holds float32 pixel intrinsics (3,3) and metric
            camera_to_world (4,4), plus image_size_wh, pose_valid, image_valid.
            hand_left/right are optional decoded fits; obj is optional
            object_index/name, confidence and object-to-camera transform (4,4).
            timestamp_s is float64 source time; agt_frame_id is source identity.
            hand_valid (2,) is model eligibility, object_valid is source status.
            object_name and object_mesh_available describe scene identity even
            when that image has no object pose. None scenes have no object_name.
            Invalid camera matrices remain inspectable but have no hand/obj.
        """
        name = self.frame_name(annotation_idx)
        store = self.h5_handle
        camera = np.asarray(store.read(f"{name}/camera"), np.float32)
        view_idx = self.frame_indexmap[annotation_idx, 1]
        sequence_idx = self.frame_indexmap[annotation_idx, 0]
        object_idx = self.sequence_object_indices[sequence_idx]
        result: dict[str, Any] = {
            "camera": {
                "intrinsics": camera[:9].reshape(3, 3).copy(),
                "camera_to_world": camera[9:].reshape(4, 4).copy(),
                "image_size_wh": self.view_image_sizes_wh[view_idx].copy(),
                "pose_valid": bool(self.frame_camera_pose_valid[annotation_idx]),
                "image_valid": bool(self.frame_image_valid[annotation_idx]),
            },
            "timestamp_s": float(self.frame_timestamps_s[annotation_idx]),
            "agt_frame_id": int(self.frame_agt_ids[annotation_idx]),
            "hand_valid": self.frame_hand_valid[annotation_idx].copy(),
            "object_valid": bool(self.frame_object_valid[annotation_idx]),
            "object_name": self.object_names[object_idx]
            if object_idx >= 0
            else None,
            "object_mesh_available": bool(
                object_idx >= 0 and self.object_mesh_available[object_idx]
            ),
        }
        for side in ("left", "right"):
            key = f"{name}/hand_{side}"
            result[f"hand_{side}"] = (
                unpack_show3d_hand_payload(store.read(key)) if key in store else None
            )
        key = f"{name}/obj"
        result["obj"] = None
        if key in store:
            payload = store.read(key)
            object_idx = int(payload[0])
            result["obj"] = {
                "object_index": object_idx,
                "object_name": self.object_names[object_idx],
                "confidence": float(payload[1]),
                "transform": payload[2:].reshape(4, 4).copy(),
            }
        return result


def open_show3d_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> SHOW3DGroundTruthReader:
    """Open a process-local SHOW3D reader; images and packed fits remain lazy."""
    return SHOW3DGroundTruthReader(annotation_h5_path, dataset_root)
