"""Read EgoEMG JPEGs, bilateral MANO fits, calibration, and object meshes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from common.utils.io.cross_filesystem import read_image_rgb
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin
from common.utils.io.h5_store import open_h5_readonly

from .._base.index import (
    freeze_bool,
    freeze_int32,
    freeze_int64,
    read_identity_metadata,
    read_string_table,
)
from ..OakInk.dataset_reader_h5 import unpack_oakink_hand_payload
from .frame_ops import project_native

__all__ = ["EgoEMGGroundTruthReader", "open_egoemg_ground_truth_reader"]

PACKED_NAME = "EgoEMG_GroundTruth_packed.h5"
HAND_SIDES = {"left": 0, "right": 1}
FRAME_CLOCK_FIELDS = (
    "frame_target_timestamps_us",
    "frame_camera_timestamps_us",
    "frame_mocap_timestamps_us",
)


class EgoEMGGroundTruthReader(ProcessLocalH5HandleMixin):
    """Access the original three-view image observations by global H5 row.

    Parameters
    ----------
    annotation_h5_path : str or Path
        Packed GroundTruth file holding the global JPEG identity table.
    dataset_root : str or Path
        Root from which the H5 JPEG keys are resolved.

    Notes
    -----
    Per-image payloads and object meshes are lazy. A missing V1 object pose
    shares a frame with a known capture identity and a metric mesh.
    """

    def __init__(
        self, annotation_h5_path: str | Path, dataset_root: str | Path
    ) -> None:
        super().__init__(annotation_h5_path)
        self.dataset_root = Path(dataset_root)
        identity = read_identity_metadata(
            self.annotation_h5_path, "view_names", "EgoEMG"
        )
        self.frame_names = identity.frame_names
        self.frame_indexmap = identity.frame_indexmap
        self.sequence_names = identity.sequence_names
        self.view_names = identity.view_names
        with open_h5_readonly(self.annotation_h5_path) as store:
            self.session_names = read_string_table(store, "metadata/session_names")
            self.sequence_subject_ids = read_string_table(
                store, "metadata/sequence_subject_ids"
            )
            self.sequence_session_indices = freeze_int64(
                store.read("metadata/sequence_session_indices")
            )
            self.sequence_start_timestamps_us = freeze_int64(
                store.read("metadata/sequence_start_timestamps_us")
            )
            self.sequence_object_instance_ids = read_string_table(
                store, "metadata/sequence_object_instance_ids"
            )
            self.sequence_object_indices = freeze_int64(
                store.read("metadata/sequence_object_indices")
            )
            self.object_ids = read_string_table(store, "metadata/object_ids")
            self.object_names = read_string_table(store, "metadata/object_names")
            self.asset_ids = read_string_table(store, "metadata/asset_ids")
            self.object_asset_indices = freeze_int64(
                store.read("metadata/object_asset_indices")
            )
            self.output_fps = int(store.read("metadata/output_fps"))
            self.frame_clocks_us = {
                key: freeze_int64(store.read(f"metadata/{key}"))
                for key in FRAME_CLOCK_FIELDS
            }
            self.frame_camera_continuity_segments = freeze_int32(
                store.read("metadata/frame_camera_continuity_segments")
            )
            self.frame_source_camera_rows = freeze_int64(
                store.read("metadata/frame_source_camera_rows")
            )
            self.frame_source_video_ordinals = freeze_int64(
                store.read("metadata/frame_source_video_ordinals")
            )
            self.frame_mocap_rows = freeze_int64(
                store.read("metadata/frame_mocap_rows")
            )
            self.frame_hand_native_valid = freeze_bool(
                store.read("metadata/frame_hand_native_valid")
            )
            self.frame_hand_quality_pass = freeze_bool(
                store.read("metadata/frame_hand_quality_pass")
            )
            self.frame_hand_valid = freeze_bool(
                store.read("metadata/frame_hand_valid")
            )
            self.frame_fit_residual_mm = store.read("metadata/frame_fit_residual_mm")
            self.frame_fit_residual_mm.setflags(write=False)
            self.frame_object_valid = freeze_bool(
                store.read("metadata/frame_object_valid")
            )
            self._calibration = store.to_dict("metadata/camera_calibration")
            for views in self._calibration.values():
                for entry in views.values():
                    for value in entry.values():
                        if isinstance(value, np.ndarray):
                            value.setflags(write=False)
        self._object_indices = {
            name: idx for idx, name in enumerate(self.object_ids)
        }
        self._object_models: dict[str, dict[str, Any]] = {}
        self._object_cache_pid = os.getpid()

    def __len__(self) -> int:
        return len(self.frame_names)

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["_object_models"] = {}
        return state

    def frame_name(self, annotation_idx: int) -> str:
        """Resolve a nonnegative global row to its root-relative JPEG key."""
        if not 0 <= annotation_idx < len(self):
            raise IndexError(f"EgoEMG annotation row out of range: {annotation_idx}")
        return self.frame_names[annotation_idx]

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve the original JPEG for a global annotation row."""
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read original uint8 (H,W,3) RGB pixels without rectification."""
        return read_image_rgb(self.get_image_path(annotation_idx))

    def read_object_model(self, object_id: str) -> dict[str, Any]:
        """Read the canonical mesh bound to a capture object identity.

        Parameters
        ----------
        object_id : str
            Global capture object ID from a frame or ``object_ids``.

        Returns
        -------
        dict
            ``asset_id``, original relative ``source_path``, read-only
            ``verts`` (V,3) in metres, and read-only ``faces`` (F,3).
        """
        asset_id = self.asset_ids[
            self.object_asset_indices[self._object_indices[object_id]]
        ]
        pid = os.getpid()
        if pid != self._object_cache_pid:
            self._object_models.clear()
            self._object_cache_pid = pid
        if asset_id not in self._object_models:
            model = self.h5_handle.to_dict(f"metadata/object_models/{asset_id}")
            model["verts"].setflags(write=False)
            model["faces"].setflags(write=False)
            self._object_models[asset_id] = model
        return {"asset_id": asset_id, **self._object_models[asset_id]}

    def read_ground_truth(self, annotation_idx: int) -> dict[str, Any]:
        """Read the original-image geometry and source provenance of one row.

        Parameters
        ----------
        annotation_idx : int
            Global JPEG row, independent of any local index selection.

        Returns
        -------
        dict
            Original calibration and OpenCV transforms in ``camera``. Each
            named hand is optional and holds natural-order camera joints (21,3)
            in metres, distorted JPEG points (21,2), full root-first MANO
            pose (48,), beta (10,), and camera wrist (3,). Target, camera and
            mocap timestamps are UTC microseconds. ``obj`` is an optional
            asset-to-camera matrix with a separate ``object_pose_valid`` flag.
        """
        name = self.frame_name(annotation_idx)
        seq_idx, view_idx, _ = self.frame_indexmap[annotation_idx]
        session = self.session_names[self.sequence_session_indices[seq_idx]]
        device = self.view_names[view_idx]
        object_idx = self.sequence_object_indices[seq_idx]
        store = self.h5_handle
        key = store.get_group(name)
        camera_to_world = np.asarray(key["camera"]).reshape(4, 4)
        calibration = self._calibration[session][device]
        clocks = {
            field.removeprefix("frame_").replace("timestamps", "timestamp"): int(
                values[annotation_idx]
            )
            for field, values in self.frame_clocks_us.items()
        }
        result: dict[str, Any] = {
            "camera": {
                **calibration,
                "camera_to_world": camera_to_world,
                "world_to_camera": np.linalg.inv(camera_to_world),
            },
            **clocks,
            "frame_times_s": (
                clocks["target_timestamp_us"]
                - int(self.sequence_start_timestamps_us[seq_idx])
            )
            / 1e6,
            "source_camera_row": int(self.frame_source_camera_rows[annotation_idx]),
            "source_video_ordinal": int(
                self.frame_source_video_ordinals[annotation_idx]
            ),
            "camera_continuity_segment": int(
                self.frame_camera_continuity_segments[annotation_idx]
            ),
            "mocap_row": int(self.frame_mocap_rows[annotation_idx]),
            "hand_native_valid": self.frame_hand_native_valid[annotation_idx],
            "hand_quality_pass": self.frame_hand_quality_pass[annotation_idx],
            "fit_residual_mm": self.frame_fit_residual_mm[annotation_idx],
            "hand_valid": self.frame_hand_valid[annotation_idx],
            "object_instance_id": self.sequence_object_instance_ids[seq_idx],
            "object_id": self.object_ids[object_idx],
            "object_name": self.object_names[object_idx],
            "asset_id": self.asset_ids[self.object_asset_indices[object_idx]],
            "object_pose_valid": bool(self.frame_object_valid[annotation_idx]),
            "obj": np.asarray(key["obj"]).reshape(4, 4) if "obj" in key else None,
        }
        for side in HAND_SIDES:
            hand_key = f"hand_{side}"
            hand = None
            if hand_key in key:
                hand = unpack_oakink_hand_payload(np.asarray(key[hand_key]))
                hand["joint2d"] = project_native(
                    hand["joint3d"],
                    calibration["intrinsics"],
                    calibration["distortion"],
                    calibration["distortion_model"],
                )
            result[hand_key] = hand
        return result


def open_egoemg_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> EgoEMGGroundTruthReader:
    """Load global identity metadata and defer JPEG and payload reads."""
    return EgoEMGGroundTruthReader(annotation_h5_path, dataset_root)
