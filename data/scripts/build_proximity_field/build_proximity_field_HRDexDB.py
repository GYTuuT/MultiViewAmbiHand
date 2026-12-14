"""Build HRDexDB Human hand–object proximity by physical frame."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.getcwd())

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from common.kinematics.mano.layers import RotVectorManolayer
from common.utils.io.h5_store import open_h5_readonly
from data.HRDexDB import open_hrdexdb_ground_truth_reader
from data.HRDexDB.dataset_reader_h5 import JPEG_DIRECTORY, PACKED_NAME
from data.scripts.build_proximity_field.builder import build_proximity_field
from data.scripts.build_proximity_field.proximity_field import decode_mano_mesh
from data.scripts.build_proximity_field.scene import Mesh, ObjectMesh, Scene
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True)
class BuildConfig:
    """Installed HRDexDB Human paths and worker count for the executable."""

    dataset_root: Path = PROJECT_PATH_MANAGER.hrdexdb.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.hrdexdb.annotation_dir
    workers: int = 4


class HRDexDBSceneSource:
    """Restore the native right-hand fit and its object in camera coordinates."""

    def __init__(self, annotation_path: Path, dataset_root: Path) -> None:
        self._reader = open_hrdexdb_ground_truth_reader(
            annotation_path, dataset_root / JPEG_DIRECTORY
        )
        self._mano = RotVectorManolayer(
            str(PROJECT_PATH_MANAGER.mano_model_dir),
            "right",
            finger_tips_mode="smplx",
        ).eval()
        self._object_meshes: dict[str, tuple[int, Mesh]] = {}

    def read(self, image_index: int, hands_needed: NDArray[np.bool_]) -> Scene:
        truth = self._reader.read_ground_truth(image_index)
        fit = truth["hand"]
        hand = (
            Mesh(
                *decode_mano_mesh(
                    self._mano,
                    fit["mano_pose"],
                    fit["mano_shape"],
                    fit["mano_trans"],
                )
            )
            if hands_needed[0]
            else None
        )
        obj = truth["obj"]
        obj_id = obj["object_id"]
        if obj_id not in self._object_meshes:
            model = self._reader.read_object_model(obj_id)
            self._object_meshes[obj_id] = (
                self._reader.object_ids.index(obj_id),
                Mesh(model["verts"], model["faces"]),
            )
        asset_id, mesh = self._object_meshes[obj_id]
        target = ObjectMesh(mesh, obj["object_to_camera"], asset_id)
        return Scene(truth["camera"]["camera_to_world"], (hand,), (target,))

    def close(self) -> None:
        self._reader.close_h5_handle()


def main() -> None:
    """Write the single-slot field for the installed Human image set."""
    config = BuildConfig()
    truth = config.annotation_dir / PACKED_NAME
    with open_h5_readonly(truth) as store:
        source_valid = store.read("metadata/frame_hand_valid")[:, None]
    build_proximity_field(
        ground_truth_path=truth,
        output_path=config.annotation_dir / "HRDexDB_ProximityField.h5",
        hand_slots=("hand",),
        open_reader=partial(HRDexDBSceneSource, truth, config.dataset_root),
        workers=config.workers,
        source_valid=source_valid,
    )


if __name__ == "__main__":
    main()
