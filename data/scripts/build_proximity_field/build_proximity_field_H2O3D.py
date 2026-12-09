"""Build H2O3D hand–object and hand–hand proximity from official train fits."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.getcwd())

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import trimesh
from numpy.typing import NDArray

from common.kinematics.mano.layers import RotVectorManolayer
from data.H2O3D import open_h2o3d_ground_truth_reader
from data.scripts.build_proximity_field.builder import build_proximity_field
from data.scripts.build_proximity_field.proximity_field import decode_mano_mesh
from data.scripts.build_proximity_field.scene import Mesh, ObjectMesh, Scene
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True)
class BuildConfig:
    dataset_root: Path = PROJECT_PATH_MANAGER.h2o3d.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.h2o3d.annotation_dir
    ycb_model_dir: Path = PROJECT_PATH_MANAGER.dexycb.root / "models"
    workers: int = 4


class H2O3DSceneSource:
    """Decode train hand slots and pose the canonical YCB surface in camera space."""

    def __init__(
        self, annotation_path: Path, dataset_root: Path, ycb_model_dir: Path
    ) -> None:
        self._reader = open_h2o3d_ground_truth_reader(annotation_path, dataset_root)
        self._ycb_model_dir = ycb_model_dir
        self._layers = tuple(
            RotVectorManolayer(
                str(PROJECT_PATH_MANAGER.mano_model_dir),
                side,
                fix_left_shapedirs=True,
            ).eval()
            for side in ("left", "right")
        )
        self._meshes: dict[int, Mesh] = {}

    def read(self, image_index: int, hands_needed: NDArray[np.bool_]) -> Scene:
        truth = self._reader.read_ground_truth(image_index)
        camera_to_world = truth["camera"]["camera_to_world"]
        if truth["annotation_split"] == "evaluation":
            return Scene(camera_to_world, (None, None))
        hands = tuple(
            Mesh(
                *decode_mano_mesh(
                    layer, fit["mano_pose"], fit["mano_shape"], fit["mano_trans"]
                )
            )
            if needed
            else None
            for fit, layer, needed in zip(
                (truth["hand_left"], truth["hand_right"]),
                self._layers,
                hands_needed,
                strict=True,
            )
        )
        obj = truth["obj"]
        asset_id = obj["object_index"]
        if asset_id not in self._meshes:
            path = self._ycb_model_dir / obj["object_id"] / "textured_simple.obj"
            if not path.is_file():
                return Scene(
                    camera_to_world, hands, missing_object_reason="object mesh"
                )
            model = trimesh.load_mesh(path, process=False)
            self._meshes[asset_id] = Mesh(
                np.asarray(model.vertices, dtype=np.float32),
                np.asarray(model.faces, dtype=np.int32),
            )
        target = ObjectMesh(self._meshes[asset_id], obj["transform"], asset_id)
        return Scene(camera_to_world, hands, (target,))

    def close(self) -> None:
        self._reader.close_h5_handle()


def main() -> None:
    """Build H2O3D while retaining invalid placeholders for evaluation images."""
    config = BuildConfig()
    truth = config.annotation_dir / "H2O3D_GroundTruth_packed.h5"
    reader = open_h2o3d_ground_truth_reader(truth, config.dataset_root)
    try:
        source_valid = np.column_stack(
            (
                reader.read_all_train_hand_validity("left"),
                reader.read_all_train_hand_validity("right"),
            )
        )
    finally:
        reader.close_h5_handle()
    del reader
    build_proximity_field(
        ground_truth_path=truth,
        output_path=config.annotation_dir / "H2O3D_ProximityField.h5",
        hand_slots=("hand_left", "hand_right"),
        open_reader=partial(
            H2O3DSceneSource, truth, config.dataset_root, config.ycb_model_dir
        ),
        workers=config.workers,
        source_valid=source_valid,
    )


if __name__ == "__main__":
    main()
