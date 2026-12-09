"""Build HO3Dv3 hand–object proximity from each native image annotation."""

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
from data.HO3Dv3 import open_ho3dv3_ground_truth_reader
from data.scripts.build_proximity_field.builder import build_proximity_field
from data.scripts.build_proximity_field.proximity_field import decode_mano_mesh
from data.scripts.build_proximity_field.scene import Mesh, ObjectMesh, Scene
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True)
class BuildConfig:
    dataset_root: Path = PROJECT_PATH_MANAGER.ho3dv3.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.ho3dv3.annotation_dir
    workers: int = 4


class HO3Dv3SceneSource:
    """Use train MANO fits and native evaluation vertices in camera coordinates."""

    def __init__(self, annotation_path: Path, dataset_root: Path) -> None:
        self._reader = open_ho3dv3_ground_truth_reader(annotation_path, dataset_root)
        self._layer = RotVectorManolayer(
            str(PROJECT_PATH_MANAGER.mano_model_dir), "right"
        ).eval()

    def read(self, image_index: int, hands_needed: NDArray[np.bool_]) -> Scene:
        truth = self._reader.read_ground_truth(image_index)
        hand = None
        if hands_needed[0]:
            if truth["annotation_split"] == "train":
                fit = truth["hand"]
                hand = Mesh(
                    *decode_mano_mesh(
                        self._layer,
                        fit["mano_pose"],
                        fit["mano_shape"],
                        fit["mano_trans"],
                    )
                )
            else:
                hand = Mesh(truth["hand"]["vert3d"], self._layer.faces.numpy())

        obj = truth["obj"]
        camera_to_world = truth["camera"]["camera_to_world"]
        if not len(obj["ycb_ids"]):
            return Scene(
                camera_to_world, (hand,), missing_object_reason="object annotations"
            )
        targets = []
        for asset_id, pose in zip(
            obj["ycb_ids"].tolist(), obj["transforms"], strict=True
        ):
            if f"metadata/ycb_models/{asset_id}" not in self._reader.h5_handle:
                return Scene(
                    camera_to_world, (hand,), missing_object_reason="object mesh"
                )
            model = self._reader.read_ycb_model(asset_id)
            targets.append(
                ObjectMesh(Mesh(model["verts"], model["faces"]), pose, asset_id)
            )
        return Scene(camera_to_world, (hand,), tuple(targets))

    def close(self) -> None:
        self._reader.close_h5_handle()


def main() -> None:
    """Build the official HO3Dv3 artifact shared with HO3Dv3-Mv by image key."""
    config = BuildConfig()
    truth = config.annotation_dir / "HO3Dv3_GroundTruth_packed.h5"
    build_proximity_field(
        ground_truth_path=truth,
        output_path=config.annotation_dir / "HO3Dv3_ProximityField.h5",
        hand_slots=("hand",),
        open_reader=partial(HO3Dv3SceneSource, truth, config.dataset_root),
        workers=config.workers,
        share_across_views=False,
    )


if __name__ == "__main__":
    main()
