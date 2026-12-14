"""Build OakInk2 multi-object and bimanual proximity by physical frame."""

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
from data.OakInk2 import open_oakink2_ground_truth_reader
from data.scripts.build_proximity_field.builder import build_proximity_field
from data.scripts.build_proximity_field.proximity_field import decode_mano_mesh
from data.scripts.build_proximity_field.scene import Mesh, ObjectMesh, Scene
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True)
class BuildConfig:
    """Installed OakInk2 paths and worker count for the executable."""

    dataset_root: Path = PROJECT_PATH_MANAGER.oakink2.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.oakink2.annotation_dir
    workers: int = 4


class OakInk2SceneSource:
    """Restore the native bilateral fits and every posed object in each scene."""

    def __init__(self, annotation_path: Path, dataset_root: Path) -> None:
        self._reader = open_oakink2_ground_truth_reader(
            annotation_path, dataset_root
        )
        self._layers = tuple(
            RotVectorManolayer(
                str(PROJECT_PATH_MANAGER.mano_model_dir),
                side,
                fix_left_shapedirs=False,
            ).eval()
            for side in ("left", "right")
        )

    def read(self, image_index: int, hands_needed: NDArray[np.bool_]) -> Scene:
        truth = self._reader.read_ground_truth(image_index)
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
        targets = []
        for obj_id, obj_index, pose in zip(
            obj["object_ids"], obj["object_indices"], obj["transforms"], strict=True
        ):
            model = self._reader.read_object_model(obj_id)
            targets.append(
                ObjectMesh(
                    Mesh(model["verts"], model["faces"]), pose, int(obj_index)
                )
            )
        return Scene(
            truth["camera"]["camera_to_world"],
            hands,
            tuple(targets),
            missing_object_reason=None if targets else "object annotations",
        )

    def close(self) -> None:
        self._reader.close_h5_handle()


def main() -> None:
    """Write proximity for the installed OakInk2 image set."""
    config = BuildConfig()
    truth = config.annotation_dir / "OakInk2_GroundTruth_packed.h5"
    with open_h5_readonly(truth) as store:
        source_valid = store.read("metadata/frame_hand_valid")
    build_proximity_field(
        ground_truth_path=truth,
        output_path=config.annotation_dir / "OakInk2_ProximityField.h5",
        hand_slots=("hand_left", "hand_right"),
        open_reader=partial(OakInk2SceneSource, truth, config.dataset_root),
        workers=config.workers,
        source_valid=source_valid,
    )


if __name__ == "__main__":
    main()
