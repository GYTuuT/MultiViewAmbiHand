"""Build Arctic hand–object and hand–hand proximity by physical frame."""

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
from data.Arctic import (
    open_arctic_ground_truth_reader,
    transform_articulated_object_vertices,
)
from data.scripts.build_proximity_field.builder import build_proximity_field
from data.scripts.build_proximity_field.proximity_field import decode_mano_mesh
from data.scripts.build_proximity_field.scene import Mesh, ObjectMesh, Scene
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True)
class BuildConfig:
    """Installed Arctic inputs and local process count."""

    dataset_root: Path = PROJECT_PATH_MANAGER.arctic.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.arctic.annotation_dir
    workers: int = 4


class ArcticSceneSource:
    """Reconstruct Arctic hands and the articulated interaction object by image."""

    def __init__(self, annotation_path: Path, dataset_root: Path) -> None:
        self._reader = open_arctic_ground_truth_reader(annotation_path, dataset_root)
        self._layers = tuple(
            RotVectorManolayer(str(PROJECT_PATH_MANAGER.mano_model_dir), side).eval()
            for side in ("left", "right")
        )

    def read(self, image_index: int, hands_needed: NDArray[np.bool_]) -> Scene:
        truth = self._reader.read_ground_truth(image_index)
        hands = tuple(
            Mesh(
                *decode_mano_mesh(
                    layer, hand["mano_pose"], hand["mano_shape"], hand["mano_trans"]
                )
            )
            if needed
            else None
            for hand, layer, needed in zip(
                (truth["hand_left"], truth["hand_right"]),
                self._layers,
                hands_needed,
                strict=True,
            )
        )
        obj = truth["obj"]
        object_id = obj["object_id"]
        objects: tuple[ObjectMesh, ...] = ()
        missing = None
        if not np.isfinite(obj["transforms"]).all():
            missing = "object pose"
        elif f"metadata/object_models/{object_id}" not in self._reader.h5_handle:
            missing = "object mesh"
        else:
            model = self._reader.read_object_model(object_id)
            vertices_camera_m = transform_articulated_object_vertices(
                model["verts"], model["is_top"], obj["transforms"]
            )
            # Mixed-part triangles remain part of the posed surface.
            objects = (ObjectMesh(Mesh(vertices_camera_m, model["faces"])),)
        return Scene(truth["camera"]["camera_to_world"], hands, objects, missing)

    def close(self) -> None:
        self._reader.close_h5_handle()


def main() -> None:
    """Build the full installed Arctic annotation."""
    config = BuildConfig()
    truth = config.annotation_dir / "Arctic_GroundTruth_packed.h5"
    with open_h5_readonly(truth) as source:
        source_valid = np.asarray(
            source.read("metadata/frame_hand_valid"), dtype=np.bool_
        )
    build_proximity_field(
        ground_truth_path=truth,
        output_path=config.annotation_dir / "Arctic_ProximityField.h5",
        hand_slots=("hand_left", "hand_right"),
        open_reader=partial(ArcticSceneSource, truth, config.dataset_root),
        workers=config.workers,
        source_valid=source_valid,
        pilot_examples=(
            "cropped_images/s01/laptop_use_01/4/00458.jpg",
            "cropped_images/s01/laptop_use_01/8/00030.jpg",
        ),
    )


if __name__ == "__main__":
    main()
