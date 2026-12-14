"""Build native OakInk hand–object and handover proximity by physical frame."""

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
from data.OakInk import open_oakink_ground_truth_reader
from data.scripts.build_proximity_field.builder import build_proximity_field
from data.scripts.build_proximity_field.proximity_field import decode_mano_mesh
from data.scripts.build_proximity_field.scene import Mesh, ObjectMesh, Scene
from ProjectPathManager import PROJECT_PATH_MANAGER

_HAND_SLOTS = ("hand_0", "hand_1")


@dataclass(frozen=True)
class BuildConfig:
    """Installed OakInk paths and worker count for the executable."""

    dataset_root: Path = PROJECT_PATH_MANAGER.oakink.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.oakink.annotation_dir
    workers: int = 4


class OakInkSceneSource:
    """Decode both native hand slots with the right-hand MANO asset."""

    def __init__(self, annotation_path: Path, dataset_root: Path) -> None:
        self._reader = open_oakink_ground_truth_reader(annotation_path, dataset_root)
        self._mano = RotVectorManolayer(
            str(PROJECT_PATH_MANAGER.mano_model_dir), "right"
        ).eval()

    def read(self, image_index: int, hands_needed: NDArray[np.bool_]) -> Scene:
        truth = self._reader.read_ground_truth(image_index)
        hands: list[Mesh | None] = []
        for slot, needed in zip(_HAND_SLOTS, hands_needed, strict=True):
            fit = truth["hands"].get(slot)
            hands.append(
                Mesh(
                    *decode_mano_mesh(
                        self._mano,
                        fit["mano_pose"],
                        fit["mano_shape"],
                        fit["mano_trans"],
                    )
                )
                if needed and fit is not None
                else None
            )
        obj = truth["obj"]
        model = self._reader.read_object_model(obj["object_id"])
        target = ObjectMesh(
            Mesh(model["verts"], model["faces"]),
            obj["transform"],
            obj["object_index"],
        )
        return Scene(truth["camera"]["camera_to_world"], tuple(hands), (target,))

    def close(self) -> None:
        self._reader.close_h5_handle()


def main() -> None:
    """Write OakInk proximity aligned with the source image keys and hand slots."""
    config = BuildConfig()
    truth = config.annotation_dir / "OakInk_GroundTruth_packed.h5"
    with open_h5_readonly(truth) as store:
        source_valid = store.read("metadata/frame_hand_mask")
    build_proximity_field(
        ground_truth_path=truth,
        output_path=config.annotation_dir / "OakInk_ProximityField.h5",
        hand_slots=_HAND_SLOTS,
        open_reader=partial(OakInkSceneSource, truth, config.dataset_root),
        workers=config.workers,
        source_valid=source_valid,
    )


if __name__ == "__main__":
    main()
