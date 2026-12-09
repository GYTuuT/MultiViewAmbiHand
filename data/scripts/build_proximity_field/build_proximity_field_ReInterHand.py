"""Build ReInterHand bidirectional hand proximity by physical frame."""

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
from data.ReInterHand import open_reinterhand_ground_truth_reader
from data.scripts.build_proximity_field.builder import build_proximity_field
from data.scripts.build_proximity_field.proximity_field import decode_mano_mesh
from data.scripts.build_proximity_field.scene import Mesh, Scene
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True)
class BuildConfig:
    """Installed ReInterHand inputs and local process count."""

    dataset_root: Path = PROJECT_PATH_MANAGER.reinterhand.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.reinterhand.annotation_dir
    workers: int = 4


class ReInterHandSceneSource:
    """Reconstruct the two native ReInterHand MANO fits by image."""

    def __init__(self, annotation_path: Path, dataset_root: Path) -> None:
        self._reader = open_reinterhand_ground_truth_reader(
            annotation_path, dataset_root
        )
        self._layers = tuple(
            RotVectorManolayer(
                str(PROJECT_PATH_MANAGER.mano_model_dir),
                side,
                fix_left_shapedirs=True,
            ).eval()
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
        return Scene(truth["camera"]["camera_to_world"], hands)

    def close(self) -> None:
        self._reader.close_h5_handle()


def main() -> None:
    """Build the full installed ReInterHand annotation."""
    config = BuildConfig()
    truth = config.annotation_dir / "ReInterHand_GroundTruth_packed.h5"
    example_capture = "m--20210701--1058--0000000--pilot--relightablehandsy--participant0--two-hands"
    example_view = f"{example_capture}/Mugsy_cameras/envmap_per_frame/images/400367"
    build_proximity_field(
        ground_truth_path=truth,
        output_path=config.annotation_dir / "ReInterHand_ProximityField.h5",
        hand_slots=("hand_left", "hand_right"),
        open_reader=partial(ReInterHandSceneSource, truth, config.dataset_root),
        workers=config.workers,
        pilot_examples=(f"{example_view}/161127.jpg", f"{example_view}/171873.jpg"),
    )


if __name__ == "__main__":
    main()
