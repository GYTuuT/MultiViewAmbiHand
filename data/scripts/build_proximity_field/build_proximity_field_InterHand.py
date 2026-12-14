"""Build bidirectional proximity for the official InterHand interaction artifact."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.getcwd())

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from common.kinematics.mano.layers import RotVectorManolayer
from common.utils.io.h5_store import open_h5_readonly
from data.InterHand import open_interhand_interact_ground_truth_reader
from data.InterHand.dataset_reader_h5 import (
    InterHandInteractGroundTruth,
    unpack_interhand_hand_payload,
)
from data.scripts.build_proximity_field.builder import build_proximity_field
from data.scripts.build_proximity_field.proximity_field import decode_mano_mesh
from data.scripts.build_proximity_field.scene import Mesh, Scene
from ProjectPathManager import PROJECT_PATH_MANAGER

_HAND_SLOTS = ("hand_left", "hand_right")


@dataclass(frozen=True)
class BuildConfig:
    """Installed InterHand paths and worker count for the executable."""

    dataset_root: Path = PROJECT_PATH_MANAGER.interhand.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.interhand.annotation_dir
    workers: int = 4


class InterHandSceneSource:
    """Restore the interaction fits without adding a pose mean to packed poses."""

    def __init__(self, annotation_path: Path, dataset_root: Path) -> None:
        self._reader = open_interhand_interact_ground_truth_reader(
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
        # The interact reader opens the artifact with two named hand payloads.
        truth = cast(
            InterHandInteractGroundTruth, self._reader.read_ground_truth(image_index)
        )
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
        return Scene(truth["camera"]["camera_to_world"], hands)

    def close(self) -> None:
        self._reader.close_h5_handle()


def _source_validity(annotation_path: Path) -> NDArray[np.bool_]:
    """Require a valid hand type and at least one annotated joint per hand."""
    with open_h5_readonly(annotation_path) as store:
        frame_names = store.read("metadata/frame_names", asstr=True)
        valid = np.zeros((len(frame_names), len(_HAND_SLOTS)), dtype=np.bool_)
        for image_index, frame_name in enumerate(
            tqdm(
                frame_names,
                desc="Read InterHand interaction eligibility",
                unit="image",
                mininterval=1.0,
                dynamic_ncols=True,
            )
        ):
            if not store.read(f"{frame_name}/hand_type_valid"):
                continue
            valid[image_index] = [
                unpack_interhand_hand_payload(store.read(f"{frame_name}/{slot}"))[
                    "joint_valid"
                ].any()
                for slot in _HAND_SLOTS
            ]
    return valid


def main() -> None:
    """Write the interaction artifact with its own image identity and splits."""
    config = BuildConfig()
    truth = config.annotation_dir / "InterHand_Interact_GroundTruth_packed.h5"
    build_proximity_field(
        ground_truth_path=truth,
        output_path=config.annotation_dir / "InterHand_ProximityField.h5",
        hand_slots=_HAND_SLOTS,
        open_reader=partial(InterHandSceneSource, truth, config.dataset_root),
        workers=config.workers,
        source_valid=_source_validity(truth),
        split_dir=config.annotation_dir / "splits" / "interact",
    )


if __name__ == "__main__":
    main()
