"""Build DexYCB hand–object proximity by physical frame."""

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
from data.DexYCB import open_dexycb_ground_truth_reader
from data.scripts.build_proximity_field.builder import build_proximity_field
from data.scripts.build_proximity_field.proximity_field import decode_mano_mesh
from data.scripts.build_proximity_field.scene import Mesh, ObjectMesh, Scene
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True)
class BuildConfig:
    """Installed DexYCB inputs and local process count."""

    dataset_root: Path = PROJECT_PATH_MANAGER.dexycb.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.dexycb.annotation_dir
    workers: int = 4


class DexYCBSceneSource:
    """Reconstruct DexYCB's single hand and annotated YCB objects by image."""

    def __init__(self, annotation_path: Path, dataset_root: Path) -> None:
        self._reader = open_dexycb_ground_truth_reader(annotation_path, dataset_root)
        self._layers = {
            side: RotVectorManolayer(
                str(PROJECT_PATH_MANAGER.mano_model_dir), side
            ).eval()
            for side in ("left", "right")
        }
        self._meshes: dict[int, Mesh] = {}

    def read(self, image_index: int, hands_needed: NDArray[np.bool_]) -> Scene:
        truth = self._reader.read_ground_truth(image_index)
        hand = truth["hand"]
        side = "right" if hand["is_right"] else "left"
        mesh = (
            Mesh(
                *decode_mano_mesh(
                    self._layers[side],
                    hand["mano_pose"],
                    hand["mano_shape"],
                    hand["mano_trans"],
                )
            )
            if hands_needed[0]
            else None
        )

        object_truth = truth["obj"]
        objects: tuple[ObjectMesh, ...] = ()
        missing_object_reason = None
        if not len(object_truth["ycb_ids"]):
            missing_object_reason = "object annotations"
        elif not np.isfinite(object_truth["transforms"]).all():
            missing_object_reason = "object pose"
        else:
            posed_objects = []
            store = self._reader.h5_handle
            for asset_id, object_to_camera in zip(
                object_truth["ycb_ids"].tolist(),
                object_truth["transforms"],
                strict=True,
            ):
                if asset_id not in self._meshes:
                    prefix = f"metadata/ycb_models/{asset_id}"
                    if prefix not in store:
                        missing_object_reason = "object mesh"
                        break
                    self._meshes[asset_id] = Mesh(
                        np.asarray(store.read(f"{prefix}/verts"), dtype=np.float32),
                        np.asarray(store.read(f"{prefix}/faces"), dtype=np.int32),
                    )
                posed_objects.append(
                    ObjectMesh(self._meshes[asset_id], object_to_camera, asset_id)
                )
            if missing_object_reason is None:
                objects = tuple(posed_objects)

        return Scene(
            truth["camera"]["camera_to_world"],
            (mesh,),
            objects,
            missing_object_reason,
        )

    def close(self) -> None:
        self._reader.close_h5_handle()


def main() -> None:
    """Build the full installed DexYCB annotation."""
    config = BuildConfig()
    truth = config.annotation_dir / "DexYCB_GroundTruth_packed.h5"
    build_proximity_field(
        ground_truth_path=truth,
        output_path=config.annotation_dir / "DexYCB_ProximityField.h5",
        hand_slots=("hand",),
        open_reader=partial(DexYCBSceneSource, truth, config.dataset_root),
        workers=config.workers,
        pilot_examples=(
            "20200709-subject-01/20200709_142321/841412060263/color_000032.jpg",
            "20200709-subject-01/20200709_141754/841412060263/color_000009.jpg",
        ),
    )


if __name__ == "__main__":
    main()
