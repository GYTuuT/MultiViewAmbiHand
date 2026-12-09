"""Build SHOW3D hand–object and hand–hand proximity by physical frame."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.getcwd())

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from common.kinematics.mano.layers import RotVectorManolayer
from common.utils.io.h5_store import open_h5_readonly
from data.SHOW3D import open_show3d_ground_truth_reader
from data.scripts.build_proximity_field.builder import build_proximity_field
from data.scripts.build_proximity_field.proximity_field import decode_mano_mesh
from data.scripts.build_proximity_field.scene import Mesh, ObjectMesh, Scene
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True)
class BuildConfig:
    dataset_root: Path = PROJECT_PATH_MANAGER.show3d.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.show3d.annotation_dir
    workers: int = 4


class SHOW3DSceneSource:
    """Reconstruct the native fits and use the metric meshes embedded in H5."""

    def __init__(self, annotation_path: Path, dataset_root: Path) -> None:
        self._reader = open_show3d_ground_truth_reader(annotation_path, dataset_root)
        model_dir = str(PROJECT_PATH_MANAGER.mano_model_dir)
        left = RotVectorManolayer(model_dir, "left", finger_tips_mode="smplx").eval()
        right = RotVectorManolayer(
            model_dir, "right", finger_tips_mode="smplx"
        ).eval()
        # Match the GroundTruth producer's correction for the affected MANO release.
        if (
            torch.sum(torch.abs(left.shapedirs[:, 0, :] - right.shapedirs[:, 0, :]))
            < 1
        ):
            left = RotVectorManolayer(
                model_dir, "left", fix_left_shapedirs=True, finger_tips_mode="smplx"
            ).eval()
        self._layers = (left, right)

    def read(self, image_index: int, hands_needed: NDArray[np.bool_]) -> Scene:
        truth = self._reader.read_ground_truth(image_index)
        hands = tuple(
            Mesh(
                *decode_mano_mesh(
                    layer, fit["mano_pose"], fit["mano_shape"], fit["mano_trans"]
                )
            )
            if needed and fit is not None
            else None
            for fit, layer, needed in zip(
                (truth["hand_left"], truth["hand_right"]),
                self._layers,
                hands_needed,
                strict=True,
            )
        )
        camera_to_world = truth["camera"]["camera_to_world"]
        obj = truth["obj"]
        if obj is None:
            reason = (
                "object pose"
                if truth["object_name"] is not None
                else "object annotations"
            )
            return Scene(camera_to_world, hands, missing_object_reason=reason)
        model = self._reader.read_object_model(obj["object_name"])
        if model is None:
            return Scene(camera_to_world, hands, missing_object_reason="object mesh")
        target = ObjectMesh(
            Mesh(model["verts"], model["faces"]),
            obj["transform"],
            obj["object_index"],
        )
        return Scene(camera_to_world, hands, (target,))

    def close(self) -> None:
        self._reader.close_h5_handle()


def main() -> None:
    """Build the installed SHOW3D annotations using source image eligibility."""
    config = BuildConfig()
    truth = config.annotation_dir / "SHOW3D_GroundTruth_packed.h5"
    with open_h5_readonly(truth) as store:
        source_valid = np.asarray(
            store.read("metadata/frame_hand_valid"), dtype=np.bool_
        )
    build_proximity_field(
        ground_truth_path=truth,
        output_path=config.annotation_dir / "SHOW3D_ProximityField.h5",
        hand_slots=("hand_left", "hand_right"),
        open_reader=partial(SHOW3DSceneSource, truth, config.dataset_root),
        workers=config.workers,
        source_valid=source_valid,
    )


if __name__ == "__main__":
    main()
