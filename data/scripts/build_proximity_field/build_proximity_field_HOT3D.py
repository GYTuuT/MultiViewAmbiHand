"""Build HOT3D proximity from Aria frames and official object models."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.getcwd())

from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import trimesh
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from common.kinematics.mano.layers import RotVectorManolayer
from common.utils.io.cross_filesystem import load_json
from common.utils.io.h5_store import open_h5_readonly
from data.HOT3D import open_hot3d_ground_truth_reader
from data.scripts.build_proximity_field.builder import build_proximity_field
from data.scripts.build_proximity_field.proximity_field import decode_mano_mesh
from data.scripts.build_proximity_field.scene import Mesh, ObjectMesh, Scene
from ProjectPathManager import PROJECT_PATH_MANAGER

_HAND_SLOTS = ("hand_left", "hand_right")


@dataclass(frozen=True)
class BuildConfig:
    """Installed Aria clips and local process count."""

    dataset_root: Path = PROJECT_PATH_MANAGER.hot3d.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.hot3d.annotation_dir
    workers: int = 4


class HOT3DSceneSource:
    """Reconstruct native hands and all object instances in an Aria stream."""

    def __init__(self, annotation_path: Path, dataset_root: Path) -> None:
        self._dataset_root = dataset_root
        self._reader = open_hot3d_ground_truth_reader(annotation_path, dataset_root)
        self._layers = tuple(
            RotVectorManolayer(
                str(PROJECT_PATH_MANAGER.mano_model_dir),
                side,
                fix_left_shapedirs=True,
            ).eval()
            for side in ("left", "right")
        )
        self._models: dict[int, Mesh] = {}
        self._frame_objects = lru_cache(maxsize=1)(self._read_frame_objects)

    def _load_model(self, asset_id: int) -> Mesh:
        if asset_id not in self._models:
            path = self._dataset_root / "object_models" / f"obj_{asset_id:06d}.glb"
            mesh = trimesh.load_scene(
                path, process=False, merge_primitives=True, skip_materials=True
            ).to_mesh()
            self._models[asset_id] = Mesh(
                np.asarray(mesh.vertices, dtype=np.float32),
                np.asarray(mesh.faces, dtype=np.int32),
            )
        return self._models[asset_id]

    def _read_frame_objects(
        self, path: Path
    ) -> tuple[tuple[tuple[int, NDArray[np.float32]], ...], str | None]:
        try:
            annotations = load_json(path)
        except FileNotFoundError:
            return (), "object annotations"

        objects = []
        for instances in annotations.values():
            for instance in instances:
                pose = instance.get("T_world_from_object") or {}
                quaternion = pose.get("quaternion_wxyz")
                translation_m = pose.get("translation_xyz")
                if (
                    quaternion is None
                    or translation_m is None
                    or not np.isfinite(quaternion).all()
                    or not np.isfinite(translation_m).all()
                ):
                    return (), "object pose"
                object_to_world = np.eye(4, dtype=np.float32)
                object_to_world[:3, :3] = Rotation.from_quat(
                    quaternion, scalar_first=True
                ).as_matrix()
                object_to_world[:3, 3] = translation_m
                objects.append((int(instance["object_bop_id"]), object_to_world))

        if not objects:
            return (), "object annotations"
        return tuple(objects), None

    def read(self, image_index: int, hands_needed: NDArray[np.bool_]) -> Scene:
        """Share world-space poses across streams while retaining native camera fits."""
        image_path = self._reader.get_image_path(image_index)
        frame = image_path.name.split(".", 1)[0]
        object_path = image_path.with_name(f"{frame}.objects.json")
        world_objects, missing_reason = self._frame_objects(object_path)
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
        camera_to_world = truth["camera"]["camera_to_world"]
        world_to_camera = np.linalg.inv(camera_to_world)
        objects = tuple(
            ObjectMesh(
                self._load_model(asset_id),
                world_to_camera @ object_to_world,
                asset_id,
            )
            for asset_id, object_to_world in world_objects
        )
        return Scene(camera_to_world, hands, objects, missing_reason)

    def close(self) -> None:
        self._frame_objects.cache_clear()
        self._reader.close_h5_handle()


def main() -> None:
    """Build the full HOT3D training annotation."""
    config = BuildConfig()
    truth = config.annotation_dir / "HOT3D_GroundTruth_packed.h5"
    with open_h5_readonly(truth) as source:
        source_valid = source.read("metadata/hand_availability")
    build_proximity_field(
        ground_truth_path=truth,
        output_path=config.annotation_dir / "HOT3D_ProximityField.h5",
        hand_slots=_HAND_SLOTS,
        open_reader=partial(HOT3DSceneSource, truth, config.dataset_root),
        workers=config.workers,
        source_valid=source_valid,
    )


if __name__ == "__main__":
    main()
