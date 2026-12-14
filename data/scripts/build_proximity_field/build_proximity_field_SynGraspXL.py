"""Build SynGraspXL proximity against each sequence's rendered object surface."""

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
from data.SynGraspXL import (
    SynGraspXLDatasetIndex,
    open_syngraspxl_ground_truth_reader,
)
from data.scripts.build_proximity_field.builder import build_proximity_field
from data.scripts.build_proximity_field.proximity_field import decode_mano_mesh
from data.scripts.build_proximity_field.scene import Mesh, ObjectMesh, Scene
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True)
class BuildConfig:
    """Installed P5 release and local process count."""

    dataset_root: Path = PROJECT_PATH_MANAGER.syngraspxl.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.syngraspxl.annotation_dir
    workers: int = 4


def _load_render_mesh(
    obj_path: Path, glb_path: Path | None, object_import_scale: float
) -> Mesh:
    """Replay P5's canonical OBJ or static, OBJ-aligned GLB in metres."""
    reference = trimesh.load_mesh(obj_path, process=False)
    mesh = reference
    vertices_m = mesh.vertices
    if glb_path is not None:
        scene = trimesh.load_scene(glb_path, process=False)
        mesh = scene.to_mesh()
        bounds = mesh.bounds
        reference_diagonal_m = np.linalg.norm(reference.extents)
        scale_error_m = abs(
            np.linalg.norm(mesh.extents) * object_import_scale - reference_diagonal_m
        )
        # Some P5 renders included loose edges in the import bounds. Recover
        # that box from the recorded scale while keeping only triangle surfaces.
        if any(
            not isinstance(part, trimesh.Trimesh) for part in scene.geometry.values()
        ):
            scene_bounds = scene.bounds
            scene_diagonal = np.linalg.norm(scene_bounds[1] - scene_bounds[0])
            scene_scale_error_m = abs(
                scene_diagonal * object_import_scale - reference_diagonal_m
            )
            if scene_scale_error_m < scale_error_m:
                bounds = scene_bounds
                scale_error_m = scene_scale_error_m
        if not scale_error_m <= 0.0001:
            raise ValueError(
                f"{glb_path}: rendered scale differs by {scale_error_m:g} m"
            )
        # The Blender import-axis and object-basis transforms cancel. Its
        # static surface is centered and scaled in the source OBJ basis.
        vertices_m = (
            mesh.vertices - bounds.mean(axis=0)
        ) * object_import_scale + reference.bounds.mean(axis=0)
    return Mesh(
        np.asarray(vertices_m, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.int32),
    )


class SynGraspXLSceneSource:
    """Reconstruct right source-MANO and the P5 object's native-frame pose."""

    def __init__(self, annotation_path: Path, dataset_root: Path) -> None:
        self._dataset_root = dataset_root
        self._reader = open_syngraspxl_ground_truth_reader(
            annotation_path, dataset_root
        )
        self._production = dataset_root / "metadata" / "production"
        self._sequence_ids = {
            f"rendered/shard_{job['shard']:03d}/{job['scale']}/{job['object_id']}/seq_{job['sequence_id']}": int(
                job["sequence_idx"]
            )
            for job in load_json(self._production / "jobs.json")
        }
        self._layer = RotVectorManolayer(
            str(PROJECT_PATH_MANAGER.mano_model_dir), "right"
        ).eval()
        self._sequence_geometry = lru_cache(maxsize=1)(self._read_sequence_geometry)

    def _read_sequence_geometry(
        self, sequence: str
    ) -> tuple[Mesh, dict[int, NDArray[np.float64]]]:
        sequence_id = self._sequence_ids[sequence]
        completed = load_json(
            self._production / "completed" / f"{sequence_id:04d}.json"
        )
        if completed["output_directory"] != sequence:
            raise ValueError(
                f"P5 completion record for {sequence_id} does not match {sequence}"
            )
        sequence_key = sequence.split("/", 2)[2]
        scene = load_json(
            self._production / "sequences" / sequence_key / "scene.json"
        )
        mesh = _load_render_mesh(
            self._dataset_root / scene["object_path"],
            self._dataset_root / scene["glb_path"]
            if scene["object_render_asset"] == "glb"
            else None,
            float(completed["object_import_scale"]),
        )
        source = np.load(
            self._dataset_root / scene["mano_path"], allow_pickle=True
        ).item()
        object_state = source[scene["object_id"]]
        frame_numbers = scene["source_frame_numbers"]
        # P5 names its source images starting at 1 while the NPY is zero-indexed.
        indices = np.asarray(frame_numbers, dtype=np.int64) - 1
        object_to_scene = np.repeat(np.eye(4)[None], len(indices), axis=0)
        object_to_scene[:, :3, :3] = Rotation.from_rotvec(
            np.asarray(object_state["rot"])[indices]
        ).as_matrix()
        object_to_scene[:, :3, 3] = np.asarray(
            object_state["trans"], dtype=np.float64
        )[indices] - np.asarray(scene["scene_center_source"], dtype=np.float64)
        return mesh, dict(zip(frame_numbers, object_to_scene, strict=True))

    def read(self, image_index: int, hands_needed: NDArray[np.bool_]) -> Scene:
        """Resolve the source image and pose the recorded mesh in its camera."""
        sequence, _, frame = self._reader.frame_name(image_index).rsplit("/", 2)
        native_frame = int(frame.removeprefix("frame_").removesuffix(".jpg"))
        mesh, object_to_scene = self._sequence_geometry(sequence)
        truth = self._reader.read_ground_truth(image_index)
        hand = truth["hand"]
        hand_mesh = (
            Mesh(
                *decode_mano_mesh(
                    self._layer,
                    hand["mano_pose"],
                    hand["mano_shape"],
                    hand["mano_trans"],
                )
            )
            if hands_needed[0]
            else None
        )
        camera_to_scene = truth["camera"]["camera_to_world"]
        object_to_camera = (
            np.linalg.inv(camera_to_scene.astype(np.float64))
            @ object_to_scene[native_frame]
        )
        target = ObjectMesh(
            mesh, object_to_camera.astype(np.float32), self._sequence_ids[sequence]
        )
        return Scene(camera_to_scene, (hand_mesh,), (target,))

    def close(self) -> None:
        self._sequence_geometry.cache_clear()
        self._reader.close_h5_handle()


def main() -> None:
    """Build the full installed SynGraspXL annotation from P5 source assets."""
    config = BuildConfig()
    truth = config.annotation_dir / "SynGraspXL_GroundTruth_packed.h5"
    reader = open_syngraspxl_ground_truth_reader(truth, config.dataset_root)
    source_index = SynGraspXLDatasetIndex.from_frame_names(truth, reader.frame_names)
    build_proximity_field(
        ground_truth_path=truth,
        output_path=config.annotation_dir / "SynGraspXL_ProximityField.h5",
        hand_slots=("hand",),
        open_reader=partial(SynGraspXLSceneSource, truth, config.dataset_root),
        workers=config.workers,
        source_index=source_index,
        reuse_surfaces_across_sequences=False,
    )


if __name__ == "__main__":
    main()
