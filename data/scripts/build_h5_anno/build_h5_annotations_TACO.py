"""Build TACO packed truth from the installed four-exo JPEG subset."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.getcwd())

import csv
import json
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import trimesh
from tqdm import tqdm

from common.utils.geometry import RotationCvt
from common.utils.io import atomic_replace_h5, write_h5_tree
from data.TACO.dataset_reader_h5 import (
    pack_taco_camera_payload,
    pack_taco_hand_payload,
    pack_taco_obj_payload,
)
from data.TACO.frame_ops import compute_joint_validity, project_camera_points
from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["H5AnnotationBuildConfig", "build_taco_ground_truth", "main"]

PACKED_NAME = "TACO_GroundTruth_packed.h5"
EXO_CAMERAS = ("22139911", "22139909", "22139946", "22139905")
VIEW_NAMES = EXO_CAMERAS
IMAGE_SIZE = np.asarray([512, 376], dtype=np.int64)


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Select one local build while keeping source observations read-only.

    Attributes
    ----------
    source_root, annotation_dir : pathlib.Path
        Installed TACO subset and the packed-H5 output directory.
    sequence_names : tuple[str, ...] or None
        Optional trial members from selected_sequences.csv. Trial builds
        should use a separate output directory; None builds the full subset.
    """

    source_root: Path = PROJECT_PATH_MANAGER.taco.root
    annotation_dir: Path = PROJECT_PATH_MANAGER.taco.annotation_dir
    sequence_names: tuple[str, ...] | None = None


def build_taco_ground_truth(
    source_root: str | Path,
    annotation_dir: str | Path,
    sequence_names: Sequence[str] | None = None,
) -> Path:
    """Convert native world geometry into four OpenCV-camera observations.

    Native PKL key ordinal+1, video ordinal and NPY axis zero are associated
    using the release's indexing convention. Equal lengths do not establish
    exposure synchronization. Source joints are authoritative and already
    use natural order; MANO pose is full axis-angle with no added mean.
    The native left shape basis is retained (fix_left_shapedirs=False).

    Parameters
    ----------
    source_root : str or pathlib.Path
        Root containing selection/, images/, hand/object poses and cameras.
    annotation_dir : str or pathlib.Path
        Destination directory for TACO_GroundTruth_packed.h5.
    sequence_names : sequence of str or None
        Optional explicit sequence IDs within the installed selection.

    Returns
    -------
    pathlib.Path
        Packed annotation file with unique JPEG keys and global row metadata.

    Side Effects
    ------------
    Writes an atomic replacement H5, including canonical object meshes in
    metres. Source JPEGs, poses and models remain unchanged.
    """
    root = Path(source_root)
    with (root / "selection/selected_sequences.csv").open(newline="") as stream:
        selection = {row["sequence_id"]: row for row in csv.DictReader(stream)}
    sequences = sorted(selection if sequence_names is None else sequence_names)
    if not sequences:
        raise ValueError(f"No selected TACO sequences in {root}")
    frame_names = []
    indexmap = []
    hand_validity = []
    source_statuses = []
    source_intrinsics = []
    source_distortions = []
    objects: dict[str, int] = {}
    target = Path(annotation_dir) / PACKED_NAME
    with atomic_replace_h5(target) as store:
        for seq_idx, sequence in enumerate(tqdm(sequences, desc="TACO", unit="seq")):
            row = selection[sequence]
            if row["calib_status"] == "bad_hand_pose":
                raise ValueError(f"Sequence-level bad hand annotation: {sequence}")
            bad_cameras = set(row["calib_bad_cams"].split(";")) & set(EXO_CAMERAS)
            if row["calib_status"] == "bad" and bad_cameras:
                raise ValueError(
                    f"Bad retained cameras in {sequence}: {bad_cameras}"
                )
            source_statuses.append(row["calib_status"])
            count = int(row["n_frames"])
            calibration = json.loads(
                (
                    root
                    / "Allocentric_Camera_Parameters"
                    / sequence
                    / "calibration.json"
                ).read_text()
            )
            joints_world = np.load(
                root / "Hand_Poses" / sequence / "hand_joints.npy"
            )
            if joints_world.shape != (count, 2, 21, 3):
                raise ValueError(f"Video/annotation dimensions differ in {sequence}")
            hands = {}
            for side in ("left", "right"):
                hand_dir = root / "Hand_Poses" / sequence
                with (hand_dir / f"{side}_hand.pkl").open("rb") as stream:
                    poses = pickle.load(stream)
                keys = [f"{i + 1:05d}" for i in range(count)]
                if set(poses) != set(keys):
                    raise ValueError(
                        f"Non-contiguous source hand keys: {sequence}/{side}"
                    )
                pose = np.stack(
                    [np.asarray(poses[key]["hand_pose"]) for key in keys]
                ).astype(np.float32)
                with (hand_dir / f"{side}_hand_shape.pkl").open("rb") as stream:
                    beta = np.asarray(
                        pickle.load(stream)["hand_shape"], dtype=np.float32
                    )
                hands[side] = (pose, beta)
            object_poses = []
            obj_indices = []
            for role in ("tool", "target"):
                (path,) = (root / "Object_Poses" / sequence).glob(f"{role}_*.npy")
                object_id = path.stem.split("_", 1)[1]
                objects.setdefault(object_id, len(objects))
                obj_indices.append(objects[object_id])
                poses = np.load(path)
                if poses.shape != (count, 4, 4):
                    raise ValueError(f"Video/object length mismatch: {path}")
                object_poses.append(poses)
            objects_world = np.stack(object_poses, axis=1).astype(np.float32)
            cameras = []
            ks, distortions = [], []
            for view in VIEW_NAMES:
                camera = calibration[view]
                intrinsics = np.asarray(camera["K"], dtype=np.float32).reshape(3, 3)
                extrinsic = np.eye(4, dtype=np.float32)
                extrinsic[:3, :3] = np.asarray(camera["R"]).reshape(3, 3)
                extrinsic[:3, 3] = camera["T"]
                extrinsics = np.broadcast_to(extrinsic, (count, 4, 4))
                distortions.append(np.asarray(camera["distCoeff"], dtype=np.float32))
                image_dir = root / "images/exo" / sequence / view
                actual = {p.name for p in image_dir.glob("*.jpg")}
                expected = {f"{i:06d}.jpg" for i in range(count)}
                if actual != expected:
                    raise ValueError(
                        f"JPEG ordinal membership mismatch: {image_dir}"
                    )
                ks.append(intrinsics)
                rotations = extrinsics[:, :3, :3]
                translations = extrinsics[:, :3, 3]
                camera_hands = {}
                for hand_idx, side in enumerate(("left", "right")):
                    pose, beta = hands[side]
                    joints = (
                        np.einsum(
                            "tij,tkj->tki", rotations, joints_world[:, hand_idx]
                        )
                        + translations[:, None]
                    )
                    root_rotation = rotations @ RotationCvt.rvc_2_rmt(pose[:, :3])
                    camera_pose = pose.copy()
                    camera_pose[:, :3] = RotationCvt.rmt_2_rvc(root_rotation)
                    camera_hands[side] = (joints, camera_pose, beta)
                cameras.append(
                    (
                        intrinsics,
                        np.linalg.inv(extrinsics),
                        camera_hands,
                        extrinsics[:, None] @ objects_world,
                        image_dir,
                    )
                )
            source_intrinsics.append(ks)
            source_distortions.append(distortions)
            for ordinal in range(count):
                for view_idx, (
                    intrinsics,
                    camera_to_world,
                    camera_hands,
                    obj,
                    image_dir,
                ) in enumerate(cameras):
                    name = (
                        (image_dir / f"{ordinal:06d}.jpg")
                        .relative_to(root)
                        .as_posix()
                    )
                    payload = {
                        "camera": pack_taco_camera_payload(
                            {
                                "intrinsics": intrinsics,
                                "camera_to_world": camera_to_world[ordinal],
                            }
                        ),
                        "obj": pack_taco_obj_payload(
                            np.asarray(obj_indices, dtype=np.int64), obj[ordinal]
                        ),
                    }
                    valid = []
                    for side in ("left", "right"):
                        joints, pose, beta = camera_hands[side]
                        payload[f"hand_{side}"] = pack_taco_hand_payload(
                            {
                                "is_right": side == "right",
                                "joint3d": joints[ordinal],
                                "mano_pose": pose[ordinal],
                                "mano_shape": beta,
                                "mano_trans": joints[ordinal, 0],
                            }
                        )
                        support = compute_joint_validity(
                            joints[ordinal],
                            project_camera_points(joints[ordinal], intrinsics),
                            (int(IMAGE_SIZE[1]), int(IMAGE_SIZE[0])),
                        )
                        valid.append(bool(support.any()))
                    write_h5_tree(store, name, payload)
                    frame_names.append(name)
                    indexmap.append((seq_idx, view_idx, ordinal))
                    hand_validity.append(valid)
        model_paths = []
        for object_id in objects:
            path = root / "Object_Models" / f"{object_id}_cm.obj"
            mesh = cast(
                trimesh.Trimesh,
                trimesh.load(path, process=False, skip_materials=True, force="mesh"),
            )
            write_h5_tree(
                store,
                f"metadata/object_models/{object_id}",
                {
                    "verts": np.asarray(mesh.vertices * 0.01, dtype=np.float32),
                    "faces": np.asarray(mesh.faces, dtype=np.int32),
                },
            )
            model_paths.append(path.relative_to(root).as_posix())
        write_h5_tree(
            store,
            "metadata",
            {
                "frame_names": np.asarray(frame_names, dtype=object),
                "frame_indexmap": np.asarray(indexmap, dtype=np.int64),
                "frame_hand_valid": np.asarray(hand_validity, dtype=np.bool_),
                "sequence_names": np.asarray(sequences, dtype=object),
                "view_names": np.asarray(VIEW_NAMES, dtype=object),
                "view_roles": np.asarray(
                    [["allocentric"] * len(VIEW_NAMES)] * len(sequences),
                    dtype=object,
                ),
                "sequence_calib_status": np.asarray(source_statuses, dtype=object),
                "source_intrinsics": np.asarray(source_intrinsics, dtype=np.float32),
                "source_distortion": np.asarray(
                    source_distortions, dtype=np.float32
                ),
                "image_size": IMAGE_SIZE,
                "object_ids": np.asarray(list(objects), dtype=object),
                "object_model_paths": np.asarray(model_paths, dtype=object),
            },
        )
    print(f"Built {len(frame_names)} rows / {len(sequences)} sequences: {target}")
    return target


def main() -> None:
    """Build the complete registered TACO subset with local entry settings."""
    config = H5AnnotationBuildConfig()
    build_taco_ground_truth(
        config.source_root, config.annotation_dir, config.sequence_names
    )


if __name__ == "__main__":
    main()
