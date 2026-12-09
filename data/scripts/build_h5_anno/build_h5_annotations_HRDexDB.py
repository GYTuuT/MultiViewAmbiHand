"""Build calibrated HRDexDB Human annotations for the prepared five-view JPEGs."""

from __future__ import annotations

import csv
import json
import os
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

sys.path.insert(0, os.getcwd())

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from common.kinematics.mano import RotMatrixManolayer
from common.utils.io import atomic_replace_h5, write_h5_tree
from data.HRDexDB.dataset_reader_h5 import (
    EXO_VIEWS,
    FRAME_STRIDE,
    IMAGE_HW,
    JPEG_DIRECTORY,
    PACKED_NAME,
    SOURCE_FPS,
    pack_hand_payload,
)
from data.HRDexDB.frame_ops import compute_joint_support
from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["build_hrdexdb_ground_truth"]

_FK_TOLERANCE_M = 0.0001


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_frame_ids(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    video_ids = np.array(
        [int(row["video_frame_id"]) for row in rows], dtype=np.int64
    )
    annotation_ids = np.array(
        [int(row["annotation_frame_id"]) for row in rows], dtype=np.int64
    )
    timestamps = np.array([float(row["timestamp_s"]) for row in rows])
    if (
        not len(video_ids)
        or (video_ids < 0).any()
        or (video_ids % FRAME_STRIDE != 0).any()
        or (np.diff(video_ids) <= 0).any()
        or (annotation_ids < 0).any()
        or (np.diff(annotation_ids) <= 0).any()
        or not np.allclose(timestamps, video_ids / SOURCE_FPS, rtol=0, atol=1e-9)
    ):
        raise ValueError(f"Invalid frame identities or nominal times in {csv_path}")
    return video_ids, annotation_ids


def _load_annotations(source: Path, frame_id: int):
    hand = _read_json(source / f"hand/mano_params/{frame_id:05d}.json")
    obj = np.loadtxt(source / f"object_6d/pose_{frame_id:06d}.txt")
    return hand, obj


def _load_calibration(sequence: Path, serial: str, intrinsics, extrinsics):
    parameters = intrinsics[serial]
    if (parameters["height"], parameters["width"]) != IMAGE_HW:
        raise ValueError(
            f"{sequence}/{serial}: calibration size differs from JPEG size"
        )
    intrinsics_jpeg = np.asarray(
        parameters["intrinsics_undistort"], dtype=np.float64
    )
    cam_from_world = np.eye(4, dtype=np.float64)
    cam_from_world[:3] = extrinsics[serial]
    return intrinsics_jpeg, cam_from_world


@torch.inference_mode()
def _verify_mano(
    layer, rotations_world, shape, joints_world, sequence, annotation_ids
) -> None:
    for start in range(0, len(joints_world), 128):
        batch = slice(start, start + 128)
        rotations = torch.from_numpy(rotations_world[batch]).float()
        joints = torch.from_numpy(joints_world[batch]).float()
        decoded = layer.forward_joints(
            rotations[:, :1],
            rotations[:, 1:],
            torch.from_numpy(shape[batch]).float(),
            joints[:, 0],
        )
        error_m = np.linalg.norm(decoded.numpy() - joints_world[batch], axis=-1)
        bad_frames = np.flatnonzero(~(error_m <= _FK_TOLERANCE_M).all(axis=1))
        if len(bad_frames):
            i = int(bad_frames[0])
            raise ValueError(
                f"{sequence} annotation {annotation_ids[start + i]} diverges from "
                f"right SMPL-X-tip MANO by {error_m[i].max() * 1000:.4f} mm"
            )


def build_hrdexdb_ground_truth(
    source_root: str | Path,
    jpeg_root: str | Path,
    object_model_root: str | Path,
    annotation_dir: str | Path,
    *,
    sequence_names: Sequence[str] | None = None,
) -> Path:
    """Build packed per-view geometry joined by the prepared frame mapping.

    Parameters
    ----------
    source_root : str or Path
        Extracted Human annotations under object/sequence.
    jpeg_root : str or Path
        Prepared five-view JPEGs, frames.csv and per-sequence calibrations.
    object_model_root : str or Path
        Official original assets/mesh directory, containing canonical OBJ files.
    annotation_dir : str or Path
        Output directory for HRDexDB_GroundTruth_packed.h5.
    sequence_names : sequence of str, optional
        Object/sequence paths for a subset build with its own destination.

    Returns
    -------
    Path
        Location of the atomically published packed artifact.

    Side Effects
    ------------
    Replaces the destination only after successful build and validation.
    Reads the right MANO model from the registered asset directory for FK.
    """
    source_root = Path(source_root)
    jpeg_root = Path(jpeg_root)
    object_model_root = Path(object_model_root)
    target = Path(annotation_dir) / PACKED_NAME
    sequences = sorted(
        sequence_names
        if sequence_names is not None
        else (
            path.parent.relative_to(jpeg_root).as_posix()
            for path in jpeg_root.glob("*/*/frames.csv")
        )
    )
    if not sequences or len(set(sequences)) != len(sequences):
        raise ValueError(f"Expected nonempty unique sequences in {jpeg_root}")
    if sequence_names is None:
        source_sequences = {
            path.parent.parent.relative_to(source_root).as_posix()
            for path in source_root.glob("*/*/hand/mano_params")
        }
        if set(sequences) != source_sequences:
            raise ValueError(
                "Prepared and original HRDexDB sequence membership differs"
            )

    object_ids = sorted({Path(sequence).parts[0] for sequence in sequences})
    object_indices = {object_id: idx for idx, object_id in enumerate(object_ids)}
    layer = RotMatrixManolayer(
        str(PROJECT_PATH_MANAGER.mano_model_dir),
        hand_type="right",
        set_root_as_origin=True,
        finger_tips_mode="smplx",
    )
    frame_names = []
    indexmap = []
    source_frame_ids = []
    hand_validity = []
    cameras = np.empty((len(sequences), len(EXO_VIEWS), 25), dtype=np.float32)
    with (
        atomic_replace_h5(target) as store,
        ThreadPoolExecutor(max_workers=8) as readers,
    ):
        for object_id in object_ids:
            relative_obj = Path(object_id) / f"{object_id}.obj"
            with (object_model_root / relative_obj).open("rb") as stream:
                mesh = trimesh.load_mesh(
                    stream, file_type="obj", process=False, skip_materials=True
                )
            write_h5_tree(
                store,
                f"metadata/object_models/{object_id}",
                {
                    "source_path": (Path("assets/mesh") / relative_obj).as_posix(),
                    "verts": np.asarray(mesh.vertices, dtype=np.float32),
                    "faces": np.asarray(mesh.faces, dtype=np.int32),
                },
            )
        for sequence_idx, sequence in enumerate(
            tqdm(sequences, desc="HRDexDB", unit="seq")
        ):
            rgb_sequence = jpeg_root / sequence
            object_idx = object_indices[Path(sequence).parts[0]]
            video_ids, annotation_ids = _read_frame_ids(rgb_sequence / "frames.csv")
            hands, objects = zip(
                *readers.map(
                    partial(_load_annotations, source_root / sequence),
                    annotation_ids,
                ),
                strict=True,
            )
            joints_world = np.stack([hand["joints"] for hand in hands])
            wrist_rotation_world = np.concatenate(
                [hand["global_orient"] for hand in hands]
            )
            finger_rotation_local = np.concatenate(
                [hand["hand_pose"] for hand in hands]
            )
            mano_shape = np.concatenate([hand["betas"] for hand in hands])
            rotations_world = np.concatenate(
                (wrist_rotation_world, finger_rotation_local), axis=1
            )
            _verify_mano(
                layer,
                rotations_world,
                mano_shape,
                joints_world,
                sequence,
                annotation_ids,
            )
            finger_pose = (
                Rotation.from_matrix(finger_rotation_local.reshape(-1, 3, 3))
                .as_rotvec()
                .reshape(-1, 45)
            )
            world_from_object = np.stack(objects)
            expected_jpegs = {f"{frame_id:05d}.jpg" for frame_id in video_ids}
            intrinsics = _read_json(rgb_sequence / "cam_param/intrinsics.json")
            extrinsics = _read_json(rgb_sequence / "cam_param/extrinsics.json")
            for view_idx, serial in enumerate(EXO_VIEWS):
                rgb_directory = Path(sequence) / "rgb" / serial
                with os.scandir(jpeg_root / rgb_directory) as entries:
                    if {
                        entry.name for entry in entries if entry.is_file()
                    } != expected_jpegs:
                        raise ValueError(
                            f"JPEG membership differs from {sequence}/frames.csv in {serial}"
                        )
                k_jpeg, cam_from_world = _load_calibration(
                    rgb_sequence, serial, intrinsics, extrinsics
                )
                cameras[sequence_idx, view_idx] = np.concatenate(
                    (k_jpeg.ravel(), np.linalg.inv(cam_from_world).ravel())
                )
                rotation = cam_from_world[:3, :3]
                joints_camera = joints_world @ rotation.T + cam_from_world[:3, 3]
                projected = joints_camera @ k_jpeg.T
                with np.errstate(divide="ignore", invalid="ignore"):
                    joints_jpeg = projected[..., :2] / projected[..., 2:]
                supported = compute_joint_support(
                    joints_camera, joints_jpeg, IMAGE_HW
                ).any(axis=-1)
                root_pose_camera = Rotation.from_matrix(
                    rotation @ wrist_rotation_world[:, 0]
                ).as_rotvec()
                mano_pose_camera = np.concatenate(
                    (root_pose_camera, finger_pose), axis=1
                )
                hand_payload = pack_hand_payload(
                    joints_jpeg, joints_camera, mano_pose_camera, mano_shape
                )
                camera_from_object = cam_from_world @ world_from_object
                obj_payload = np.empty((len(video_ids), 17), dtype=np.float32)
                obj_payload[:, 0] = object_idx
                obj_payload[:, 1:] = camera_from_object.reshape(-1, 16)
                for i, frame_id in enumerate(video_ids):
                    name = (rgb_directory / f"{frame_id:05d}.jpg").as_posix()
                    write_h5_tree(
                        store, name, {"hand": hand_payload[i], "obj": obj_payload[i]}
                    )
                    frame_names.append(name)
                    indexmap.append((sequence_idx, view_idx, frame_id))
                    source_frame_ids.append(annotation_ids[i])
                    hand_validity.append(supported[i])
        write_h5_tree(
            store,
            "metadata",
            {
                "frame_names": np.asarray(frame_names, dtype=object),
                "frame_indexmap": np.asarray(indexmap, dtype=np.int64),
                "annotation_frame_id": np.asarray(source_frame_ids, dtype=np.int64),
                "frame_hand_valid": np.asarray(hand_validity, dtype=np.bool_),
                "sequence_names": np.asarray(sequences, dtype=object),
                "view_names": np.asarray(EXO_VIEWS, dtype=object),
                "camera": cameras,
                "object_ids": np.asarray(object_ids, dtype=object),
            },
        )
    print(
        f"Built {len(frame_names):,} rows from {len(sequences)} sequences: {target}"
    )
    return target


@dataclass(frozen=True)
class _BuildConfig:
    source_root: Path
    jpeg_root: Path = PROJECT_PATH_MANAGER.hrdexdb.root / JPEG_DIRECTORY
    object_model_root: Path = PROJECT_PATH_MANAGER.hrdexdb.root / "assets/mesh"
    annotation_dir: Path = PROJECT_PATH_MANAGER.hrdexdb.annotation_dir


def main() -> None:
    """Build the registered dataset using HRDEXDB_HUMAN_ROOT as source input."""
    config = _BuildConfig(source_root=Path(os.environ["HRDEXDB_HUMAN_ROOT"]))
    build_hrdexdb_ground_truth(
        config.source_root,
        config.jpeg_root,
        config.object_model_root,
        config.annotation_dir,
    )


if __name__ == "__main__":
    main()
