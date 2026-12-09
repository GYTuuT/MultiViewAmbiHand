"""Build SHOW3D training truth from prepared JSONL; source files stay read-only."""

from __future__ import annotations

import csv
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

sys.path.insert(0, os.getcwd())

import numpy as np
import torch
import trimesh

from common.kinematics.mano import (
    Mano_Rotvec_Mean_Left,
    Mano_Rotvec_Mean_Right,
    RotVectorManolayer,
)
from common.utils.geometry import RotationCvt
from common.utils.io import atomic_replace_h5, write_h5_tree
from data.SHOW3D.dataset_reader_h5 import pack_show3d_hand_payload
from data.SHOW3D.frame_ops import compute_joint_validity, project_camera_points
from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["build_show3d_ground_truth"]

VIEWS = ("headset0", "headset1", *(f"rig{i}" for i in range(8)))
PACKED_NAME = "SHOW3D_GroundTruth_packed.h5"
UNAVAILABLE_MODELS = frozenset({"cancoke", "clock", "keyboard2", "mug3", "windex"})
OBJECT_SOURCE = "https://raw.githubusercontent.com/facebookresearch/show3d/main/show3d/assets/objects"


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Local entry settings for CPU annotation construction.

    source_root, annotation_dir, mano_model_dir are filesystem paths.
    mano_batch_size bounds CPU FK batches; torch_threads limits entry-owned
    CPU parallelism. No image decoding, source rewriting or split creation.
    """

    source_root: Path
    annotation_dir: Path
    mano_model_dir: Path
    mano_batch_size: int = 128
    torch_threads: int = 4


def build_show3d_ground_truth(
    source_root: str | Path,
    annotation_dir: str | Path,
    mano_model_dir: str | Path,
    sequence_names: Sequence[str] | None = None,
    mano_batch_size: int = 128,
) -> Path:
    """Write image-leaf packed truth, retaining missing observations and time.

    Parameters
    ----------
    source_root : str or pathlib.Path
        Prepared root containing scenes.csv and scenes/<subject>/<scene>/.
        CSV split fields are ignored; every listed scene is training data.
    annotation_dir : str or pathlib.Path
        Destination directory. Subset trials must use a separate directory.
    mano_model_dir : str or pathlib.Path
        Existing left/right MANO assets, in the repository tensor format.
    sequence_names : sequence of str or None
        Optional subject/scene names for bounded correctness trials.
    mano_batch_size : int, default=128
        Maximum CPU native-root MANO batch. Finger offsets receive side mean.

    Returns
    -------
    pathlib.Path
        Complete SHOW3D_GroundTruth_packed.h5, atomically replacing the target.

    Side Effects
    ------------
    Write a temporary H5 and replace the destination only on success. Read
    one scene's JSONL at a time. No source, JPEG or split file is modified.

    Notes
    -----
    Joints use smplx fingertips and corrected-left shapedirs. Hand payloads
    require a source fit and valid camera; accepted/image support separately
    define model eligibility. World is the instantaneous body-rig frame.
    """
    root = Path(source_root)
    with (root / "scenes.csv").open(newline="", encoding="utf-8") as stream:
        scenes = {
            f"{row['subject_id']}/{row['scene_id']}": row
            for row in csv.DictReader(stream)
        }
    sequences = sorted(scenes if sequence_names is None else sequence_names)
    layers = {
        side: RotVectorManolayer(
            str(mano_model_dir),
            side,
            set_root_as_origin=False,
            finger_tips_mode="smplx",
        )
        for side in ("left", "right")
    }
    if (
        torch.sum(
            torch.abs(
                layers["left"].shapedirs[:, 0, :]
                - layers["right"].shapedirs[:, 0, :]
            )
        )
        < 1
    ):
        layers["left"] = RotVectorManolayer(
            str(mano_model_dir),
            "left",
            set_root_as_origin=False,
            fix_left_shapedirs=True,
            finger_tips_mode="smplx",
        )
    target = Path(annotation_dir) / PACKED_NAME
    frame_names, indexmap, times, agt_ids = [], [], [], []
    image_valid, camera_valid, hand_valid, object_valid = [], [], [], []
    object_names = sorted({scenes[s]["object_alias"] for s in sequences} - {"none"})
    object_indices = {name: i for i, name in enumerate(object_names)}
    sequence_objects = [
        object_indices.get(scenes[s]["object_alias"], -1) for s in sequences
    ]
    phases = np.asarray(
        [int(scenes[s]["source_phase"]) for s in sequences], np.int64
    )
    mesh_available = np.asarray(
        [name not in UNAVAILABLE_MODELS for name in object_names], np.bool_
    )
    image_sizes = None
    with atomic_replace_h5(target) as store:
        for name, available in zip(object_names, mesh_available):
            if not available:
                continue
            scene = trimesh.load_scene(
                root / "object_models" / f"{name}.glb",
                process=False,
                skip_materials=True,
            )
            mesh = cast(trimesh.Trimesh, scene.to_geometry())
            vertices = np.asarray(mesh.vertices, np.float32) * 0.001
            faces = np.asarray(mesh.faces, np.int32)
            # Non-finite external coordinates and out-of-range indices can
            # survive H5 serialization and corrupt distant training/rendering.
            if (
                not np.isfinite(vertices).all()
                or np.any(faces < 0)
                or np.any(faces >= len(vertices))
            ):
                raise ValueError(f"Invalid canonical geometry: {name}")
            write_h5_tree(
                store,
                f"metadata/object_models/{name}",
                {
                    "verts": vertices,
                    "faces": faces,
                    "source": f"{OBJECT_SOURCE}/{name}.glb",
                },
            )
        for sequence_idx, sequence in enumerate(sequences):
            directory = root / scenes[sequence]["scene_directory"]
            labels = [
                json.loads(line)
                for line in (directory / "labels.jsonl").open(encoding="utf-8")
            ]
            # These fields join distinct source identities; shape checks cannot
            # reveal a scene/time mismatch before it becomes wrong supervision.
            indices = np.asarray([row["frame_index"] for row in labels])
            if np.any(indices % 4 != phases[sequence_idx]):
                raise ValueError(f"Sampling phase mismatch: {sequence}")
            if np.any(np.diff(indices) <= 0) or np.any(
                np.diff([row["timestamp"] for row in labels]) <= 0
            ):
                raise ValueError(f"Non-increasing frame identity/time: {sequence}")
            beta = np.asarray(
                json.loads((directory / "profile_mano.json").read_text())["betas"],
                np.float32,
            )
            world_hands = {
                side: _decode_world_hands(
                    labels, side, layers[side], beta, mano_batch_size
                )
                for side in layers
            }
            for ordinal, row in enumerate(labels):
                if f"{row['subject_id']}/{row['scene_id']}" != sequence:
                    raise ValueError(
                        f"Scene identity mismatch in {directory}: {row['sample_id']}"
                    )
                sizes = np.asarray(
                    [row["views"][v]["image_size_wh"] for v in VIEWS], np.int64
                )
                if image_sizes is None:
                    image_sizes = sizes
                elif not np.array_equal(image_sizes, sizes):
                    raise ValueError(
                        f"View image dimensions changed: {row['sample_id']}"
                    )
                for view_idx, view in enumerate(VIEWS):
                    camera = row["views"][view]
                    name = (
                        Path(scenes[sequence]["scene_directory"]) / camera["image"]
                    ).as_posix()
                    intrinsics = np.asarray(camera["K"], np.float32)
                    twc = np.asarray(
                        camera["T_world_from_camera_mm"], np.float64
                    ).copy()
                    twc[:3, 3] *= 0.001
                    payload = {
                        "camera": np.r_[
                            intrinsics.reshape(-1), twc.reshape(-1)
                        ].astype(np.float32)
                    }
                    valid = [False, False]
                    if camera["pose_valid"]:
                        tcw = np.linalg.inv(twc)
                        for side_idx, side in enumerate(("left", "right")):
                            world = world_hands[side].get(ordinal)
                            if world is None:
                                continue
                            joints = (
                                world["joints"] @ tcw[:3, :3].T + tcw[:3, 3]
                            ).astype(np.float32)
                            pose = np.r_[
                                RotationCvt.rmt_2_rvc(
                                    tcw[:3, :3] @ world["root_rotation"]
                                ),
                                world["fingers"],
                            ].astype(np.float32)
                            native = row["hands"][side]
                            payload[f"hand_{side}"] = pack_show3d_hand_payload(
                                {
                                    "is_right": side == "right",
                                    "accepted": native["accepted"],
                                    "confidence": native["mano"]["confidence"],
                                    "joint3d": joints,
                                    "mano_pose": pose,
                                    "mano_shape": beta,
                                    "mano_trans": joints[0],
                                }
                            )
                            width, height = sizes[view_idx]
                            valid[side_idx] = bool(
                                native["accepted"]
                                and camera["image_valid"]
                                and compute_joint_validity(
                                    joints,
                                    project_camera_points(joints, intrinsics),
                                    (int(height), int(width)),
                                ).any()
                            )
                        if row["object_valid"]:
                            obj = row["object_pose"]
                            two = np.eye(4)
                            two[:3, :3] = obj["R"]
                            two[:3, 3] = np.asarray(obj["t"]).reshape(3) * 0.001
                            payload["obj"] = np.r_[
                                sequence_objects[sequence_idx],
                                obj["confidence"],
                                (tcw @ two).reshape(-1),
                            ].astype(np.float32)
                    write_h5_tree(store, name, payload)
                    frame_names.append(name)
                    indexmap.append((sequence_idx, view_idx, row["frame_index"]))
                    times.append(row["timestamp"])
                    agt_ids.append(row["agt_frame_id"])
                    image_valid.append(camera["image_valid"])
                    camera_valid.append(camera["pose_valid"])
                    hand_valid.append(valid)
                    object_valid.append(row["object_valid"])
            print(
                f"SHOW3D {sequence_idx + 1}/{len(sequences)} {sequence}: {len(labels)} moments",
                flush=True,
            )
        write_h5_tree(
            store,
            "metadata",
            {
                "frame_names": np.asarray(frame_names, dtype=object),
                "frame_indexmap": np.asarray(indexmap, np.int64),
                "sequence_names": np.asarray(sequences, dtype=object),
                "view_names": np.asarray(VIEWS, dtype=object),
                "view_image_sizes_wh": image_sizes,
                "frame_timestamps_s": np.asarray(times, np.float64),
                "frame_agt_ids": np.asarray(agt_ids, np.int64),
                "frame_image_valid": np.asarray(image_valid, np.bool_),
                "frame_camera_pose_valid": np.asarray(camera_valid, np.bool_),
                "frame_hand_valid": np.asarray(hand_valid, np.bool_),
                "frame_object_valid": np.asarray(object_valid, np.bool_),
                "object_names": np.asarray(object_names, dtype=object),
                "sequence_object_indices": np.asarray(sequence_objects, np.int64),
                "sequence_sampling_phases": phases,
                "object_mesh_available": mesh_available,
            },
        )
    return target


def _decode_world_hands(labels, side, layer, beta, batch_size):
    mean = Mano_Rotvec_Mean_Left if side == "left" else Mano_Rotvec_Mean_Right
    selected = [
        i
        for i, row in enumerate(labels)
        if row["hands"][side]["mano"] is not None
        and row["hands"][side]["mano"]["pose_parameters"] is not None
        and row["hands"][side]["mano"]["global_transform"] is not None
    ]
    result = {}
    for start in range(0, len(selected), batch_size):
        ordinals = selected[start : start + batch_size]
        hands = [labels[i]["hands"][side]["mano"] for i in ordinals]
        transforms = torch.tensor(
            [h["global_transform"] for h in hands], dtype=torch.float32
        )
        fingers = torch.tensor(
            [h["pose_parameters"] for h in hands], dtype=torch.float32
        ) + torch.tensor(mean[3:])
        with torch.inference_mode():
            joints = layer.forward_joints(
                transforms[:, :3].reshape(-1, 1, 3),
                fingers.reshape(-1, 15, 3),
                torch.from_numpy(beta).expand(len(hands), -1),
                transforms[:, 3:],
            ).numpy()
            roots = RotationCvt.rvc_2_rmt(transforms[:, :3]).numpy()
        for k, ordinal in enumerate(ordinals):
            reference = labels[ordinal]["hands"][side]["mano_joints_world_mm"]
            if reference is not None:
                np.testing.assert_allclose(
                    joints[k] * 1000, reference, atol=0.001, rtol=0
                )
            result[ordinal] = {
                "joints": joints[k],
                "root_rotation": roots[k],
                "fingers": fingers[k].numpy(),
            }
    return result


def main() -> None:
    paths = PROJECT_PATH_MANAGER.show3d
    config = H5AnnotationBuildConfig(
        paths.root, paths.annotation_dir, PROJECT_PATH_MANAGER.mano_model_dir
    )
    torch.set_num_threads(config.torch_threads)
    target = build_show3d_ground_truth(
        config.source_root,
        config.annotation_dir,
        config.mano_model_dir,
        mano_batch_size=config.mano_batch_size,
    )
    print(f"Built {target}", flush=True)


if __name__ == "__main__":
    main()
