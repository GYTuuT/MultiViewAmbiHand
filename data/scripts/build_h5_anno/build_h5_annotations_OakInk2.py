"""Build OakInk2 packed bimanual truth from JPEG-aligned preview annotations.

The entry writes one complete training H5. Source data remain read-only.
"""

from __future__ import annotations

import os
import pickle
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, os.getcwd())

import numpy as np
import torch
import trimesh
from tqdm import tqdm

from common.kinematics import RotMatrixManolayer
from common.utils.geometry import RotationCvt
from common.utils.io import H5ReadWriteStore, atomic_replace_h5, write_h5_tree
from data.OakInk.dataset_reader_h5 import (
    pack_oakink_camera_payload,
    pack_oakink_hand_payload,
)
from data.OakInk2.dataset_reader_h5 import pack_oakink2_obj_payload
from data.OakInk2.frame_ops import compute_joint_validity, project_camera_points
from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["H5AnnotationBuildConfig", "build_oakink2_ground_truth"]

PACKED_NAME = "OakInk2_GroundTruth_packed.h5"
IMAGE_SIZE = np.array([848, 480], dtype=np.int64)


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Configure one complete local build without changing library state.

    Attributes
    ----------
    source_root, annotation_dir, mano_model_dir : pathlib.Path
        JPEG/pickle root, output H5 folder and native MANO assets.
    sequence_names : tuple[str, ...] or None
        Explicit source subset; None discovers all anno_preview pickles.
    mano_batch_size : int
        CPU world-space joint decoding batch size, default 512.
    """

    source_root: Path
    annotation_dir: Path
    mano_model_dir: Path
    sequence_names: tuple[str, ...] | None = None
    mano_batch_size: int = 512


def build_oakink2_ground_truth(
    source_root: str | Path,
    annotation_dir: str | Path,
    mano_model_dir: str | Path,
    sequence_names: Sequence[str] | None = None,
    mano_batch_size: int = 512,
) -> Path:
    """Write JPEG-leaf truth with native hand identity and all object poses.

    World-space MANO is decoded once per RGB moment. Each camera then receives
    its own joints, root rotation, wrist translation and object transforms.
    Source quaternions already contain full pose; no mean or left shape-basis
    correction is applied. Fingertips follow manopth, including left middle 445.

    Parameters
    ----------
    source_root : str or pathlib.Path
        Root containing data/, anno_preview/ and object_raw/align_ds/.
    annotation_dir : str or pathlib.Path
        Destination for OakInk2_GroundTruth_packed.h5.
        Use a separate temporary directory for a trial source subset.
    mano_model_dir : str or pathlib.Path
        Native MANO_LEFT.pkl and MANO_RIGHT.pkl assets from the path registry.
    sequence_names : sequence of str or None, default=None
        Selected pickle stems. None includes all installed preview annotations.
    mano_batch_size : int, default=512
        Number of moments decoded together on CPU; does not change row order.

    Returns
    -------
    pathlib.Path
        Complete packed H5 path.

    Side Effects
    ------------
    Atomically replaces the complete training H5 after successful writing.
    Sources stay read-only. Logs progress without decoding source images.
    """
    root, output = Path(source_root), Path(annotation_dir)
    sequences = sorted(
        sequence_names
        if sequence_names is not None
        else (path.stem for path in (root / "anno_preview").glob("*.pkl"))
    )
    if not sequences:
        raise ValueError(
            f"No selected preview annotations under {root / 'anno_preview'}"
        )
    layers = {
        side: RotMatrixManolayer(
            str(mano_model_dir),
            side,
            set_root_as_origin=True,
            fix_left_shapedirs=False,
            finger_tips_mode="manopth",
        ).eval()
        for side in ("left", "right")
    }
    frame_names: list[str] = []
    indexmap: list[tuple[int, int, int]] = []
    image_indices: list[int] = []
    hand_validity: list[list[bool]] = []
    object_indices: dict[str, int] = {}
    roles: list[list[str]] = []
    serials: list[str] = []
    target = output / PACKED_NAME
    with atomic_replace_h5(target) as store:
        for seq_idx, sequence in enumerate(sequences):
            with (root / "anno_preview" / f"{sequence}.pkl").open("rb") as stream:
                annotation = pickle.load(stream)
            if seq_idx == 0:
                serials = sorted(annotation["cam_def"])
            elif set(annotation["cam_def"]) != set(serials):
                raise ValueError(f"Camera serial set changed in {sequence}")
            roles.append([annotation["cam_def"][s] for s in serials])
            fids = list(annotation["frame_id_list"])
            _check_images(root, sequence, serials, fids)
            world_hands = {
                side: _decode_world_hand(
                    annotation, fids, prefix, layers[side], mano_batch_size
                )
                for side, prefix in (("left", "lh"), ("right", "rh"))
            }
            cameras = {}
            for serial, role in zip(serials, roles[-1], strict=True):
                extrinsics = np.stack(
                    [annotation["cam_extr"][role][fid] for fid in fids]
                ).astype(np.float32)
                cameras[serial] = {
                    "extrinsics": extrinsics,
                    "intrinsics": np.stack(
                        [annotation["cam_intr"][role][fid] for fid in fids]
                    ).astype(np.float32),
                    "camera_to_world": np.linalg.inv(extrinsics),
                    "hands": {
                        side: _camera_hand(world, extrinsics)
                        for side, world in world_hands.items()
                    },
                }
            obj_ids = annotation["obj_list"]
            for obj_id in obj_ids:
                object_indices.setdefault(obj_id, len(object_indices))
            obj_indices = np.asarray([object_indices[o] for o in obj_ids], np.int64)
            for ordinal, fid in enumerate(tqdm(fids, desc=sequence, unit="moment")):
                world_objects = np.stack(
                    [annotation["obj_transf"][obj][fid] for obj in obj_ids]
                ).astype(np.float32)
                for view_idx, serial in enumerate(serials):
                    camera = cameras[serial]
                    extr = camera["extrinsics"][ordinal]
                    intr = camera["intrinsics"][ordinal]
                    objects_camera = extr @ world_objects
                    if not np.isfinite(objects_camera).all():
                        raise ValueError(
                            f"Non-finite object poses: {sequence}/{fid}/{serial}"
                        )
                    name = f"data/{sequence}/{serial}/{fid:06d}.jpg"
                    payload: dict[str, Any] = {
                        "camera": pack_oakink_camera_payload(
                            {
                                "intrinsics": intr,
                                "camera_to_world": camera["camera_to_world"][
                                    ordinal
                                ],
                            }
                        ),
                        "obj": pack_oakink2_obj_payload(obj_indices, objects_camera),
                    }
                    validity = []
                    for side in ("left", "right"):
                        world = world_hands[side]
                        camera_hand = camera["hands"][side]
                        joints = camera_hand["joints"][ordinal]
                        payload[f"hand_{side}"] = pack_oakink_hand_payload(
                            {
                                "is_right": side == "right",
                                "joint3d": joints,
                                "mano_pose": camera_hand["pose"][ordinal],
                                "mano_shape": world["betas"][ordinal],
                                "mano_trans": joints[0],
                            }
                        )
                        support = compute_joint_validity(
                            joints,
                            project_camera_points(joints, intr),
                            (int(IMAGE_SIZE[1]), int(IMAGE_SIZE[0])),
                        )
                        validity.append(bool(support.any()))
                    write_h5_tree(store, name, payload)
                    frame_names.append(name)
                    indexmap.append((seq_idx, view_idx, fid))
                    image_indices.append(ordinal)
                    hand_validity.append(validity)
            del annotation, world_hands, cameras
        model_paths = _write_models(store, root, tuple(object_indices))
        write_h5_tree(
            store,
            "metadata",
            {
                "frame_names": np.asarray(frame_names, dtype=object),
                "frame_indexmap": np.asarray(indexmap, dtype=np.int64),
                "frame_image_indices": np.asarray(image_indices, dtype=np.int64),
                "frame_hand_valid": np.asarray(hand_validity, dtype=np.bool_),
                "sequence_names": np.asarray(sequences, dtype=object),
                "view_names": np.asarray(serials, dtype=object),
                "view_roles": np.asarray(roles, dtype=object),
                "image_size": IMAGE_SIZE,
                "object_ids": np.asarray(list(object_indices), dtype=object),
                "object_model_paths": np.asarray(model_paths, dtype=object),
            },
        )
    print(
        f"Built {len(frame_names)} rows, {len(sequences)} sequences, "
        f"{len(object_indices)} models: {target}"
    )
    return target


def _decode_world_hand(annotation, fids, prefix, layer, batch_size):
    rotations = RotationCvt.quat_2_rmt(
        torch.cat(
            [annotation["raw_mano"][fid][f"{prefix}__pose_coeffs"] for fid in fids]
        ).float()
    )
    betas = torch.cat(
        [annotation["raw_mano"][fid][f"{prefix}__betas"] for fid in fids]
    ).float()
    translations = torch.cat(
        [annotation["raw_mano"][fid][f"{prefix}__tsl"] for fid in fids]
    ).float()
    joints = []
    with torch.inference_mode():
        for start in range(0, len(fids), batch_size):
            end = start + batch_size
            joints.append(
                layer.forward_joints(
                    rotations[start:end, :1],
                    rotations[start:end, 1:],
                    betas[start:end],
                    translations[start:end],
                )
            )
    return {
        "joints": torch.cat(joints).numpy(),
        "rotations": rotations.numpy(),
        "finger_pose": RotationCvt.rmt_2_rvc(rotations[:, 1:])
        .reshape(-1, 45)
        .numpy(),
        "betas": betas.numpy(),
    }


def _camera_hand(world, extrinsics):
    rotations = extrinsics[:, :3, :3]
    roots = rotations @ world["rotations"][:, 0]
    return {
        "joints": world["joints"] @ rotations.transpose(0, 2, 1)
        + extrinsics[:, None, :3, 3],
        "pose": np.concatenate(
            (RotationCvt.rmt_2_rvc(roots), world["finger_pose"]), axis=1
        ),
    }


def _check_images(root, sequence, serials, fids):
    expected = {f"{fid:06d}.jpg" for fid in fids}
    for serial in serials:
        folder = root / "data" / sequence / serial
        actual = {entry.name for entry in folder.glob("*.jpg")}
        if actual != expected:
            raise ValueError(
                f"JPEG membership differs in {folder}: "
                f"missing={sorted(expected - actual)[:5]}, "
                f"extra={sorted(actual - expected)[:5]}"
            )


def _write_models(store: H5ReadWriteStore, root: Path, object_ids: tuple[str, ...]):
    model_paths = []
    for obj_id in object_ids:
        folder = root / "object_raw" / "align_ds" / obj_id
        paths = [p for p in folder.iterdir() if p.suffix.lower() in {".obj", ".ply"}]
        (path,) = paths
        mesh = cast(
            trimesh.Trimesh,
            trimesh.load(path, process=False, skip_materials=True, force="mesh"),
        )
        write_h5_tree(
            store,
            f"metadata/object_models/{obj_id}",
            {
                "verts": np.asarray(mesh.vertices, dtype=np.float32),
                "faces": np.asarray(mesh.faces, dtype=np.int32),
            },
        )
        model_paths.append(str(path.relative_to(root)))
    return model_paths


def main() -> None:
    """Build the installed source set using bounded CPU MANO batches."""
    paths = PROJECT_PATH_MANAGER.oakink2
    config = H5AnnotationBuildConfig(
        paths.root, paths.annotation_dir, PROJECT_PATH_MANAGER.mano_model_dir
    )
    torch.set_num_threads(1)
    build_oakink2_ground_truth(
        config.source_root,
        config.annotation_dir,
        config.mano_model_dir,
        config.sequence_names,
        config.mano_batch_size,
    )


if __name__ == "__main__":
    main()
