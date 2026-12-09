"""Build packed EgoEMG V1 annotations for the prepared three-view JPEGs."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh

sys.path.insert(0, os.getcwd())

from common.kinematics.mano import Mano_Rotvec_Mean_Right, RotVectorManolayer
from common.utils.geometry import RotationCvt
from common.utils.io.h5_store import atomic_replace_h5, load_h5_tree, write_h5_tree
from data.EgoEMG.dataset_reader_h5 import HAND_SIDES, PACKED_NAME
from data.EgoEMG.frame_ops import crop_support, project_native
from data.OakInk.dataset_reader_h5 import pack_oakink_hand_payload
from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["build_egoemg_ground_truth", "main"]

_FINGERTIPS = (745, 317, 444, 556, 673)
_REFLECT_X = np.diag([-1.0, 1.0, 1.0])
_VIEW_FIELDS = {
    "frame_camera_timestamps_us": "camera_timestamps_us",
    "frame_source_camera_rows": "camera_rows",
    "frame_source_video_ordinals": "physical_display_ordinals",
    "frame_camera_continuity_segments": "camera_continuity_segment",
}
_SHARED_FIELDS = {
    "frame_target_timestamps_us": "target_timestamps_us",
    "frame_mocap_timestamps_us": "mocap_timestamps_us",
    "frame_mocap_rows": "mocap_rows",
    "frame_hand_native_valid": "native_valid",
    "frame_hand_quality_pass": "hand_quality_pass",
    "frame_fit_residual_mm": "residual_mm",
}


@dataclass(frozen=True)
class _Config:
    """Paths and optional pilot membership for the executable builder."""

    release_root: Path
    dataset_root: Path = PROJECT_PATH_MANAGER.egoemg.root
    annotation_path: Path = PROJECT_PATH_MANAGER.egoemg.annotation_dir / PACKED_NAME
    clip_ids: tuple[str, ...] | None = None


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _object_metadata(release_root, records, rows):
    instances = {}
    clip_instances = []
    clip_object_ids = []
    for row in rows:
        session_path = (
            release_root / records["source"][row] / records["session_id"][row]
        )
        if session_path not in instances:
            instances[session_path] = {
                item["instance_id"]: item["object_id"]
                for item in _load_json(session_path / "session.json")["objects"]
            }
        instance_id = records["objects"][row]
        clip_instances.append(instance_id)
        clip_object_ids.append(instances[session_path][instance_id])
    objects = {
        item["object_id"]: item
        for item in _load_json(release_root / "objects/index.json")["objects"]
    }
    assets = {
        item["asset_id"]: item
        for item in _load_json(release_root / "objects/mesh_manifest.json")["assets"]
    }
    object_ids = list(dict.fromkeys(clip_object_ids))
    object_assets = [objects[object_id]["asset_id"] for object_id in object_ids]
    asset_ids = list(dict.fromkeys(object_assets))
    models = {}
    for asset_id in asset_ids:
        asset = assets[asset_id]
        path = asset["mesh_path"]
        mesh = trimesh.load_mesh(
            release_root / path, process=False, skip_materials=True
        )
        models[asset_id] = {
            "verts": np.asarray(
                mesh.vertices * asset["scale_to_meters"], np.float32
            ),
            "faces": np.asarray(mesh.faces, np.int32),
            "source_path": path,
        }
    return {
        "object_ids": object_ids,
        "object_names": [objects[object_id]["name"] for object_id in object_ids],
        "object_asset_indices": np.asarray(
            [asset_ids.index(asset_id) for asset_id in object_assets], np.int64
        ),
        "sequence_object_indices": np.asarray(
            [object_ids.index(object_id) for object_id in clip_object_ids], np.int64
        ),
        "sequence_object_instance_ids": clip_instances,
        "asset_ids": asset_ids,
        "object_models": models,
    }


def _camera_hands(model, selection, row, world_to_camera):
    """Return finite fitted geometry and full local MANO angles for each hand."""
    for side, column in HAND_SIDES.items():
        pose = selection["mano_pose"][row, :, column]
        shape = selection["mano_beta"][row, :, column]
        placement = selection["mano_world_transform"][row, :, column]
        present = (
            (selection["mocap_rows"][row] >= 0)
            & np.isfinite(pose).all(axis=-1)
            & np.isfinite(shape).all(axis=-1)
            & np.isfinite(placement).all(axis=(-2, -1))
        )
        times = np.flatnonzero(present)
        if not len(times):
            continue
        pose = pose[times].copy()
        shape = shape[times]
        placement = placement[times]
        pose[:, 3:] += np.asarray(Mano_Rotvec_Mean_Right[3:], dtype=np.float32)
        joints_local = model.forward_joints(
            torch.from_numpy(pose[:, :3]),
            torch.from_numpy(pose[:, 3:]),
            torch.from_numpy(shape),
        ).numpy()
        root = RotationCvt.rvc_2_rmt(pose[:, :3])
        if side == "left":
            joints_local[..., 0] *= -1
            root = _REFLECT_X @ root @ _REFLECT_X
            pose.reshape(-1, 16, 3)[:, 1:, 1:] *= -1
        joints_world = (
            joints_local @ placement[:, :3, :3].transpose(0, 2, 1)
            + placement[:, None, :3, 3]
        )
        world_root = placement[:, :3, :3] @ root
        cam_from_world = world_to_camera[times]
        cam_rotations = cam_from_world[..., :3, :3]
        joints_cam = (
            joints_world[:, None] @ cam_rotations.swapaxes(-2, -1)
            + cam_from_world[..., None, :3, 3]
        )
        joints_cam = joints_cam.astype(np.float32)
        camera_root = RotationCvt.rmt_2_rvc(cam_rotations @ world_root[:, None])
        camera_pose = np.broadcast_to(
            pose[:, None], (*camera_root.shape[:2], 48)
        ).copy()
        camera_pose[..., :3] = camera_root
        yield side, column, times, joints_cam, camera_pose, shape


@torch.inference_mode()
def build_egoemg_ground_truth(
    dataset_root: Path,
    release_root: Path,
    annotation_path: Path,
    *,
    clip_ids: tuple[str, ...] | None = None,
) -> Path:
    """Build the V1 GroundTruth H5 and atomically publish it after writing.

    Parameters
    ----------
    dataset_root : Path
        Prepared root with ``source/selected_clips.h5`` and original JPEGs.
    release_root : Path
        V1 root providing the capture manifests and metric object meshes.
    annotation_path : Path
        Output packed H5. An existing file is replaced only on success.
    clip_ids : tuple of str, optional
        Distinct prepared clip IDs for a trial, retained in source order.

    Returns
    -------
    Path
        Published H5 with one row per JPEG, named hand fits, and object meshes.
    """
    source_path = dataset_root / "source/selected_clips.h5"
    selection = load_h5_tree(source_path)
    records = selection["clip_index"]
    source_ids = records["clip_id"]
    num_frames = selection["target_timestamps_us"].shape[1]
    fps = selection["output_fps"]
    devices = tuple(camera.split("/")[0] for camera in selection["camera_ids"])
    if (
        tuple(selection["hand_sides"]) != tuple(HAND_SIDES)
        or tuple(selection["fit_models"]) != ("MANO", "UmeTrack")
        or len(set(source_ids)) != len(source_ids)
        or any(records["alternate"])
        or len(set(devices)) != 3
    ):
        raise ValueError(
            f"Inconsistent prepared clip identities or label axes in {source_path}"
        )
    rows = (
        list(range(len(source_ids)))
        if clip_ids is None
        else sorted(source_ids.index(clip_id) for clip_id in clip_ids)
    )
    if not rows or len(set(rows)) != len(rows):
        raise ValueError("Select at least one clip and provide each clip only once")
    sequence_names = [source_ids[row] for row in rows]
    sequence_sessions = [records["session_id"][row] for row in rows]
    sessions = list(dict.fromkeys(sequence_sessions))
    frame_indexmap = np.asarray(
        [
            (seq_idx, view_idx, frame_idx)
            for seq_idx in range(len(rows))
            for frame_idx in range(num_frames)
            for view_idx in range(len(devices))
        ],
        dtype=np.int64,
    )
    frame_files = [f"{frame_idx:06d}.jpg" for frame_idx in range(num_frames)]
    frame_names = [
        f"sequences/{sequence_names[seq_idx]}/rgb/{devices[view_idx]}/{frame_files[frame_idx]}"
        for seq_idx, view_idx, frame_idx in frame_indexmap
    ]
    calibration = {}
    for session_id in sessions:
        calibration[session_id] = {}
        for device in devices:
            source = selection["camera_calibration"][session_id][device]
            calibration[session_id][device] = {
                "intrinsics": np.asarray(source["K"], np.float64),
                "distortion_model": source["distortion_model"],
                "distortion": np.asarray(
                    source["distortion_coefficients"], np.float64
                ),
                "image_size_wh": np.asarray(source["image_size"], np.int64),
            }
    metadata = {
        "frame_names": frame_names,
        "frame_indexmap": frame_indexmap,
        "sequence_names": sequence_names,
        "view_names": list(devices),
        "session_names": sessions,
        "sequence_session_indices": np.asarray(
            [sessions.index(session) for session in sequence_sessions], np.int64
        ),
        "sequence_subject_ids": [records["subject"][row] for row in rows],
        "sequence_start_timestamps_us": np.asarray(
            [records["start_us"][row] for row in rows], np.int64
        ),
        "output_fps": np.int64(fps),
        "camera_calibration": calibration,
        "frame_object_valid": np.zeros(len(frame_names), dtype=bool),
        **_object_metadata(release_root, records, rows),
    }
    for target, source in _VIEW_FIELDS.items():
        metadata[target] = selection[source][rows].reshape(-1)
    for target, source in _SHARED_FIELDS.items():
        values = selection[source][rows]
        if source == "mocap_timestamps_us":
            values = np.where(selection["mocap_rows"][rows] >= 0, values, -1)
        metadata[target] = np.repeat(
            values.reshape(-1, *values.shape[2:]), len(devices), axis=0
        )

    model = RotVectorManolayer(
        str(PROJECT_PATH_MANAGER.mano_model_dir),
        "right",
        set_root_as_origin=False,
        finger_tips_mode=_FINGERTIPS,
    )
    valid = np.zeros(
        (len(rows), num_frames, len(devices), len(HAND_SIDES)), dtype=bool
    )
    expected_files = set(frame_files)
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_replace_h5(annotation_path) as store:
        for seq_idx, row in enumerate(rows):
            clip_id = sequence_names[seq_idx]
            world_from_camera = selection["camera_world_from_camera"][row]
            hands = tuple(
                _camera_hands(
                    model, selection, row, np.linalg.inv(world_from_camera)
                )
            )
            for view_idx, device in enumerate(devices):
                view_key = f"sequences/{clip_id}/rgb/{device}"
                with os.scandir(dataset_root / view_key) as directory:
                    installed_files = {
                        entry.name
                        for entry in directory
                        if entry.name.endswith(".jpg") and entry.is_file()
                    }
                if expected_files != installed_files:
                    raise ValueError(
                        f"JPEG membership differs from {source_path} under {view_key}"
                    )
                view_group = store.require_group(view_key)
                frame_groups = []
                for frame_idx, name in enumerate(frame_files):
                    group = view_group.create_group(name)
                    group.create_dataset(
                        "camera",
                        data=world_from_camera[frame_idx, view_idx].reshape(16),
                    )
                    frame_groups.append(group)

                camera = calibration[sequence_sessions[seq_idx]][device]
                for side, column, times, joints_cam, pose_cam, shape in hands:
                    joints = joints_cam[:, view_idx]
                    pixels = project_native(
                        joints,
                        camera["intrinsics"],
                        camera["distortion"],
                        camera["distortion_model"],
                    )
                    _, _, eligible = crop_support(
                        joints, pixels, camera["image_size_wh"]
                    )
                    valid[seq_idx, times, view_idx, column] = (
                        eligible & selection["hand_quality_pass"][row, times, column]
                    )
                    for local_idx, frame_idx in enumerate(times):
                        joint3d = joints[local_idx]
                        payload = pack_oakink_hand_payload(
                            {
                                "is_right": side == "right",
                                "joint3d": joint3d,
                                "mano_pose": pose_cam[local_idx, view_idx],
                                "mano_shape": shape[local_idx],
                                "mano_trans": joint3d[0],
                            }
                        )
                        frame_groups[frame_idx].create_dataset(
                            f"hand_{side}", data=payload
                        )
            print(f"[{seq_idx + 1}/{len(rows)}] {clip_id}", flush=True)
        metadata["frame_hand_valid"] = valid.reshape(-1, len(HAND_SIDES))
        write_h5_tree(store, "metadata", metadata)
    return annotation_path


def main() -> None:
    """Build the installed selection using the ``EGOEMG_DATASET_ROOT`` release."""
    config = _Config(release_root=Path(os.environ["EGOEMG_DATASET_ROOT"]))
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    output = build_egoemg_ground_truth(
        config.dataset_root,
        config.release_root,
        config.annotation_path,
        clip_ids=config.clip_ids,
    )
    print(output)


if __name__ == "__main__":
    main()
