"""Build per-frame HanCo packed GroundTruth HDF5 stores."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, os.getcwd())

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from common.kinematics import Mano_Rotvec_Mean_Right
from common.utils.geometry import RotationCvt
from common.utils.io import H5ReadWriteStore, atomic_replace_h5, write_h5_tree
from common.utils.io.cross_filesystem import load_json
from data.HanCo.dataset_reader_h5 import (
    HancoHandGroundTruth,
    pack_hanco_camera_payload,
    pack_hanco_hand_payload,
)
from ProjectPathManager import PROJECT_PATH_MANAGER

NUM_VIEWS = 8
NUM_JOINTS = 21
MANO_POSE_SIZE = 48
MANO_SHAPE_SIZE = 10
FRAME_GROUP_TEMPLATE = "<sequence>/cam<view>/<frame_id>.jpg"
IMAGE_FAMILIES = ("rgb", "rgb_homo")


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Direct-entry configuration for one HanCo conversion run.

    Parameters
    ----------
    data_dir : pathlib.Path
        HanCo source root containing metadata, calibration, truth, and images.
    packed_output_path : pathlib.Path
        Destination for per-frame packed camera and hand vectors.
    """

    data_dir: Path
    packed_output_path: Path


@dataclass(frozen=True)
class _TimestepRecord:
    seq_idx: int
    source_frame_idx: int
    subject_id: int
    object_id: int
    is_validated: bool


def main() -> None:
    """Build the configured HanCo packed GroundTruth file."""
    paths = PROJECT_PATH_MANAGER.hanco
    config = H5AnnotationBuildConfig(
        data_dir=paths.root,
        packed_output_path=paths.annotation_dir / "HanCo_GroundTruth_packed.h5",
    )
    build_h5_annotations(config.data_dir, config.packed_output_path)


def build_h5_annotations(
    data_dir: str | Path, packed_output_path: str | Path
) -> Path:
    """Convert HanCo source annotations into packed GroundTruth.

    The producer preserves source sequence and frame identities while selecting
    only green-screen timesteps with MANO fits and complete eight-view green and
    homo images. Each selected timestep is converted once and written in
    global frame order, with one HDF5 group per
    source image frame.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        HanCo root containing ``meta.json``, ``calib``, ``xyz``, ``shape``,
        ``rgb``, and ``rgb_homo``.
    packed_output_path : str or pathlib.Path
        Atomic replacement target for per-frame packed vectors.

    Returns
    -------
    pathlib.Path
        Packed target path.

    Side Effects
    ------------
    Atomically creates or replaces the packed HDF5 after a successful source
    pass. A conversion failure before installation leaves the prior target intact.
    """
    source_root = Path(data_dir)
    packed_path = Path(packed_output_path)

    meta = load_json(source_root / "meta.json")
    sequence_names, records = _select_timestep_records(source_root, meta)
    metadata = _build_metadata(sequence_names, records)

    print(
        f"Writing {len(records)} HanCo timesteps / "
        f"{len(metadata['frame_names'])} per-frame groups to "
        f"{packed_path}"
    )
    with atomic_replace_h5(packed_path) as store:
        store.set_attrs(
            "/",
            {
                "dataset": "HanCo",
                "frame_group_template": FRAME_GROUP_TEMPLATE,
                "image_families": list(IMAGE_FAMILIES),
            },
        )
        write_h5_tree(store, "metadata", metadata, object_policy="json")

        for record in tqdm(
            records, desc="hanco-ground-truth", ascii=True, unit="timestep"
        ):
            timestep = _convert_timestep(source_root, record)
            for view_idx in range(NUM_VIEWS):
                frame_name = _frame_name(record, view_idx)
                camera = {
                    "intrinsics": timestep["intrinsics"][view_idx],
                    "camera_to_world": timestep["camera_to_world"][view_idx],
                }
                hand: HancoHandGroundTruth = {
                    "is_right": bool(timestep["is_right"][view_idx]),
                    "joint2d": timestep["joint2d"][view_idx],
                    "joint3d": timestep["joint3d"][view_idx],
                    "mano_pose": timestep["mano_pose"][view_idx],
                    "mano_shape": timestep["mano_shape"][view_idx],
                    "mano_trans": timestep["mano_trans"][view_idx],
                }
                _write_packed_frame(store, frame_name, camera, hand)
        store.flush()

    return packed_path


def _select_timestep_records(
    data_dir: Path, meta: dict[str, Any]
) -> tuple[list[str], list[_TimestepRecord]]:
    fields = ("is_train", "has_fit", "is_valid", "subject_id", "object_id")
    sequence_count = len(meta["is_train"])
    if any(len(meta[field]) != sequence_count for field in fields):
        raise ValueError("HanCo metadata fields must define the same sequences")

    sequence_names = [f"{seq_idx:04d}" for seq_idx in range(sequence_count)]
    records: list[_TimestepRecord] = []
    for seq_idx, sequence_name in enumerate(sequence_names):
        frame_count = len(meta["is_train"][seq_idx])
        if any(len(meta[field][seq_idx]) != frame_count for field in fields):
            raise ValueError(
                f"HanCo metadata fields disagree at sequence {sequence_name}"
            )
        eligible = {
            frame_idx
            for frame_idx in range(frame_count)
            if meta["is_train"][seq_idx][frame_idx]
            and meta["has_fit"][seq_idx][frame_idx]
        }
        if not eligible:
            continue

        green_frames = _complete_view_frames(data_dir / "rgb", sequence_name)
        homo_frames = _complete_view_frames(data_dir / "rgb_homo", sequence_name)
        for frame_idx in sorted(eligible & green_frames & homo_frames):
            object_id = meta["object_id"][seq_idx][frame_idx]
            records.append(
                _TimestepRecord(
                    seq_idx=seq_idx,
                    source_frame_idx=frame_idx,
                    subject_id=int(meta["subject_id"][seq_idx][frame_idx]),
                    object_id=-1 if object_id is None else int(object_id),
                    is_validated=bool(meta["is_valid"][seq_idx][frame_idx]),
                )
            )
    if not records:
        raise ValueError(
            "No HanCo timesteps have complete green/homo images and fits"
        )
    return sequence_names, records


def _complete_view_frames(image_root: Path, sequence_name: str) -> set[int]:
    common_frames: set[int] | None = None
    for view_idx in range(NUM_VIEWS):
        camera_dir = image_root / sequence_name / f"cam{view_idx}"
        frame_indices = {
            int(entry.name[:-4])
            for entry in os.scandir(camera_dir)
            if entry.is_file() and entry.name.endswith(".jpg")
        }
        common_frames = (
            frame_indices if common_frames is None else common_frames & frame_indices
        )
    return common_frames if common_frames is not None else set()


def _frame_name(record: _TimestepRecord, view_idx: int) -> str:
    sequence_name = f"{record.seq_idx:04d}"
    return f"{sequence_name}/cam{view_idx}/{record.source_frame_idx:08d}.jpg"


def _build_metadata(
    sequence_names: list[str], records: list[_TimestepRecord]
) -> dict[str, Any]:
    row_count = len(records) * NUM_VIEWS
    frame_indexmap = np.empty((row_count, 3), dtype=np.int64)
    frame_names: list[str] = []
    subject_ids = np.empty(row_count, dtype=np.int32)
    object_ids = np.empty(row_count, dtype=np.int32)
    is_validated = np.empty(row_count, dtype=np.bool_)
    row_idx = 0
    for record in records:
        for view_idx in range(NUM_VIEWS):
            frame_indexmap[row_idx] = (
                record.seq_idx,
                view_idx,
                record.source_frame_idx,
            )
            frame_names.append(_frame_name(record, view_idx))
            subject_ids[row_idx] = record.subject_id
            object_ids[row_idx] = record.object_id
            is_validated[row_idx] = record.is_validated
            row_idx += 1
    return {
        "frame_indexmap": frame_indexmap,
        "frame_names": np.asarray(frame_names, dtype=object),
        "sequence_names": np.asarray(sequence_names, dtype=object),
        "view_names": np.asarray(
            [f"cam{view_idx}" for view_idx in range(NUM_VIEWS)], dtype=object
        ),
        "subject_ids": subject_ids,
        "object_ids": object_ids,
        "is_validated": is_validated,
    }


def _write_packed_frame(
    store: H5ReadWriteStore,
    frame_name: str,
    camera: dict[str, NDArray[np.float32]],
    hand: HancoHandGroundTruth,
) -> None:
    store.create_dataset(
        f"{frame_name}/camera",
        data=pack_hanco_camera_payload(
            camera["intrinsics"], camera["camera_to_world"]
        ),
        dtype=np.float32,
    )
    store.create_dataset(
        f"{frame_name}/hand", data=pack_hanco_hand_payload(hand), dtype=np.float32
    )


def _convert_timestep(
    data_dir: Path, record: _TimestepRecord
) -> dict[str, NDArray[Any]]:
    sequence_name = f"{record.seq_idx:04d}"
    frame_stem = f"{record.source_frame_idx:08d}"
    calibration = load_json(
        data_dir / "calib" / sequence_name / f"{frame_stem}.json"
    )
    joint_world = np.asarray(
        load_json(data_dir / "xyz" / sequence_name / f"{frame_stem}.json"),
        dtype=np.float64,
    ).reshape(NUM_JOINTS, 3)
    source_shape = load_json(
        data_dir / "shape" / sequence_name / f"{frame_stem}.json"
    )

    intrinsics = np.asarray(calibration["K"], dtype=np.float64).reshape(
        NUM_VIEWS, 3, 3
    )
    world_to_camera = np.asarray(calibration["M"], dtype=np.float64).reshape(
        NUM_VIEWS, 4, 4
    )
    mano_shape = np.asarray(source_shape["shapes"], dtype=np.float64).reshape(
        MANO_SHAPE_SIZE
    )
    pose_world = np.asarray(source_shape["poses"], dtype=np.float64).reshape(
        MANO_POSE_SIZE
    ) + np.asarray(Mano_Rotvec_Mean_Right, dtype=np.float64)
    pose_world = pose_world.reshape(16, 3)
    if not (
        np.isfinite(intrinsics).all()
        and np.isfinite(world_to_camera).all()
        and np.isfinite(joint_world).all()
        and np.isfinite(mano_shape).all()
        and np.isfinite(pose_world).all()
    ):
        raise ValueError(
            f"Non-finite HanCo geometry at {sequence_name}/{frame_stem}"
        )

    rotations = world_to_camera[:, :3, :3]
    translations = world_to_camera[:, :3, 3]
    joint3d_float64 = (
        joint_world[None] @ rotations.transpose(0, 2, 1) + translations[:, None]
    )
    if np.any(joint3d_float64[..., 2] <= 0.0):
        raise ValueError(
            f"Non-positive HanCo joint depth at {sequence_name}/{frame_stem}"
        )
    projected = joint3d_float64 @ intrinsics.transpose(0, 2, 1)
    joint2d = np.asarray(projected[..., :2] / projected[..., 2:3], dtype=np.float32)
    joint3d = joint3d_float64.astype(np.float32)
    camera_to_world = np.linalg.inv(world_to_camera).astype(np.float32)
    mano_pose = np.repeat(pose_world.reshape(1, MANO_POSE_SIZE), NUM_VIEWS, axis=0)
    root_world_rmt = np.asarray(
        RotationCvt.rvc_2_rmt(pose_world[0]), dtype=np.float64
    )
    root_camera_rmts = rotations @ root_world_rmt
    mano_pose[:, :3] = np.asarray(
        RotationCvt.rmt_2_rvc(root_camera_rmts), dtype=np.float64
    )

    return {
        "intrinsics": intrinsics.astype(np.float32),
        "camera_to_world": camera_to_world,
        "is_right": np.ones(NUM_VIEWS, dtype=np.bool_),
        "joint2d": joint2d,
        "joint3d": joint3d,
        "mano_pose": mano_pose.astype(np.float32),
        "mano_shape": np.repeat(
            mano_shape.astype(np.float32)[None], NUM_VIEWS, axis=0
        ),
        "mano_trans": joint3d[:, 0].copy(),
    }


if __name__ == "__main__":
    main()
