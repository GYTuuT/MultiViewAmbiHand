"""Build global H2O3D HDF5 annotation stores from official source annotations.

Run this script from the repository root after adjusting ``CONFIG`` if needed.
It writes one dataset-level packed file, and external split
lists under ``H5Annotation``. Frames are stored once globally, with each
frame's named-hand fields matching its official train/evaluation owner.

All source annotations use OpenGL camera coordinates with the hand and object
along negative z. The producer converts every stored 3D value to repository
OpenCV camera coordinates: points and translations are left-multiplied by
``diag(1, -1, -1)``, only the MANO root rotation is composed with the same
matrix, finger rotations keep the source values, and the stored
``mano_trans`` is the converted wrist joint rather than the source
model-origin translation. Camera-to-world extrinsics are recovered per
physical sequence and view from same-moment object poses, with sequence
camera0 as the world frame; the SHB sequence aligns views 0-3 to view 4 by a
+125 physical frame offset.
"""

from __future__ import annotations

import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, os.getcwd())

import numpy as np
from tqdm import tqdm

from common.utils.geometry import RotationCvt
from common.utils.io import atomic_replace_h5, write_h5_tree
from data.H2O3D.dataset_reader_h5 import (
    pack_h2o3d_camera_payload,
    pack_h2o3d_eval_hand_payload,
    pack_h2o3d_obj_payload,
    pack_h2o3d_train_hand_payload,
)
from data._base.joint_supervision import complete_hand_annotation_valid
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

FRAME_GROUP_TEMPLATE = "<annotation_split>/<source_folder>/rgb/<raw_frame>.jpg"

#: Source joint/validity order (MANO 16-joint kinematic + 4 finger tips + 4
#: thumb joints) mapped into repository natural thumb-to-pinky order.
SOURCE_TO_NATURAL_JOINT_ORDER = np.asarray(
    [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20],
    dtype=np.int64,
)

#: SHB views 0-3 raw indices start 125 frames earlier than view 4 for the same
#: physical moment, so their physical frame index is ``raw + 125``.
SHB_VIEW_OFFSET_FRAMES = 125

OPENCV_FROM_OPENGL_3X3 = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
OPENCV_FROM_OPENGL_4X4 = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)

VIEW_NAMES = tuple(f"cam{view_idx}" for view_idx in range(5))

CONFIG: dict[str, Any] = {
    "data_dir": str(PATH_MNG.h2o3d.root),
    "output_dir": PATH_MNG.h2o3d.annotation_dir,
    "split_dir": PATH_MNG.h2o3d.annotation_dir / "splits",
    "overwrite": True,
}


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Configuration for the global H2O3D HDF5 annotation conversion."""

    data_dir: Path
    output_dir: Path
    split_dir: Path
    overwrite: bool


@dataclass(frozen=True)
class SourceFrameRecord:
    """One official H2O3D frame mapped to global metadata indices."""

    annotation_split: str
    source_folder: str
    raw_frame_id: str
    frame_name: str
    global_seq_idx: int
    view_idx: int
    physical_frame_idx: int

    @property
    def annotation_path(self) -> Path:
        return (
            Path(self.annotation_split)
            / self.source_folder
            / "meta"
            / f"{self.raw_frame_id}.pkl"
        )

    @property
    def global_index_row(self) -> tuple[int, int, int]:
        return (self.global_seq_idx, self.view_idx, self.physical_frame_idx)


def main() -> None:
    """Build the configured global H2O3D HDF5 annotation files."""
    build_h5_annotations(
        data_dir=Path(str(CONFIG["data_dir"])),
        output_dir=Path(str(CONFIG["output_dir"])),
        split_dir=Path(str(CONFIG["split_dir"])),
        overwrite=bool(CONFIG["overwrite"]),
    )


def build_h5_annotations(
    *, data_dir: Path, output_dir: Path, split_dir: Path, overwrite: bool
) -> list[Path]:
    """Build global H2O3D HDF5 files and external split lists.

    Parameters
    ----------
    data_dir : pathlib.Path
        H2O3D root containing ``train.txt``, ``evaluation.txt`` and the
        per-owner source folders.
    output_dir : pathlib.Path
        Landing folder for the packed GroundTruth HDF5 files.
    split_dir : pathlib.Path
        Landing folder for ``official/train.txt`` and ``official/evaluation.txt``.
    overwrite : bool
        Whether existing target files may be replaced.

    Returns
    -------
    list[pathlib.Path]
        The single written packed HDF5 path in a list.

    Raises
    ------
    FileNotFoundError
        If the H2O3D root or an official split list is missing.
    FileExistsError
        If a target exists and ``overwrite`` is false.
    """
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Missing H2O3D root: {data_dir}")
    output_paths = [output_dir / "H2O3D_GroundTruth_packed.h5"]
    if not overwrite:
        for path in output_paths:
            if path.exists():
                raise FileExistsError(path)
        for split in ("train", "evaluation"):
            split_path = split_dir / "official" / f"{split}.txt"
            if split_path.exists():
                raise FileExistsError(split_path)

    records, split_frame_names = _load_official_records(data_dir)
    cameras_to_world = _recover_cameras_to_world(data_dir, records)
    _write_h5_file(data_dir, output_paths[0], records, cameras_to_world)
    _write_split_files(split_dir, split_frame_names)
    return output_paths


def _load_official_records(
    data_dir: Path,
) -> tuple[list[SourceFrameRecord], dict[str, list[str]]]:
    """Parse both official lists into globally sorted frame records.

    The official lists are the only membership authority; source folders that
    exist but are absent from the lists are never included.

    Raises
    ------
    ValueError
        If a list entry is malformed, repeats a frame, or collides on one
        physical multiview cell.
    """
    sequence_names = sorted(
        {
            _parse_list_entry(entry)[0]
            for split in ("train", "evaluation")
            for entry in _read_official_list(data_dir, split)
        }
    )
    sequence_to_idx = {name: idx for idx, name in enumerate(sequence_names)}

    records_by_key: dict[tuple[str, str, str], SourceFrameRecord] = {}
    physical_cells: set[tuple[int, int, int]] = set()
    split_frame_names: dict[str, list[str]] = {}
    for split in ("train", "evaluation"):
        split_frame_names[split] = []

    for split in ("train", "evaluation"):
        for entry in _read_official_list(data_dir, split):
            sequence_name, view_idx, raw_frame_id = _parse_list_entry(entry)
            source_folder = f"{sequence_name}{view_idx}"
            frame_name = f"{split}/{source_folder}/rgb/{raw_frame_id}.jpg"
            key = (split, source_folder, raw_frame_id)
            if key in records_by_key:
                raise ValueError(f"Duplicate official H2O3D entry: {split}/{entry}")
            raw_frame_idx = int(raw_frame_id)
            physical_frame_idx = raw_frame_idx + (
                SHB_VIEW_OFFSET_FRAMES
                if sequence_name == "SHB" and view_idx != 4
                else 0
            )
            cell = (sequence_to_idx[sequence_name], view_idx, physical_frame_idx)
            if cell in physical_cells:
                raise ValueError(
                    "Duplicate H2O3D physical multiview cell for "
                    f"sequence={sequence_name!r}, view_idx={view_idx}, "
                    f"physical_frame_idx={physical_frame_idx}"
                )
            physical_cells.add(cell)
            records_by_key[key] = SourceFrameRecord(
                annotation_split=split,
                source_folder=source_folder,
                raw_frame_id=raw_frame_id,
                frame_name=frame_name,
                global_seq_idx=sequence_to_idx[sequence_name],
                view_idx=view_idx,
                physical_frame_idx=physical_frame_idx,
            )
            split_frame_names[split].append(frame_name)

    records = sorted(
        records_by_key.values(),
        key=lambda record: (
            record.global_seq_idx,
            record.physical_frame_idx,
            record.view_idx,
            record.annotation_split,
            record.frame_name,
        ),
    )
    return records, split_frame_names


def _read_official_list(data_dir: Path, split: str) -> list[str]:
    """Read one official ``<split>.txt`` list of ``<folder>/<frame>`` entries."""
    split_file = data_dir / f"{split}.txt"
    if not split_file.is_file():
        raise FileNotFoundError(f"Missing H2O3D official list: {split_file}")
    entries = [
        line.strip()
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not entries:
        raise ValueError(f"H2O3D official list is empty: {split_file}")
    return entries


def _parse_list_entry(entry: str) -> tuple[str, int, str]:
    """Split one official list entry into sequence, view, and raw frame id."""
    parts = entry.split("/")
    if len(parts) != 2 or not parts[1].isdigit():
        raise ValueError(f"Malformed H2O3D official entry: {entry!r}")
    source_folder, raw_frame_id = parts
    if not source_folder or not source_folder[-1].isdigit():
        raise ValueError(f"Malformed H2O3D source folder: {entry!r}")
    sequence_name = source_folder[:-1]
    view_idx = int(source_folder[-1])
    if not 0 <= view_idx <= 4:
        raise ValueError(f"Unknown H2O3D view in {entry!r}")
    return sequence_name, view_idx, raw_frame_id


def _recover_cameras_to_world(
    data_dir: Path, records: list[SourceFrameRecord]
) -> dict[tuple[int, int], np.ndarray]:
    """Recover per sequence/view camera-to-world from paired object poses.

    The world of each physical sequence is its camera0. For every other view
    the earliest physical moment that also exists in view0 provides two
    object-to-camera poses; ``T_cam0_obj @ inv(T_camv_obj)`` then maps camera-v
    coordinates into the camera0 world. Keeping the single earliest rigid pair
    preserves orthogonality, which per-element averaging would break.

    Raises
    ------
    ValueError
        If a non-zero view has no paired moment with view0 or the paired
        frames annotate different objects.
    """
    rows_by_view: dict[tuple[int, int], dict[int, SourceFrameRecord]] = {}
    for record in records:
        rows_by_view.setdefault((record.global_seq_idx, record.view_idx), {})[
            record.physical_frame_idx
        ] = record

    cameras_to_world: dict[tuple[int, int], np.ndarray] = {}
    for (seq_idx, view_idx), rows in sorted(rows_by_view.items()):
        if view_idx == 0:
            cameras_to_world[(seq_idx, 0)] = np.eye(4, dtype=np.float32)
            continue
        view0_rows = rows_by_view.get((seq_idx, 0), {})
        paired_time = min(
            (
                physical_frame_idx
                for physical_frame_idx in rows
                if physical_frame_idx in view0_rows
            ),
            default=None,
        )
        if paired_time is None:
            raise ValueError(
                f"H2O3D sequence index {seq_idx} view {view_idx} has no "
                "physical moment paired with view0 for camera recovery"
            )
        record = rows[paired_time]
        reference_record = view0_rows[paired_time]
        annotation = _load_source_annotation(data_dir, record)
        reference_annotation = _load_source_annotation(data_dir, reference_record)
        if str(annotation["objName"]) != str(reference_annotation["objName"]):
            raise ValueError(
                f"H2O3D camera pair annotates different objects at sequence "
                f"index {seq_idx}, physical frame {paired_time}"
            )
        camera_to_world = _object_transform_cv(reference_annotation) @ np.linalg.inv(
            _object_transform_cv(annotation)
        )
        cameras_to_world[(seq_idx, view_idx)] = np.asarray(
            camera_to_world, dtype=np.float32
        )
    return cameras_to_world


def _write_h5_file(
    data_dir: Path,
    output_path: Path,
    records: list[SourceFrameRecord],
    cameras_to_world: dict[tuple[int, int], np.ndarray],
) -> None:
    """Write the packed HDF5 from a single pass over source pickles.

    Each store also receives ``derived/hand_{left,right}_validity`` vectors
    aligned with the global row order, so consumers can resolve train-hand
    eligibility without opening per-frame payloads.
    """
    print(f"Writing H2O3D global annotations to {output_path}")
    object_index_by_name: dict[str, int] = {}
    object_names: list[str] = []
    train_hand_validity = {
        hand: np.zeros(len(records), dtype=np.bool_) for hand in ("left", "right")
    }
    with atomic_replace_h5(output_path) as store:
        write_h5_tree(
            store,
            "metadata",
            _metadata_payload(records, object_names=None),
            object_policy="json",
        )

        for row, record in enumerate(
            tqdm(
                records,
                total=len(records),
                desc="h2o3d-global-h5",
                ascii=True,
                unit="frame",
            )
        ):
            with (data_dir / record.annotation_path).open("rb") as annotation_file:
                annotation = pickle.load(annotation_file)
            object_name = str(annotation["objName"])
            if object_name not in object_index_by_name:
                object_index_by_name[object_name] = len(object_names)
                object_names.append(object_name)
            frame_payload = _frame_payload(
                record,
                annotation,
                object_index_by_name[object_name],
                cameras_to_world,
            )
            _write_packed_frame(store, record.frame_name, frame_payload)
            if "joint_valid" in frame_payload["hand_left"]:
                for hand in ("left", "right"):
                    hand_payload = frame_payload[f"hand_{hand}"]
                    train_hand_validity[hand][row] = complete_hand_annotation_valid(
                        hand_payload["joint_valid"], hand_payload["pose_valid"]
                    )

        final_metadata = _metadata_payload(records, object_names)
        write_h5_tree(store, "metadata", final_metadata, object_policy="json")
        for hand in ("left", "right"):
            store.create_dataset(
                f"derived/hand_{hand}_validity", data=train_hand_validity[hand]
            )


def _metadata_payload(
    records: list[SourceFrameRecord], object_names: list[str] | None
) -> dict[str, Any]:
    """Build the shared packed metadata payload.

    ``object_names`` is omitted before the source pass and filled with the
    first-seen stable object order afterwards.
    """
    payload: dict[str, Any] = {
        "frame_indexmap": np.asarray(
            [record.global_index_row for record in records], dtype=np.int64
        ),
        "frame_names": np.asarray(
            [record.frame_name for record in records], dtype=object
        ),
        "sequence_names": _sequence_name_table(records),
        "view_names": np.asarray(VIEW_NAMES, dtype=object),
    }
    if object_names is not None:
        payload["object_names"] = np.asarray(object_names, dtype=object)
    return payload


def _sequence_name_table(records: list[SourceFrameRecord]) -> np.ndarray:
    """Return per-global-sequence names aligned with ``frame_indexmap`` rows."""
    names: dict[int, str] = {}
    for record in records:
        sequence_idx = record.global_index_row[0]
        name = record.source_folder[:-1]
        known = names.setdefault(sequence_idx, name)
        if known != name:
            raise ValueError(
                f"Global sequence index {sequence_idx} maps to multiple names"
            )
    if sorted(names) != list(range(len(names))):
        raise ValueError("Global sequence indices must be contiguous")
    return np.asarray([names[idx] for idx in range(len(names))], dtype=object)


def _write_packed_frame(
    store: Any, frame_name: str, frame_payload: dict[str, Any]
) -> None:
    """Write one frame's vector datasets at its image-relative path."""
    owner_hands = frame_payload["hand_left"]
    if "bbox" in owner_hands:
        pack_hand = pack_h2o3d_eval_hand_payload
    else:
        pack_hand = pack_h2o3d_train_hand_payload
    store.create_dataset(
        f"{frame_name}/camera",
        data=pack_h2o3d_camera_payload(frame_payload["camera"]),
        dtype=np.float32,
    )
    store.create_dataset(
        f"{frame_name}/obj",
        data=pack_h2o3d_obj_payload(frame_payload["obj"]),
        dtype=np.float32,
    )
    for hand_name in ("hand_left", "hand_right"):
        store.create_dataset(
            f"{frame_name}/{hand_name}",
            data=pack_hand(frame_payload[hand_name]),
            dtype=np.float32,
        )


def _frame_payload(
    record: SourceFrameRecord,
    annotation: dict[str, Any],
    object_index: int,
    cameras_to_world: dict[tuple[int, int], np.ndarray],
) -> dict[str, Any]:
    """Normalize one source pickle into the unpacked HDF5 schema."""
    frame_payload: dict[str, Any] = {
        "camera": {
            "intrinsics": np.asarray(annotation["camMat"], dtype=np.float32),
            "camera_to_world": cameras_to_world[
                (record.global_seq_idx, record.view_idx)
            ],
        },
        "obj": {
            "object_index": np.int32(object_index),
            "transform": _object_transform_cv(annotation),
            "corners3d": _to_opencv_points(annotation["objCorners3D"]),
            "corners3d_rest": np.asarray(
                annotation["objCorners3DRest"], dtype=np.float32
            ),
        },
    }
    if record.annotation_split == "train":
        frame_payload["hand_left"] = _train_hand_payload(annotation, side="left")
        frame_payload["hand_right"] = _train_hand_payload(annotation, side="right")
    else:
        frame_payload["hand_left"] = _evaluation_hand_payload(
            annotation, side="left"
        )
        frame_payload["hand_right"] = _evaluation_hand_payload(
            annotation, side="right"
        )
    return frame_payload


def _train_hand_payload(annotation: dict[str, Any], *, side: str) -> dict[str, Any]:
    """Convert one official-train named hand into repository semantics."""
    joints_natural = _to_opencv_points(annotation[f"{side}HandJoints3D"])[
        SOURCE_TO_NATURAL_JOINT_ORDER
    ]
    joint_valid = np.asarray(
        annotation[f"jointValid{side.capitalize()}"], dtype=np.bool_
    )[SOURCE_TO_NATURAL_JOINT_ORDER]
    mano_pose = (
        np.asarray(annotation[f"{side}HandPose"], dtype=np.float32)
        .reshape(-1)
        .copy()
    )
    mano_pose[:3] = _convert_root_rotation(mano_pose[:3])
    return {
        "is_right": side == "right",
        "joint3d": joints_natural,
        "joint_valid": joint_valid,
        "mano_pose": mano_pose,
        "pose_valid": np.asarray(
            annotation[f"poseValid{side.capitalize()}"], dtype=np.bool_
        ),
        "mano_shape": np.asarray(annotation["handBeta"], dtype=np.float32),
        # Repository MANO layers treat ``trans`` as the wrist translation, so
        # the stored value is the converted wrist joint, not the source
        # model-origin HandTrans.
        "mano_trans": joints_natural[0].copy(),
    }


def _evaluation_hand_payload(
    annotation: dict[str, Any], *, side: str
) -> dict[str, Any]:
    """Convert one official-evaluation named hand root and bounding box."""
    bbox_key = "rightHandBoundingBox" if side == "right" else "leftHandBoundingBox"
    return {
        "is_right": side == "right",
        "joint3d": _to_opencv_points(
            np.asarray(annotation[f"{side}HandJoints3D"], dtype=np.float64).reshape(
                1, 3
            )
        ),
        "bbox": np.asarray(annotation[bbox_key], dtype=np.float32).reshape(4),
    }


def _object_transform_cv(annotation: dict[str, Any]) -> np.ndarray:
    """Compose the source object pose and convert it to OpenCV camera space."""
    transform = np.eye(4, dtype=np.float64)
    rotation_gl = RotationCvt.rvc_2_rmt(
        np.asarray(annotation["objRot"], dtype=np.float64).reshape(1, 3)
    ).reshape(3, 3)
    transform[:3, :3] = rotation_gl
    transform[:3, 3] = np.asarray(annotation["objTrans"], dtype=np.float64).reshape(
        3
    )
    return np.asarray(
        OPENCV_FROM_OPENGL_4X4.astype(np.float64) @ transform, dtype=np.float32
    )


def _to_opencv_points(points_gl: Any) -> np.ndarray:
    """Left-multiply OpenGL camera-space points into OpenCV camera space."""
    points = np.asarray(points_gl, dtype=np.float64).reshape(-1, 3)
    return np.asarray(
        OPENCV_FROM_OPENGL_3X3.astype(np.float64) @ points.T, dtype=np.float32
    ).T


def _convert_root_rotation(root_rvc_gl: np.ndarray) -> np.ndarray:
    """Compose the MANO root rotation with the OpenGL-to-OpenCV matrix.

    Only the global wrist rotation is composed; the fifteen finger local
    rotations keep the source values because the coordinate change applies to
    the camera basis, not the hand-local bases.
    """
    rotation_gl = RotationCvt.rvc_2_rmt(
        np.asarray(root_rvc_gl, dtype=np.float64).reshape(1, 3)
    ).reshape(3, 3)
    rotation_cv = OPENCV_FROM_OPENGL_3X3.astype(np.float64) @ rotation_gl
    return (
        RotationCvt.rmt_2_rvc(rotation_cv.reshape(1, 3, 3))
        .reshape(3)
        .astype(np.float32)
    )


def _load_source_annotation(
    data_dir: Path, record: SourceFrameRecord
) -> dict[str, Any]:
    """Load one source pickle for camera recovery."""
    with (data_dir / record.annotation_path).open("rb") as annotation_file:
        return pickle.load(annotation_file)


def _write_split_files(
    split_dir: Path, split_frame_names: dict[str, list[str]]
) -> None:
    """Install official split lists in source order using full frame keys."""
    protocol_dir = split_dir / "official"
    protocol_dir.mkdir(parents=True, exist_ok=True)
    for split, frame_names in split_frame_names.items():
        split_path = protocol_dir / f"{split}.txt"
        tmp_path = split_path.with_suffix(".txt.tmp")
        tmp_path.write_text("\n".join(frame_names) + "\n", encoding="utf-8")
        tmp_path.replace(split_path)


if __name__ == "__main__":
    main()
