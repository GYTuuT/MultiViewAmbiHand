"""Build global DexYCB HDF5 annotation stores from source annotations.

Run from the repository root after adjusting ``CONFIG`` if needed:

```
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python \
    data/scripts/build_h5_anno/build_h5_annotations_DexYCB.py
```

This script writes dataset-level annotation files under ``H5Annotation``:

- ``DexYCB_GroundTruth_packed.h5`` for the packed per-frame-vector layout.
- ``splits/<split>.txt`` with one RGB image path per line.

The HDF5 file stores each unique frame once. Split membership is external and is
not duplicated under ``metadata/splits``.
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
import yaml
from numpy import ndarray
from tqdm import tqdm

from common.utils.io import atomic_replace_h5, write_h5_tree
from data.DexYCB.dataset_reader_h5 import HAND_FINGER_COUNT_SIZE
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

FRAME_GROUP_TEMPLATE = "<subject>/<sequence>/<serial>/color_<frame_id>.jpg"
IMAGE_FILENAME_TEMPLATE = "color_{frame_id:06d}.jpg"

CONFIG: dict[str, Any] = {
    "data_dir": str(PATH_MNG.dexycb.root),
    "output_dir": PATH_MNG.dexycb.annotation_dir,
    "split_dir": PATH_MNG.dexycb.annotation_dir / "splits",
    "splits": ["train", "val", "test"],
    "overwrite": True,
    "max_frames_per_split": None,
}


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Configuration for global DexYCB HDF5 annotation conversion."""

    data_dir: Path
    output_dir: Path
    split_dir: Path
    splits: tuple[str, ...]
    overwrite: bool
    max_frames_per_split: int | None

    @classmethod
    def from_mapping(cls, config: dict[str, Any]) -> H5AnnotationBuildConfig:
        max_frames = config.get("max_frames_per_split")
        output_dir = Path(
            str(config.get("output_dir", Path(config["data_dir"]) / "H5Annotation"))
        )
        return cls(
            data_dir=Path(str(config["data_dir"])),
            output_dir=output_dir,
            split_dir=Path(str(config.get("split_dir", output_dir / "splits"))),
            splits=tuple(str(split) for split in config["splits"]),
            overwrite=bool(config["overwrite"]),
            max_frames_per_split=None if max_frames is None else int(max_frames),
        )


@dataclass(frozen=True)
class SourceFrameRecord:
    """One source frame row mapped to global metadata indices."""

    split: str
    frame_name: str
    sequence_name: str
    serial_name: str
    frame_idx: int
    global_seq_idx: int
    global_view_idx: int
    label_path: Path

    @property
    def global_index_row(self) -> tuple[int, int, int]:
        return (self.global_seq_idx, self.global_view_idx, self.frame_idx)


def main() -> None:
    """Build the configured global DexYCB HDF5 annotation files."""
    build_h5_annotations(H5AnnotationBuildConfig.from_mapping(CONFIG))


def build_h5_annotations(config: H5AnnotationBuildConfig) -> list[Path]:
    """Build global DexYCB HDF5 annotation files and external split lists."""
    anno_dir = config.data_dir / "custom_annotations"
    if not anno_dir.exists():
        raise FileNotFoundError(f"Missing custom_annotations directory: {anno_dir}")

    output_path = config.output_dir / "DexYCB_GroundTruth_packed.h5"
    if output_path.exists() and not config.overwrite:
        raise FileExistsError(output_path)
    if not config.overwrite:
        for split in config.splits:
            split_path = config.split_dir / f"{split}.txt"
            if split_path.exists():
                raise FileExistsError(split_path)

    source = _load_global_source(config, anno_dir)
    written_path = _build_h5_file(config, source)
    _write_split_files(config.split_dir, source["split_frame_names"])
    return [written_path]


def _load_global_source(
    config: H5AnnotationBuildConfig, anno_dir: Path
) -> dict[str, Any]:
    sequence_names: list[str] = []
    sequence_to_global_idx: dict[str, int] = {}
    sequence_payloads: dict[str, dict[str, Any]] = {}
    serial_names: list[str] | None = None
    split_frame_names = {split: [] for split in config.splits}
    unique_records: list[SourceFrameRecord] = []
    frame_name_to_record: dict[str, SourceFrameRecord] = {}

    for split in config.splits:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown DexYCB split: {split}")
        indexmap_path = anno_dir / f"indexmap_{split}.pkl"
        if not indexmap_path.exists():
            raise FileNotFoundError(f"Missing split indexmap: {indexmap_path}")
        with open(indexmap_path, "rb") as f:
            indexmap_anno = pickle.load(f)

        split_sequence_names = [
            str(name) for name in indexmap_anno["sequence_names"]
        ]
        split_serial_names = [str(name) for name in indexmap_anno["serial_names"]]
        if serial_names is None:
            serial_names = split_serial_names
        elif serial_names != split_serial_names:
            raise ValueError(f"Serial name order differs in split {split}")

        for split_seq_idx, sequence_name in enumerate(split_sequence_names):
            if sequence_name in sequence_to_global_idx:
                continue
            sequence_to_global_idx[sequence_name] = len(sequence_names)
            sequence_names.append(sequence_name)
            sequence_payloads[sequence_name] = {
                "hand_type": str(indexmap_anno["hand_type_list"][split_seq_idx]),
                "scene_ycb_names": [
                    str(name)
                    for name in indexmap_anno["scene_ycb_names"][split_seq_idx]
                ],
            }

        full_frame_indexmap = np.asarray(
            indexmap_anno["frame_indexmap"], dtype=np.int64
        )
        frame_indexmap = (
            full_frame_indexmap[: config.max_frames_per_split]
            if config.max_frames_per_split is not None
            else full_frame_indexmap
        )
        for split_seq_idx, view_idx, frame_idx in frame_indexmap:
            sequence_name = split_sequence_names[int(split_seq_idx)]
            serial_name = split_serial_names[int(view_idx)]
            frame_idx = int(frame_idx)
            frame_name = _frame_name(sequence_name, serial_name, frame_idx)
            split_frame_names[split].append(frame_name)
            if frame_name in frame_name_to_record:
                continue
            record = SourceFrameRecord(
                split=split,
                frame_name=frame_name,
                sequence_name=sequence_name,
                serial_name=serial_name,
                frame_idx=frame_idx,
                global_seq_idx=sequence_to_global_idx[sequence_name],
                global_view_idx=int(view_idx),
                label_path=anno_dir
                / sequence_name
                / serial_name
                / f"labels_{frame_idx:06d}.pkl",
            )
            frame_name_to_record[frame_name] = record
            unique_records.append(record)

    if serial_names is None:
        raise ValueError("No DexYCB split records were loaded")

    used_ycb_names = {
        ycb_name
        for payload in sequence_payloads.values()
        for ycb_name in payload["scene_ycb_names"]
    }
    ycb_object_models = _load_ycb_object_models(anno_dir, used_ycb_names)
    sequence_extrinsics_ids, extrinsics = _load_sequence_extrinsics(
        config.data_dir, sequence_names
    )
    return {
        "records": unique_records,
        "split_frame_names": split_frame_names,
        "sequence_names": sequence_names,
        "serial_names": serial_names,
        "hand_type_list": [
            sequence_payloads[name]["hand_type"] for name in sequence_names
        ],
        "sequence_extrinsics_ids": sequence_extrinsics_ids,
        "extrinsics": _compact_extrinsics(extrinsics, serial_names),
        "ycb_object_models": ycb_object_models,
    }


def _build_h5_file(config: H5AnnotationBuildConfig, source: dict[str, Any]) -> Path:
    """Build packed annotations from one pass over the label pickles."""
    records: list[SourceFrameRecord] = source["records"]
    output_path = config.output_dir / "DexYCB_GroundTruth_packed.h5"
    print(f"Writing DexYCB global annotations to {output_path}")
    metadata = _metadata_payload(source)
    with atomic_replace_h5(output_path) as store:
        store.set_attrs(
            "/",
            {
                "dataset": "DexYCB",
                "split": "all",
                "frame_group_template": FRAME_GROUP_TEMPLATE,
                "image_filename_template": IMAGE_FILENAME_TEMPLATE,
                "split_policy": "external_frame_name_txt",
                "duplicate_policy": "single_storage_multi_split_membership",
            },
        )
        write_h5_tree(store, "metadata", metadata, object_policy="json")
        for record in tqdm(
            records,
            total=len(records),
            desc="dexycb-global-h5",
            ascii=True,
            unit="frame",
        ):
            with open(record.label_path, "rb") as f:
                ann = pickle.load(f)
            frame_payload = _frame_payload(record, ann, source)
            ambihand_payload = _ambihand_payload(ann["hand"])
            _write_packed_frame(
                store, record.frame_name, frame_payload, ambihand_payload
            )
    return output_path


def _metadata_payload(source: dict[str, Any]) -> dict[str, Any]:
    records: list[SourceFrameRecord] = source["records"]
    return {
        "frame_indexmap": np.asarray(
            [record.global_index_row for record in records], dtype=np.int64
        ),
        "frame_names": np.asarray(
            [record.frame_name for record in records], dtype=object
        ),
        "sequence_names": np.asarray(source["sequence_names"], dtype=object),
        "serial_names": np.asarray(source["serial_names"], dtype=object),
        "ycb_models": source["ycb_object_models"],
    }


def _write_split_files(
    split_dir: Path, split_frame_names: dict[str, list[str]]
) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    for split, frame_names in split_frame_names.items():
        split_path = split_dir / f"{split}.txt"
        tmp_path = split_path.with_suffix(".txt.tmp")
        tmp_path.write_text("\n".join(frame_names) + "\n", encoding="utf-8")
        tmp_path.replace(split_path)


def _write_packed_frame(
    store: Any,
    frame_name: str,
    frame_payload: dict[str, Any],
    ambihand_payload: dict[str, Any],
) -> None:
    store.create_dataset(
        f"{frame_name}/camera",
        data=pack_dexycb_camera_payload(frame_payload["camera"]),
        dtype=np.float32,
    )
    store.create_dataset(
        f"{frame_name}/hand",
        data=pack_dexycb_hand_payload(frame_payload["hand"]),
        dtype=np.float32,
    )
    store.create_dataset(
        f"{frame_name}/obj",
        data=pack_dexycb_obj_payload(frame_payload["obj"]),
        dtype=np.float32,
    )
    store.create_dataset(
        f"fromAmbiHand/{frame_name}/annotations",
        data=pack_dexycb_ambihand_payload(ambihand_payload),
        dtype=np.float32,
    )


def _frame_payload(
    record: SourceFrameRecord, ann: dict[str, Any], source: dict[str, Any]
) -> dict[str, Any]:
    hand = ann["hand"]
    extrinsics_id = source["sequence_extrinsics_ids"][record.global_seq_idx]
    camera_to_world = np.eye(4, dtype=np.float32)
    camera_to_world[:3] = np.asarray(
        source["extrinsics"][extrinsics_id][record.serial_name], dtype=np.float32
    ).reshape(3, 4)

    ycb_ids = np.asarray(
        [_ycb_id(str(name)) for name in ann["obj"]["names"]], dtype=np.int32
    )
    rotation = np.asarray(ann["obj"]["rotation"], dtype=np.float32)
    translation = np.asarray(ann["obj"]["translation"], dtype=np.float32).reshape(
        -1, 3
    )
    transforms = np.tile(np.eye(4, dtype=np.float32), (len(ycb_ids), 1, 1))
    transforms[:, :3, :3] = rotation
    transforms[:, :3, 3] = translation

    return {
        "camera": {
            "intrinsics": np.asarray(ann["cameraK"], dtype=np.float32),
            "camera_to_world": camera_to_world,
        },
        "hand": {
            "is_right": np.bool_(
                source["hand_type_list"][record.global_seq_idx] == "right"
            ),
            "joint2d": np.asarray(hand["joint2d"], dtype=np.float32),
            "joint3d": np.asarray(hand["joint3d"], dtype=np.float32),
            "mano_pose": np.asarray(hand["mano_pose"], dtype=np.float32),
            "mano_shape": np.asarray(hand["mano_shape"], dtype=np.float32),
            "mano_trans": np.asarray(hand["mano_trans"], dtype=np.float32),
        },
        "obj": {"ycb_ids": ycb_ids, "transforms": transforms},
    }


def _ambihand_payload(hand: dict[str, Any]) -> dict[str, Any]:
    return {
        "jvis": np.asarray(hand["jvis"]),
        "amb_finger_pose": {
            f"finger_{idx}": np.asarray(finger_pose, dtype=np.float32)
            for idx, finger_pose in enumerate(hand["amb_finger_pose"])
        },
    }


def pack_dexycb_camera_payload(camera: dict[str, Any]) -> ndarray:
    """Pack one frame-local camera annotation into one float32 vector."""
    return np.concatenate(
        [
            np.asarray(camera["intrinsics"], dtype=np.float32).reshape(-1),
            np.asarray(camera["camera_to_world"], dtype=np.float32).reshape(-1),
        ],
        axis=0,
    ).astype(np.float32, copy=False)


def pack_dexycb_hand_payload(hand: dict[str, Any]) -> ndarray:
    """Pack one frame-local native hand annotation into one float32 vector."""
    parts = [
        np.asarray([hand["is_right"]], dtype=np.float32),
        np.asarray(hand["joint2d"], dtype=np.float32).reshape(-1),
        np.asarray(hand["joint3d"], dtype=np.float32).reshape(-1),
        np.asarray(hand["mano_pose"], dtype=np.float32).reshape(-1),
        np.asarray(hand["mano_shape"], dtype=np.float32).reshape(-1),
        np.asarray(hand["mano_trans"], dtype=np.float32).reshape(-1),
    ]
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def pack_dexycb_obj_payload(obj: dict[str, Any]) -> ndarray:
    """Pack frame-local YCB IDs and transforms into one float32 vector."""
    ycb_ids = np.asarray(obj["ycb_ids"], dtype=np.float32)
    transforms = np.asarray(obj["transforms"], dtype=np.float32)
    obj_count = np.asarray([len(ycb_ids)], dtype=np.float32)
    return np.concatenate(
        [obj_count, ycb_ids, transforms.reshape(-1)], axis=0
    ).astype(np.float32, copy=False)


def pack_dexycb_ambihand_payload(ambihand: dict[str, Any]) -> ndarray:
    """Pack one frame's AmbiHand-derived annotations into a float32 vector."""
    finger_poses = ambihand["amb_finger_pose"]
    finger_arrays = [
        np.asarray(finger_poses[f"finger_{idx}"], dtype=np.float32)
        for idx in range(HAND_FINGER_COUNT_SIZE)
    ]
    finger_counts = np.asarray(
        [finger_array.shape[0] for finger_array in finger_arrays], dtype=np.float32
    )
    parts = [
        np.asarray(ambihand["jvis"], dtype=np.float32).reshape(-1),
        finger_counts,
    ]
    parts.extend(finger_array.reshape(-1) for finger_array in finger_arrays)
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def _frame_name(sequence_name: str, serial_name: str, frame_idx: int) -> str:
    return str(
        Path(sequence_name)
        / serial_name
        / IMAGE_FILENAME_TEMPLATE.format(frame_id=frame_idx)
    )


def _load_ycb_object_models(
    anno_dir: Path, used_ycb_names: set[str]
) -> dict[str, Any]:
    ycb_models_path = anno_dir / "YCB_models_tiny.pkl"
    if not ycb_models_path.exists():
        raise FileNotFoundError(f"Missing YCB model cache: {ycb_models_path}")
    with open(ycb_models_path, "rb") as f:
        ycb_object_models = pickle.load(f)
    return {
        str(_ycb_id(name)): {
            "name": name,
            "verts": np.asarray(ycb_object_models[name]["verts"], dtype=np.float32),
            "faces": np.asarray(ycb_object_models[name]["faces"], dtype=np.int32),
        }
        for name in sorted(used_ycb_names)
    }


def _ycb_id(ycb_name: str) -> int:
    return int(ycb_name.split("_", maxsplit=1)[0])


def _load_sequence_extrinsics(
    data_dir: Path, sequence_names: list[str]
) -> tuple[list[str], dict[str, Any]]:
    sequence_extrinsics_ids = []
    extrinsics: dict[str, Any] = {}
    for sequence_name in sequence_names:
        with open(data_dir / sequence_name / "meta.yml", encoding="utf-8") as f:
            sequence_meta = yaml.safe_load(f)
        extrinsics_id = str(sequence_meta["extrinsics"])
        sequence_extrinsics_ids.append(extrinsics_id)
        if extrinsics_id in extrinsics:
            continue
        extrinsics_path = (
            data_dir
            / "calibration"
            / f"extrinsics_{extrinsics_id}"
            / "extrinsics.yml"
        )
        with open(extrinsics_path, encoding="utf-8") as f:
            extrinsics[extrinsics_id] = yaml.unsafe_load(f)
    return sequence_extrinsics_ids, extrinsics


def _compact_extrinsics(
    extrinsics: dict[str, Any], serial_names: list[str]
) -> dict[str, dict[str, ndarray]]:
    compact_extrinsics = {}
    for extrinsics_id, payload in extrinsics.items():
        camera_payload = payload["extrinsics"]
        compact_extrinsics[extrinsics_id] = {
            serial_name: np.asarray(
                camera_payload[serial_name], dtype=np.float32
            ).reshape(12)
            for serial_name in serial_names
        }
    return compact_extrinsics


if __name__ == "__main__":
    main()
