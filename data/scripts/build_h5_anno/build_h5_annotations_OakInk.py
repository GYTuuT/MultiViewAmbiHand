"""Build global OakInk HDF5 annotation stores from source annotations.

Run from the repository root after adjusting ``CONFIG`` if needed:

```
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python \
    data/scripts/build_h5_anno/build_h5_annotations_OakInk.py
```

This script writes dataset-level annotation files under ``H5Annotation``:

- ``OakInk_GroundTruth_packed.h5`` for the packed per-frame-vector layout.
- ``splits/sp1/<split>.txt`` and ``splits/sp2/<split>.txt`` with one image path
  per line.

The HDF5 file stores each unique SP1/SP2 leaf frame once. Protocol split
membership is external and is not duplicated under ``metadata/splits``.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, os.getcwd())

import numpy as np
import torch
from numpy import ndarray
from pytorch3d.io import load_obj, load_ply
from tqdm import tqdm

from common.utils.io import atomic_replace_h5, write_h5_tree
from common.utils.geometry import QuaternionOperations
from common.utils.geometry.rotation_conversions import (
    matrix_to_axis_angle,
    quaternion_to_axis_angle,
    quaternion_to_matrix,
)
from data.OakInk.dataset_reader_h5 import (
    pack_oakink_camera_payload,
    pack_oakink_hand_payload,
    pack_oakink_obj_payload,
)
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

_QUATERNION_OPERATIONS = QuaternionOperations()

VIEW_NAMES = (
    "north_east_color",
    "south_east_color",
    "north_west_color",
    "south_west_color",
)
PROTOCOL_ALIASES = {"sp1": "split1", "sp2": "split2"}
FRAME_GROUP_TEMPLATE = "image/stream_jpg/<sequence>/<view_name>_<frame_id>.jpg"
IMAGE_PATH_TEMPLATE = FRAME_GROUP_TEMPLATE

CONFIG: dict[str, Any] = {
    "data_dir": str(PATH_MNG.oakink.root),
    "output_dir": PATH_MNG.oakink.annotation_dir,
    "split_dir": PATH_MNG.oakink.annotation_dir / "splits",
    "protocols": ("sp1", "sp2"),
    "splits": ("train", "val", "test"),
    "overwrite": True,
    "max_frames_per_split": None,
}


@dataclass(frozen=True)
class OakInkGlobalH5BuildConfig:
    """Configuration for global OakInk HDF5 annotation conversion."""

    data_dir: Path
    output_dir: Path
    split_dir: Path
    protocols: tuple[str, ...]
    splits: tuple[str, ...]
    overwrite: bool
    max_frames_per_split: int | None

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> OakInkGlobalH5BuildConfig:
        protocols = tuple(
            _normalize_protocol(str(protocol)) for protocol in config["protocols"]
        )
        invalid_protocols = set(protocols) - set(PROTOCOL_ALIASES)
        if invalid_protocols:
            raise ValueError(
                f"Unknown OakInk protocols: {sorted(invalid_protocols)}"
            )
        max_frames = config.get("max_frames_per_split")
        output_dir = Path(
            str(config.get("output_dir", Path(config["data_dir"]) / "H5Annotation"))
        )
        return cls(
            data_dir=Path(str(config["data_dir"])),
            output_dir=output_dir,
            split_dir=Path(str(config.get("split_dir", output_dir / "splits"))),
            protocols=protocols,
            splits=tuple(str(split) for split in config["splits"]),
            overwrite=bool(config["overwrite"]),
            max_frames_per_split=None if max_frames is None else int(max_frames),
        )


@dataclass(frozen=True)
class SourceFrameRecord:
    """One OakInk leaf frame mapped to global metadata indices."""

    frame_name: str
    sequence_id: str
    frame_id: int
    view_id: int
    hand_ids: tuple[int, ...]
    global_seq_idx: int
    local_frame_idx: int

    @property
    def global_index_row(self) -> tuple[int, int, int]:
        return (self.global_seq_idx, self.view_id, self.local_frame_idx)


def main() -> None:
    """Build the configured global OakInk HDF5 annotation files."""
    build_h5_annotations(OakInkGlobalH5BuildConfig.from_mapping(CONFIG))


def build_h5_annotations(config: OakInkGlobalH5BuildConfig) -> list[Path]:
    """Build global OakInk HDF5 annotation files and external split lists."""
    anno_dir = config.data_dir / "image" / "anno"
    obj_root = config.data_dir / "image" / "obj"
    if not anno_dir.exists():
        raise FileNotFoundError(f"Missing OakInk annotation directory: {anno_dir}")

    output_path = config.output_dir / "OakInk_GroundTruth_packed.h5"
    if output_path.exists() and not config.overwrite:
        raise FileExistsError(output_path)
    if not config.overwrite:
        for protocol in config.protocols:
            for split in config.splits:
                split_path = config.split_dir / protocol / f"{split}.txt"
                if split_path.exists():
                    raise FileExistsError(split_path)

    source = _load_global_source(config, anno_dir, obj_root)
    written_path = _build_h5_file(config, source)
    _write_split_files(config.split_dir, source["split_frame_names"])
    return [written_path]


def _load_global_source(
    config: OakInkGlobalH5BuildConfig, anno_dir: Path, obj_root: Path
) -> dict[str, Any]:
    split_frame_names: dict[str, dict[str, list[str]]] = {
        protocol: {split: [] for split in config.splits}
        for protocol in config.protocols
    }
    leaf_hands: dict[str, set[int]] = {}
    leaf_identity: dict[str, tuple[str, int, int]] = {}

    for protocol in config.protocols:
        official_protocol = PROTOCOL_ALIASES[protocol]
        for split in config.splits:
            official_records = _official_records(
                _split_file(anno_dir, official_protocol, split)
            )
            selected_records = _select_multiview_records(official_records)
            records = _collect_frames(selected_records)
            records = _limit_physical_frames(records, config.max_frames_per_split)
            for record in records:
                frame_name = _frame_name(
                    record.sequence_id, record.view_id, record.frame_id
                )
                hand_ids = set(record.hand_ids)
                split_frame_names[protocol][split].append(frame_name)
                if frame_name not in leaf_identity:
                    leaf_identity[frame_name] = (
                        record.sequence_id,
                        record.frame_id,
                        record.view_id,
                    )
                    leaf_hands[frame_name] = hand_ids
                elif leaf_hands[frame_name] != hand_ids:
                    raise ValueError(
                        f"Inconsistent OakInk hand slots for shared leaf {frame_name!r}: "
                        f"existing={sorted(leaf_hands[frame_name])}, "
                        f"current={sorted(hand_ids)}"
                    )

    sequence_frame_ids: dict[str, set[int]] = {}
    for sequence_id, frame_id, _view_id in leaf_identity.values():
        sequence_frame_ids.setdefault(sequence_id, set()).add(frame_id)
    sequence_names = sorted(sequence_frame_ids)
    sequence_to_global_idx = {name: idx for idx, name in enumerate(sequence_names)}
    sequence_index = {
        sequence_id: {
            frame_id: local_idx
            for local_idx, frame_id in enumerate(sorted(frame_ids))
        }
        for sequence_id, frame_ids in sequence_frame_ids.items()
    }

    records = []
    for frame_name in sorted(leaf_identity):
        sequence_id, frame_id, view_id = leaf_identity[frame_name]
        records.append(
            SourceFrameRecord(
                frame_name=frame_name,
                sequence_id=sequence_id,
                frame_id=frame_id,
                view_id=view_id,
                hand_ids=tuple(sorted(leaf_hands[frame_name])),
                global_seq_idx=sequence_to_global_idx[sequence_id],
                local_frame_idx=sequence_index[sequence_id][frame_id],
            )
        )

    object_ids = sorted(
        {
            _decode_seq_cat(sequence_id.split("/", maxsplit=1)[0])[0]
            for sequence_id in sequence_names
        }
    )
    object_models = {}
    for obj_id in object_ids:
        verts, faces = _load_object_mesh(obj_root, obj_id)
        object_models[obj_id] = {"verts": verts, "faces": faces}

    return {
        "records": records,
        "split_frame_names": split_frame_names,
        "sequence_names": sequence_names,
        "object_ids": object_ids,
        "object_models": object_models,
    }


def _build_h5_file(
    config: OakInkGlobalH5BuildConfig, source: dict[str, Any]
) -> Path:
    records: list[SourceFrameRecord] = source["records"]
    anno_dir = config.data_dir / "image" / "anno"
    output_path = config.output_dir / "OakInk_GroundTruth_packed.h5"
    object_index_by_id = {
        object_id: object_index
        for object_index, object_id in enumerate(source["object_ids"])
    }
    print(f"Writing OakInk global annotations to {output_path}")

    with atomic_replace_h5(output_path) as store:
        metadata = _metadata_payload(source)
        store.set_attrs(
            "/",
            {
                "dataset": "OakInk",
                "split": "all",
                "split_protocols": ",".join(config.protocols),
                "frame_group_template": FRAME_GROUP_TEMPLATE,
                "image_path_template": IMAGE_PATH_TEMPLATE,
                "split_policy": "external_frame_name_txt",
                "duplicate_policy": "single_storage_multi_protocol_split_membership",
                "camera_transform_convention": "camera_to_world",
                "mano_pose_format": "axis_angle_camera_flattened",
                "view_completeness": "seq_all_padded",
                "membership_granularity": "leaf_frame_multi_hand",
            },
        )
        write_h5_tree(store, "metadata", metadata, object_policy="json")

        for record in tqdm(
            records,
            total=len(records),
            desc="oakink-global-h5",
            ascii=True,
            unit="frame",
        ):
            object_id = _decode_seq_cat(
                record.sequence_id.split("/", maxsplit=1)[0]
            )[0]
            payload = _frame_payload(
                anno_dir,
                record.sequence_id,
                record.hand_ids,
                record.frame_id,
                record.view_id,
                object_index_by_id[object_id],
            )
            _write_packed_frame(store, record.frame_name, payload)
    return output_path


def _metadata_payload(source: dict[str, Any]) -> dict[str, Any]:
    records: list[SourceFrameRecord] = source["records"]
    frame_hand_mask = np.zeros((len(records), 2), dtype=bool)
    for data_idx, record in enumerate(records):
        frame_hand_mask[data_idx, list(record.hand_ids)] = True
    return {
        "frame_indexmap": np.asarray(
            [record.global_index_row for record in records], dtype=np.int64
        ),
        "frame_names": np.asarray(
            [record.frame_name for record in records], dtype=object
        ),
        "frame_hand_mask": frame_hand_mask,
        "sequence_names": np.asarray(source["sequence_names"], dtype=object),
        "view_names": np.asarray(list(VIEW_NAMES), dtype=object),
        "object_ids": np.asarray(source["object_ids"], dtype=object),
        "object_models": source["object_models"],
    }


def _write_split_files(
    split_dir: Path, split_frame_names: dict[str, dict[str, list[str]]]
) -> None:
    for protocol, protocol_splits in split_frame_names.items():
        protocol_dir = split_dir / protocol
        protocol_dir.mkdir(parents=True, exist_ok=True)
        for split, frame_names in protocol_splits.items():
            split_path = protocol_dir / f"{split}.txt"
            tmp_path = split_path.with_suffix(".txt.tmp")
            tmp_path.write_text("\n".join(frame_names) + "\n", encoding="utf-8")
            tmp_path.replace(split_path)


def _write_packed_frame(
    store: Any, frame_name: str, payload: dict[str, Any]
) -> None:
    store.require_group(frame_name)
    store.create_dataset(
        f"{frame_name}/camera",
        data=pack_oakink_camera_payload(payload["camera"]),
        dtype=np.float32,
    )
    for hand_idx in range(2):
        hand_key = f"hand_{hand_idx}"
        if hand_key not in payload:
            continue
        store.create_dataset(
            f"{frame_name}/{hand_key}",
            data=pack_oakink_hand_payload(payload[hand_key]),
            dtype=np.float32,
        )
    store.create_dataset(
        f"{frame_name}/obj",
        data=pack_oakink_obj_payload(payload["obj"]),
        dtype=np.float32,
    )


def _frame_payload(
    anno_dir: Path,
    seq_id: str,
    hand_ids: tuple[int, ...],
    frame_id: int,
    view_id: int,
    object_index: int,
) -> dict[str, Any]:
    base_hand_id = hand_ids[0]
    base_info_str = _info_str([seq_id, base_hand_id, frame_id, view_id])
    general_info = _load_pickle(anno_dir / "general_info" / f"{base_info_str}.pkl")
    extrinsics = np.asarray(general_info["cam_extr"], dtype=np.float32)

    payload: dict[str, Any] = {
        "camera": {
            "intrinsics": np.asarray(general_info["cam_intr"], dtype=np.float32),
            "camera_to_world": np.linalg.inv(extrinsics).astype(np.float32),
        }
    }
    for hand_id in hand_ids:
        record = [seq_id, hand_id, frame_id, view_id]
        info_str = _info_str(record)
        hand_general_info = (
            general_info
            if hand_id == base_hand_id
            else _load_pickle(anno_dir / "general_info" / f"{info_str}.pkl")
        )
        hand_anno = hand_general_info["hand_anno"]
        mano_pose = _mano_pose_camera(
            np.asarray(hand_anno["hand_pose"], dtype=np.float32).reshape(16, 4),
            extrinsics[:3, :3],
        ).reshape(48)
        mano_shape = np.asarray(hand_anno["hand_shape"], dtype=np.float32).reshape(
            10
        )
        mano_trans = _mano_trans_camera(
            np.asarray(hand_anno["hand_tsl"], dtype=np.float32), extrinsics
        )
        joint3d = np.asarray(
            _load_pickle(anno_dir / "hand_j" / f"{info_str}.pkl"), dtype=np.float32
        ).reshape(21, 3)
        payload[f"hand_{hand_id}"] = {
            "is_right": np.bool_(True),
            "joint3d": joint3d,
            "mano_pose": mano_pose,
            "mano_shape": mano_shape,
            "mano_trans": mano_trans,
        }

    camera_from_object = np.asarray(
        _load_pickle(anno_dir / "obj_transf" / f"{base_info_str}.pkl"),
        dtype=np.float32,
    ).reshape(4, 4)
    payload["obj"] = {
        "object_index": np.int32(object_index),
        "transform": camera_from_object,
    }
    return payload


@dataclass(frozen=True)
class FrameSelection:
    """Select official hand annotations stored in one image leaf."""

    sequence_id: str
    frame_id: int
    view_id: int
    hand_ids: tuple[int, ...]


def _split_file(anno_dir: Path, protocol: str, data_split: str) -> Path:
    if data_split == "test":
        return anno_dir / "split" / protocol / "seq_test.json"
    return (
        anno_dir / "split_train_val" / protocol / f"example_split_{data_split}.json"
    )


def _official_records(path: Path) -> set[tuple[str, int, int, int]]:
    with path.open("r", encoding="utf-8") as file_obj:
        records = json.load(file_obj)
    return {
        (str(record[0]), int(record[1]), int(record[2]), int(record[3]))
        for record in records
    }


def _select_multiview_records(
    official_records: set[tuple[str, int, int, int]],
) -> set[tuple[str, int, int, int]]:
    hand_frames = {
        (sequence_id, hand_id, frame_id)
        for sequence_id, hand_id, frame_id, _view_id in official_records
    }
    return {
        (sequence_id, hand_id, frame_id, view_id)
        for sequence_id, hand_id, frame_id in hand_frames
        for view_id in range(len(VIEW_NAMES))
    }


def _collect_frames(
    selected_records: set[tuple[str, int, int, int]],
) -> list[FrameSelection]:
    leaf_hands: dict[tuple[str, int, int], set[int]] = {}
    for sequence_id, hand_id, frame_id, view_id in selected_records:
        leaf_hands.setdefault((sequence_id, frame_id, view_id), set()).add(hand_id)
    return [
        FrameSelection(sequence_id, frame_id, view_id, tuple(sorted(hand_ids)))
        for (sequence_id, frame_id, view_id), hand_ids in sorted(leaf_hands.items())
    ]


def _limit_physical_frames(
    records: list[FrameSelection], max_frames: int | None
) -> list[FrameSelection]:
    if max_frames is None:
        return records
    retained_keys: set[tuple[str, int]] = set()
    for record in records:
        key = (record.sequence_id, record.frame_id)
        if key not in retained_keys and len(retained_keys) == max_frames:
            break
        retained_keys.add(key)
    return [
        record
        for record in records
        if (record.sequence_id, record.frame_id) in retained_keys
    ]


def _load_object_mesh(obj_root: Path, object_id: str) -> tuple[ndarray, ndarray]:
    matches = sorted(obj_root.glob(f"{object_id}.*"))
    if not matches:
        raise FileNotFoundError(
            f"Object mesh not found for OakInk object {object_id}"
        )
    object_path = matches[0]
    if object_path.suffix.lower() == ".obj":
        verts, faces, _ = load_obj(object_path, load_textures=False)
        vertices = verts.numpy().astype(np.float32)
        face_indices = faces.verts_idx.numpy().astype(np.int32)
    elif object_path.suffix.lower() == ".ply":
        verts, faces = load_ply(object_path)
        vertices = verts.numpy().astype(np.float32)
        face_indices = faces.numpy().astype(np.int32)
    else:
        raise ValueError(f"Unsupported OakInk object mesh: {object_path}")
    bbox_center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0
    return (vertices - bbox_center).astype(np.float32), face_indices


def _mano_pose_camera(hand_pose_quat: ndarray, extr_rotation: ndarray) -> ndarray:
    hand_pose = _QUATERNION_OPERATIONS.normalize(
        torch.as_tensor(hand_pose_quat, dtype=torch.float32).reshape(16, 4)
    )
    wrist_quat = hand_pose[:1]
    finger_quat = hand_pose[1:]
    extr_rot = torch.as_tensor(extr_rotation, dtype=torch.float32).reshape(1, 3, 3)
    wrist_rot_camera = extr_rot @ quaternion_to_matrix(wrist_quat)
    wrist_aa = matrix_to_axis_angle(wrist_rot_camera).numpy().reshape(1, 3)
    finger_aa = quaternion_to_axis_angle(finger_quat).numpy().reshape(15, 3)
    return np.concatenate([wrist_aa, finger_aa], axis=0).astype(np.float32)


def _mano_trans_camera(hand_tsl_world: ndarray, extrinsics: ndarray) -> ndarray:
    rotation = extrinsics[:3, :3]
    translation = extrinsics[:3, 3]
    return (
        rotation @ np.asarray(hand_tsl_world, dtype=np.float32) + translation
    ).astype(np.float32)


def _decode_seq_cat(seq_cat: str) -> tuple[str, str, tuple[str, ...]]:
    fields = seq_cat.split("_")
    obj_id = fields[0]
    action_id = fields[1]
    subject_ids = (fields[2], fields[3]) if action_id == "0004" else (fields[2],)
    return obj_id, action_id, subject_ids


def _info_str(info_item: list[Any]) -> str:
    return "__".join(str(value) for value in info_item).replace("/", "__")


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as annotation_file:
        return pickle.load(annotation_file)


def _frame_name(sequence_id: str, view_id: int, frame_id: int) -> str:
    return str(
        Path("image")
        / "stream_jpg"
        / sequence_id
        / f"{VIEW_NAMES[view_id]}_{frame_id}.jpg"
    )


def _normalize_protocol(protocol: str) -> str:
    if protocol == "split1":
        return "sp1"
    if protocol == "split2":
        return "sp2"
    return protocol


if __name__ == "__main__":
    main()
