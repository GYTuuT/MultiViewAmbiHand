"""Build global HO3Dv3 HDF5 annotation stores from source annotations.

Run this script from the repository root after adjusting ``CONFIG`` if needed.
It writes one dataset-level packed file, and external split
lists under ``H5Annotation``. Frames are stored once globally, with each frame's
hand fields matching its official train/evaluation owner.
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
from numpy import ndarray
from tqdm import tqdm

from common.utils.io import atomic_replace_h5, write_h5_tree
from data.HO3Dv3.dataset_reader_h5 import (
    pack_ho3dv3_ambihand_payload,
    pack_ho3dv3_camera_payload,
    pack_ho3dv3_eval_hand_payload,
    pack_ho3dv3_obj_payload,
    pack_ho3dv3_train_hand_payload,
)
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

FRAME_GROUP_TEMPLATE = "<annotation_split>/<sequence_folder>/rgb/<frame_id>.jpg"
RGB_STEM_TEMPLATE = "<annotation_split>/<sequence_folder>/rgb/<frame_id>"

CONFIG: dict[str, Any] = {
    "data_dir": str(PATH_MNG.ho3dv3.root),
    "output_dir": PATH_MNG.ho3dv3.annotation_dir,
    "split_dir": PATH_MNG.ho3dv3.annotation_dir / "splits",
    "overwrite": True,
    "max_frames_per_split": None,
}


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Configuration for global HO3Dv3 HDF5 annotation conversion."""

    data_dir: Path
    output_dir: Path
    split_dir: Path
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
            overwrite=bool(config["overwrite"]),
            max_frames_per_split=None if max_frames is None else int(max_frames),
        )


@dataclass(frozen=True)
class SourceFrameRecord:
    """One official HO3Dv3 frame mapped to global metadata indices."""

    annotation_split: str
    frame_name: str
    annotation_frame_key: str
    global_seq_idx: int
    view_idx: int
    frame_idx: int
    annotation_path: Path

    @property
    def global_index_row(self) -> tuple[int, int, int]:
        return (self.global_seq_idx, self.view_idx, self.frame_idx)


def main() -> None:
    """Build the configured global HO3Dv3 HDF5 annotation files."""
    build_h5_annotations(H5AnnotationBuildConfig.from_mapping(CONFIG))


def build_h5_annotations(config: H5AnnotationBuildConfig) -> list[Path]:
    """Build global HO3Dv3 HDF5 files and external split lists."""
    if not config.data_dir.is_dir():
        raise FileNotFoundError(f"Missing HO3Dv3 root: {config.data_dir}")

    output_path = config.output_dir / "HO3Dv3_GroundTruth_packed.h5"
    if output_path.exists() and not config.overwrite:
        raise FileExistsError(output_path)
    if not config.overwrite:
        for split in ("train", "evaluation"):
            split_path = config.split_dir / "official" / f"{split}.txt"
            if split_path.exists():
                raise FileExistsError(split_path)

    source = _load_global_source(config)
    written_path = _build_h5_file(config, source)
    _write_split_files(config.split_dir, source["split_frame_names"])
    return [written_path]


def _load_global_source(config: H5AnnotationBuildConfig) -> dict[str, Any]:
    split_indexes = {
        split: build_ho3dv3_index(config.data_dir, split)
        for split in ("train", "evaluation")
    }
    sequence_names: list[str] = []
    sequence_to_global_idx: dict[str, int] = {}
    sequence_calibration_names: list[str | None] = []
    records: list[SourceFrameRecord] = []
    official_splits: dict[str, list[str]] = {}

    serial_names = split_indexes["train"].serial_names
    calibration_orders: dict[str, ndarray] = {}
    for split, index in split_indexes.items():
        if index.serial_names != serial_names:
            raise ValueError(f"HO3Dv3 serial order differs in split {split!r}")
        calibration_orders.update(index.calibration_orders)
        frame_count = (
            len(index.filelist)
            if config.max_frames_per_split is None
            else min(len(index.filelist), config.max_frames_per_split)
        )
        official_splits[split] = [
            _rgb_frame_name(split, frame_key)
            for frame_key in index.filelist[:frame_count]
        ]
        for local_idx, annotation_frame_key in enumerate(
            index.filelist[:frame_count]
        ):
            local_seq_idx, view_idx, frame_idx = index.frame_indexmap[local_idx]
            sequence_name = index.sequence_names[int(local_seq_idx)]
            frame_name = _rgb_frame_name(split, annotation_frame_key)
            if sequence_name not in sequence_to_global_idx:
                sequence_to_global_idx[sequence_name] = len(sequence_names)
                sequence_names.append(sequence_name)
                sequence_calibration_names.append(
                    index.sequence_calibration_names[int(local_seq_idx)]
                )
            records.append(
                SourceFrameRecord(
                    annotation_split=split,
                    frame_name=frame_name,
                    annotation_frame_key=annotation_frame_key,
                    global_seq_idx=sequence_to_global_idx[sequence_name],
                    view_idx=int(view_idx),
                    frame_idx=int(frame_idx),
                    annotation_path=(
                        config.data_dir
                        / "custom_annotations"
                        / split
                        / f"{annotation_frame_key}.pkl"
                    ),
                )
            )

    merged_index = Ho3dv3Index(
        data_dir=config.data_dir,
        filelist=[record.frame_name for record in records],
        frame_indexmap=np.asarray(
            [record.global_index_row for record in records], dtype=np.int64
        ),
        sequence_names=sequence_names,
        serial_names=serial_names,
        sequence_calibration_names=sequence_calibration_names,
        calibration_orders=calibration_orders,
    )
    camera_to_world = _load_camera_to_world(config.data_dir, merged_index)
    return {
        "records": records,
        "merged_index": merged_index,
        "camera_to_world": camera_to_world,
        "split_frame_names": official_splits,
    }


def _build_h5_file(config: H5AnnotationBuildConfig, source: dict[str, Any]) -> Path:
    """Build packed annotations from a single pass over source pickles."""
    records: list[SourceFrameRecord] = source["records"]
    merged_index: Ho3dv3Index = source["merged_index"]
    used_object_names: set[str] = set()
    ycb_models_all = load_ycb_models(config.data_dir / "custom_annotations")
    output_path = config.output_dir / "HO3Dv3_GroundTruth_packed.h5"

    print(f"Writing HO3Dv3 global annotations to {output_path}")
    with atomic_replace_h5(output_path) as store:
        initial_metadata = _metadata_payload(source, ycb_models={})
        store.set_attrs(
            "/",
            {
                "dataset": "HO3Dv3",
                "split": "all",
                "frame_group_template": FRAME_GROUP_TEMPLATE,
                "rgb_stem_template": RGB_STEM_TEMPLATE,
                "split_policy": "external_frame_name_txt",
                "duplicate_policy": "single_storage_official_split_membership",
            },
        )
        write_h5_tree(store, "metadata", initial_metadata, object_policy="json")

        for record in tqdm(
            records,
            total=len(records),
            desc="ho3dv3-global-h5",
            ascii=True,
            unit="frame",
        ):
            with record.annotation_path.open("rb") as annotation_file:
                annotation = pickle.load(annotation_file)
            object_name = str(annotation["objName"])
            used_object_names.add(object_name)
            frame_payload = _frame_payload(
                record.annotation_split,
                annotation,
                _frame_camera_to_world(record, merged_index, source),
            )
            _write_packed_frame(
                store, record.frame_name, record.annotation_split, frame_payload
            )
            store.set_attrs(
                record.frame_name,
                {
                    "rgb_stem": record.frame_name.removesuffix(".jpg"),
                    "annotation_frame_key": record.annotation_frame_key,
                },
            )

        ycb_models = {
            str(_canonical_ycb_id(name)): {
                "name": name,
                "verts": np.asarray(ycb_models_all[name]["verts"], dtype=np.float32),
                "faces": np.asarray(ycb_models_all[name]["faces"], dtype=np.int32),
            }
            for name in sorted(used_object_names)
        }
        final_metadata = _metadata_payload(source, ycb_models=ycb_models)
        write_h5_tree(store, "metadata", final_metadata, object_policy="json")
    return output_path


def _metadata_payload(
    source: dict[str, Any], ycb_models: dict[str, Any]
) -> dict[str, Any]:
    records: list[SourceFrameRecord] = source["records"]
    merged_index: Ho3dv3Index = source["merged_index"]
    return {
        "frame_indexmap": np.asarray(
            [record.global_index_row for record in records], dtype=np.int64
        ),
        "frame_names": np.asarray(
            [record.frame_name for record in records], dtype=object
        ),
        "sequence_names": np.asarray(merged_index.sequence_names, dtype=object),
        "serial_names": np.asarray(merged_index.serial_names, dtype=object),
        "ycb_models": ycb_models,
    }


def _write_packed_frame(
    store: Any, frame_name: str, split: str, frame_payload: dict[str, Any]
) -> None:
    packed_camera = pack_ho3dv3_camera_payload(frame_payload["camera"])
    packed_hand = (
        pack_ho3dv3_train_hand_payload(frame_payload["hand"])
        if split == "train"
        else pack_ho3dv3_eval_hand_payload(frame_payload["hand"])
    )
    packed_obj = pack_ho3dv3_obj_payload(frame_payload["obj"])
    store.create_dataset(
        f"{frame_name}/camera", data=packed_camera, dtype=np.float32
    )
    store.create_dataset(f"{frame_name}/hand", data=packed_hand, dtype=np.float32)
    store.create_dataset(f"{frame_name}/obj", data=packed_obj, dtype=np.float32)
    if split == "train":
        packed_ambihand = pack_ho3dv3_ambihand_payload(frame_payload["ambihand"])
        store.create_dataset(
            f"fromAmbiHand/{frame_name}/annotations",
            data=packed_ambihand,
            dtype=np.float32,
        )


def _rgb_frame_name(annotation_split: str, annotation_frame_key: str) -> str:
    sequence_folder, frame_id = annotation_frame_key.split("/")
    return str(Path(annotation_split) / sequence_folder / "rgb" / f"{frame_id}.jpg")


def _write_split_files(
    split_dir: Path, split_frame_names: dict[str, list[str]]
) -> None:
    protocol_dir = split_dir / "official"
    protocol_dir.mkdir(parents=True, exist_ok=True)
    for split, frame_names in split_frame_names.items():
        split_path = protocol_dir / f"{split}.txt"
        tmp_path = split_path.with_suffix(".txt.tmp")
        tmp_path.write_text("\n".join(frame_names) + "\n", encoding="utf-8")
        tmp_path.replace(split_path)


@dataclass(frozen=True)
class Ho3dv3Index:
    """HO3Dv3 split index derived from the split file and calibration tree.

    The build script owns this index logic directly. ``filelist`` holds the
    raw ``<sequence_folder>/<frame_id>`` stems
    from ``<mode>.txt``; ``frame_indexmap`` has rows ``(seq_idx, view_idx,
    frame_idx)``; ``sequence_calibration_names`` is one calibration capture id
    per sequence (``None`` for monocular).

    Attributes
    ----------
    data_dir : Path
        HO3Dv3 root the index was built from.
    filelist : list[str]
        Frame stems in ``<mode>.txt`` order.
    frame_indexmap : ndarray
        Flat-frame index map. Shape: (N, 3), dtype int64.
    sequence_names : list[str]
        Capture names; calibrated multiview folders share one entry.
    serial_names : list[str]
        Physical camera labels ``cam_<view_idx>``.
    sequence_calibration_names : list[str | None]
        Calibration capture id per sequence; ``None`` for monocular.
    calibration_orders : dict[str, ndarray]
        Per-capture camera order read from ``cam_orders.txt``.
    """

    data_dir: Path
    filelist: list[str]
    frame_indexmap: ndarray
    sequence_names: list[str]
    serial_names: list[str]
    sequence_calibration_names: list[str | None]
    calibration_orders: dict[str, ndarray]

    def __len__(self) -> int:
        """Return the number of frames in the split."""
        return len(self.frame_indexmap)


def build_ho3dv3_index(data_dir: Path, mode: str) -> Ho3dv3Index:
    """Build the HO3Dv3 frame and calibration index for one split.

    Reads ``<mode>.txt`` for the frame list, scans
    ``calibration/<capture>/calibration/cam_orders.txt`` for multiview
    captures, and folds per-view sequence folders (e.g. ``ABF11``..``ABF14``)
    into one capture entry (``ABF1``).

    Parameters
    ----------
    data_dir : Path
        HO3Dv3 root.
    mode : str
        Split name, ``"train"`` or ``"evaluation"``.

    Returns
    -------
    Ho3dv3Index
        Split index consumed by ``_load_global_source``.

    Raises
    ------
    FileNotFoundError
        If the split file is missing.
    ValueError
        If ``cam_orders.txt`` does not map a sequence view exactly once, or a
        frame name is not an integer string.
    """
    split_file = data_dir / f"{mode}.txt"
    if not split_file.is_file():
        raise FileNotFoundError(f"HO3Dv3 split file not found: {split_file}")
    with split_file.open("r", encoding="utf-8") as txtfile:
        filelist = [line.strip() for line in txtfile if line.strip()]

    calibration_root = data_dir / "calibration"
    calibration_orders: dict[str, ndarray] = {}
    if calibration_root.is_dir():
        for capture_dir in sorted(calibration_root.iterdir()):
            camera_order_path = capture_dir / "calibration" / "cam_orders.txt"
            if not camera_order_path.is_file():
                continue
            camera_order = np.atleast_1d(
                np.loadtxt(camera_order_path, dtype=np.float64)
            ).astype(np.int64)
            calibration_orders[capture_dir.name] = camera_order

    # Longest capture names first so a folder prefix like "ABF1" does not match
    # "ABF11" before the longer capture id is considered.
    calibration_names = sorted(calibration_orders, key=len, reverse=True)
    sequence_indices: dict[str, int] = {}
    sequence_names: list[str] = []
    sequence_calibration_names: list[str | None] = []
    frame_index_rows: list[tuple[int, int, int]] = []

    for filename in filelist:
        sequence_folder, frame_name = filename.split("/")
        calibration_name = next(
            (
                name
                for name in calibration_names
                if sequence_folder.startswith(name)
                and sequence_folder[len(name) :].isdigit()
            ),
            None,
        )

        if calibration_name is None:
            sequence_name = sequence_folder
            view_idx = 0
        else:
            sequence_name = calibration_name
            sequence_view_idx = int(sequence_folder[len(calibration_name) :])
            camera_order = calibration_orders[calibration_name]
            physical_camera_indices = np.flatnonzero(
                camera_order == sequence_view_idx
            )
            if len(physical_camera_indices) != 1:
                raise ValueError(
                    "HO3Dv3 cam_orders.txt must map each sequence view "
                    f"exactly once, got capture={calibration_name!r}, "
                    f"sequence_view_idx={sequence_view_idx}, "
                    f"matches={physical_camera_indices.tolist()}"
                )
            view_idx = int(physical_camera_indices[0])

        if sequence_name not in sequence_indices:
            sequence_indices[sequence_name] = len(sequence_names)
            sequence_names.append(sequence_name)
            sequence_calibration_names.append(calibration_name)

        try:
            frame_idx = int(frame_name)
        except ValueError as exc:
            raise ValueError(
                f"HO3Dv3 frame names must be integer strings, got {filename!r}"
            ) from exc

        frame_index_rows.append(
            (sequence_indices[sequence_name], view_idx, frame_idx)
        )

    frame_indexmap = np.asarray(frame_index_rows, dtype=np.int64).reshape(-1, 3)
    num_cameras = max(
        (len(camera_order) for camera_order in calibration_orders.values()),
        default=1,
    )
    serial_names = [f"cam_{camera_idx}" for camera_idx in range(num_cameras)]

    return Ho3dv3Index(
        data_dir=data_dir,
        filelist=filelist,
        frame_indexmap=frame_indexmap,
        sequence_names=sequence_names,
        serial_names=serial_names,
        sequence_calibration_names=sequence_calibration_names,
        calibration_orders=calibration_orders,
    )


def load_ycb_models(custom_annotations_dir: Path) -> dict[str, Any]:
    """Load the tiny YCB object mesh cache shared by HO3Dv3 splits.

    Parameters
    ----------
    custom_annotations_dir : Path
        ``custom_annotations`` directory containing ``YCB_models_tiny.pkl``.

    Returns
    -------
    dict[str, Any]
        Mapping ``{ycb_name: {"verts": ..., "faces": ...}}``.

    Raises
    ------
    FileNotFoundError
        If the cache file is missing.
    """
    ycb_models_path = custom_annotations_dir / "YCB_models_tiny.pkl"
    if not ycb_models_path.is_file():
        raise FileNotFoundError(
            f"HO3Dv3 YCB model file not found: {ycb_models_path}"
        )
    with ycb_models_path.open("rb") as f:
        return pickle.load(f)


def _frame_payload(
    split: str, annotation: dict[str, Any], camera_to_world: ndarray
) -> dict[str, Any]:
    """Normalize one custom pickle annotation into the unpacked HDF5 schema.

    The original HO3Dv3 ``handTrans`` uses the manopth convention
    (``wrist = root_joint_LBS + handTrans``). We convert it to the root-centered
    convention (``wrist == mano_trans``) by using the GT wrist position from
    ``handJoints3D[0]``, making the stored ``mano_trans`` directly compatible
    with ``RotVectorManolayer(set_root_as_origin=True)``.
    """
    joint3d = np.asarray(annotation["handJoints3D"], dtype=np.float32).reshape(21, 3)
    if split == "train":
        hand_payload = {
            "is_right": True,
            "mano_pose": np.asarray(annotation["handPose"], dtype=np.float32),
            "mano_shape": np.asarray(annotation["handBeta"], dtype=np.float32),
            "mano_trans": joint3d[0].copy(),
            "joint3d": joint3d,
        }
        ambihand_payload = {
            "jvis": np.asarray(annotation["handJvis"], dtype=np.bool_),
            "amb_finger_pose": {
                f"finger_{finger_idx}": np.asarray(finger_poses, dtype=np.float32)
                for finger_idx, finger_poses in enumerate(
                    annotation["handAmbFingerPose"]
                )
            },
        }
    else:
        hand_payload = {
            "is_right": True,
            "joint3d": joint3d,
            "vert3d": np.asarray(annotation["handVerts3D"], dtype=np.float32),
        }
        ambihand_payload = None

    object_transform = np.eye(4, dtype=np.float32)
    object_transform[:3, :3] = np.asarray(
        annotation["objRot"], dtype=np.float32
    ).reshape(3, 3)
    object_transform[:3, 3] = np.asarray(
        annotation["objTrans"], dtype=np.float32
    ).reshape(3)
    frame_payload = {
        "camera": {
            "intrinsics": np.asarray(annotation["camMat"], dtype=np.float32),
            "camera_to_world": np.asarray(camera_to_world, dtype=np.float32),
        },
        "hand": hand_payload,
        "obj": {
            "ycb_ids": np.asarray(
                [_canonical_ycb_id(str(annotation["objName"]))], dtype=np.int32
            ),
            "transforms": object_transform[None],
        },
    }
    if ambihand_payload is not None:
        frame_payload["ambihand"] = ambihand_payload
    return frame_payload


def _frame_camera_to_world(
    record: SourceFrameRecord, index: Ho3dv3Index, source: dict[str, Any]
) -> ndarray:
    """Resolve the current frame's camera-to-capture-reference transform."""
    calibration_name = index.sequence_calibration_names[record.global_seq_idx]
    if calibration_name is None:
        return np.eye(4, dtype=np.float32)
    serial_name = index.serial_names[record.view_idx]
    return np.asarray(
        source["camera_to_world"][calibration_name][serial_name], dtype=np.float32
    )


def _canonical_ycb_id(object_name: str) -> int:
    """Return the canonical integer prefix from one YCB object name."""
    return int(object_name.split("_", 1)[0])


def _load_camera_to_world(
    data_dir: Path, index: Ho3dv3Index
) -> dict[str, dict[str, ndarray]]:
    """Load frame-local extrinsics for referenced calibrated captures."""
    calibration_names = sorted(
        {name for name in index.sequence_calibration_names if name is not None}
    )
    extrinsics: dict[str, dict[str, ndarray]] = {}

    for calibration_name in calibration_names:
        calibration_dir = data_dir / "calibration" / calibration_name / "calibration"
        camera_order = np.asarray(
            index.calibration_orders[calibration_name], dtype=np.int64
        )
        extrinsics[calibration_name] = {}

        for view_idx in range(len(camera_order)):
            serial_name = f"cam_{view_idx}"
            extrinsics[calibration_name][serial_name] = np.asarray(
                np.loadtxt(calibration_dir / f"trans_{view_idx}.txt"),
                dtype=np.float32,
            ).reshape(4, 4)
    return extrinsics


if __name__ == "__main__":
    main()
