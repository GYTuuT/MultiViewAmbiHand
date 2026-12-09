"""Build global HO3Dv3-Mv packed HDF5 annotation stores."""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, os.getcwd())

import cv2
import numpy as np
from numpy import ndarray
from tqdm import tqdm

from common.utils.io import (
    atomic_replace_h5,
    open_h5_readonly,
    read_h5_tree,
    write_h5_tree,
)
from data.HO3Dv3.dataset_reader_h5 import (
    pack_ho3dv3_camera_payload,
    pack_ho3dv3_obj_payload,
    pack_ho3dv3_train_hand_payload,
    unpack_ho3dv3_camera_payload,
    unpack_ho3dv3_eval_hand_payload,
    unpack_ho3dv3_obj_payload,
    unpack_ho3dv3_train_hand_payload,
)
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

SPLIT_SUBDIR = "HO3Dv3-Mv"
FRAME_GROUP_TEMPLATE = "<original_split>/<sequence_folder>/rgb/<frame_id>.jpg"
RGB_STEM_TEMPLATE = "<original_split>/<sequence_folder>/rgb/<frame_id>"

# HO3D-Mv 7-capture split. Train side: all five captures live entirely in the
# official train split. Evaluation side: GPMF1 lives in official train; SB1 is
# cross-split (SB10/SB12/SB14 in train, SB11/SB13 in evaluation).
MULTIVIEW_SPLIT_CONFIG: dict[str, list[str]] = {
    "train": ["ABF1", "BB1", "GSF1", "MDF1", "SiBF1"],
    "evaluation": ["GPMF1", "SB1"],
}

CONFIG: dict[str, Any] = {
    "data_dir": str(PATH_MNG.ho3dv3.root),
    "source_h5_path": (
        PATH_MNG.ho3dv3.annotation_dir / "HO3Dv3_GroundTruth_packed.h5"
    ),
    "output_dir": PATH_MNG.ho3dv3.annotation_dir,
    "split_dir": PATH_MNG.ho3dv3.annotation_dir / "splits" / SPLIT_SUBDIR,
    "overwrite": True,
    "transfer_err_threshold_mm": 5.0,
    "max_multiview_frames_per_split": None,
}


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Configuration for global HO3Dv3-Mv HDF5 conversion."""

    data_dir: Path
    source_h5_path: Path
    output_dir: Path
    split_dir: Path
    overwrite: bool
    transfer_err_threshold_mm: float
    max_multiview_frames_per_split: int | None

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> H5AnnotationBuildConfig:
        data_dir = Path(str(config["data_dir"]))
        output_dir = Path(str(config.get("output_dir", data_dir / "H5Annotation")))
        max_frames = config.get("max_multiview_frames_per_split")
        return cls(
            data_dir=data_dir,
            source_h5_path=Path(str(config["source_h5_path"])),
            output_dir=output_dir,
            split_dir=Path(
                str(config.get("split_dir", output_dir / "splits" / SPLIT_SUBDIR))
            ),
            overwrite=bool(config["overwrite"]),
            transfer_err_threshold_mm=float(config["transfer_err_threshold_mm"]),
            max_multiview_frames_per_split=(
                None if max_frames is None else int(max_frames)
            ),
        )


@dataclass(frozen=True)
class MvFrameRecord:
    """One HO3Dv3-Mv frame row mapped to global metadata indices."""

    seq_idx: int
    view_idx: int
    frame_idx: int
    frame_name: str
    annotation_frame_key: str
    original_split: str

    @property
    def global_index_row(self) -> tuple[int, int, int]:
        return (self.seq_idx, self.view_idx, self.frame_idx)


def main() -> None:
    """Build configured global HO3Dv3-Mv HDF5 annotation files."""
    build_h5_annotations(H5AnnotationBuildConfig.from_mapping(CONFIG))


def build_h5_annotations(config: H5AnnotationBuildConfig) -> list[Path]:
    """Build global HO3Dv3-Mv HDF5 files and external split lists."""
    if not config.data_dir.is_dir():
        raise FileNotFoundError(f"Missing HO3Dv3 root: {config.data_dir}")
    if not config.source_h5_path.is_file():
        raise FileNotFoundError(
            f"Missing source HO3Dv3 global packed HDF5: {config.source_h5_path}. "
            "Build it with data/scripts/build_h5_anno/build_h5_annotations_HO3Dv3.py first."
        )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = config.output_dir / "HO3Dv3-Mv_GroundTruth_packed.h5"
    if output_path.exists() and not config.overwrite:
        raise FileExistsError(output_path)

    source = _load_multiview_source(config)
    written_path = _build_h5_file(config, source)
    _write_split_files(config.split_dir, source["split_frame_names"])
    return [written_path]


def _load_multiview_source(config: H5AnnotationBuildConfig) -> dict[str, Any]:
    all_captures = [
        capture
        for captures in MULTIVIEW_SPLIT_CONFIG.values()
        for capture in captures
    ]
    cam_orders = _load_cam_orders(config.data_dir, all_captures)
    with open_h5_readonly(config.source_h5_path) as store:
        first_frame_name = str(
            store.read("metadata/frame_names", selection=0, asstr=True)
        )
        store.get_dataset(f"{first_frame_name}/camera")

    sequence_names = []
    sequence_to_global_idx: dict[str, int] = {}
    records: list[MvFrameRecord] = []
    split_frame_names: dict[str, list[str]] = {}

    for mv_split, captures in MULTIVIEW_SPLIT_CONFIG.items():
        split_cam_orders = {capture: cam_orders[capture] for capture in captures}
        index = _build_multiview_index(config.data_dir, captures, split_cam_orders)
        split_records = index.records
        if config.max_multiview_frames_per_split is not None:
            num_views = max(len(split_cam_orders[capture]) for capture in captures)
            split_records = split_records[
                : config.max_multiview_frames_per_split * num_views
            ]
        split_frame_names[mv_split] = [
            _rgb_frame_name(str(record[5]), f"{record[3]}/{record[4]}")
            for record in split_records
        ]
        for (
            local_seq_idx,
            view_idx,
            frame_idx,
            sf,
            fr_str,
            original_split,
        ) in split_records:
            capture = captures[local_seq_idx]
            if capture not in sequence_to_global_idx:
                sequence_to_global_idx[capture] = len(sequence_names)
                sequence_names.append(capture)
            annotation_frame_key = f"{sf}/{fr_str}"
            records.append(
                MvFrameRecord(
                    seq_idx=sequence_to_global_idx[capture],
                    view_idx=int(view_idx),
                    frame_idx=int(frame_idx),
                    frame_name=_rgb_frame_name(original_split, annotation_frame_key),
                    annotation_frame_key=annotation_frame_key,
                    original_split=original_split,
                )
            )

    return {
        "records": records,
        "sequence_names": sequence_names,
        "serial_names": [f"cam_{view_idx}" for view_idx in range(5)],
        "split_frame_names": split_frame_names,
    }


def _build_h5_file(config: H5AnnotationBuildConfig, source: dict[str, Any]) -> Path:
    records: list[MvFrameRecord] = source["records"]
    output_path = config.output_dir / "HO3Dv3-Mv_GroundTruth_packed.h5"
    print(f"Writing HO3Dv3-Mv global annotations to {output_path}")

    with atomic_replace_h5(output_path) as store:
        store.set_attrs(
            "/",
            {
                "dataset": "HO3Dv3-Mv",
                "split": "all",
                "frame_group_template": FRAME_GROUP_TEMPLATE,
                "rgb_stem_template": RGB_STEM_TEMPLATE,
                "split_policy": "external_frame_name_txt",
                "field_schema_policy": "uniform_across_splits",
            },
        )

        max_transfer_err_mm = 0.0
        eval_origin_count = 0
        used_ycb_ids: set[int] = set()
        with open_h5_readonly(config.source_h5_path) as source_store:
            canonical_sib = _global_canonical_train_siblings(records)
            threshold_m = config.transfer_err_threshold_mm * 1e-3
            for record in tqdm(
                records,
                total=len(records),
                desc="ho3dv3-mv-global-h5",
                ascii=True,
                unit="frame",
            ):
                frame_payload, transfer_err_m = _frame_payload(
                    source_store, record, canonical_sib
                )
                if transfer_err_m is not None:
                    if transfer_err_m > threshold_m:
                        raise ValueError(
                            f"Sibling transfer err {transfer_err_m * 1000:.2f}mm > "
                            f"{config.transfer_err_threshold_mm}mm at {record.frame_name}"
                        )
                    max_transfer_err_mm = max(
                        max_transfer_err_mm, transfer_err_m * 1000
                    )
                    eval_origin_count += 1
                used_ycb_ids.update(
                    int(ycb_id) for ycb_id in frame_payload["obj"]["ycb_ids"]
                )
                _write_packed_frame(store, record, frame_payload)
                store.set_attrs(
                    record.frame_name,
                    {
                        "rgb_stem": record.frame_name.removesuffix(".jpg"),
                        "annotation_frame_key": record.annotation_frame_key,
                    },
                )
            ycb_models = _load_ycb_models(source_store, used_ycb_ids)

        metadata = _metadata_payload(source, ycb_models)
        write_h5_tree(store, "metadata", metadata, object_policy="json")
        if eval_origin_count:
            print(
                f"  eval-origin frames completed by sibling transfer: "
                f"{eval_origin_count} (max joint err {max_transfer_err_mm:.3f}mm)"
            )
    return output_path


def _metadata_payload(
    source: dict[str, Any], ycb_models: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    records: list[MvFrameRecord] = source["records"]
    sequence_names: list[str] = source["sequence_names"]
    return {
        "frame_indexmap": np.asarray(
            [record.global_index_row for record in records], dtype=np.int64
        ),
        "frame_names": np.asarray(
            [record.frame_name for record in records], dtype=object
        ),
        "sequence_names": np.asarray(sequence_names, dtype=object),
        "serial_names": np.asarray(source["serial_names"], dtype=object),
        "ycb_models": ycb_models,
    }


def _global_canonical_train_siblings(records: list[MvFrameRecord]) -> dict[int, str]:
    per_capture: dict[int, dict[str, int]] = {}
    for record in records:
        if record.original_split != "train":
            continue
        sequence_views = per_capture.setdefault(record.seq_idx, {})
        sequence_views[record.annotation_frame_key.split("/")[0]] = record.view_idx
    return {
        seq_idx: min(sub_views, key=lambda subfolder: sub_views[subfolder])
        for seq_idx, sub_views in per_capture.items()
    }


def _frame_payload(
    source_store: Any, record: MvFrameRecord, canonical_sib: dict[int, str]
) -> tuple[dict[str, Any], float | None]:
    camera = unpack_ho3dv3_camera_payload(
        source_store.read(f"{record.frame_name}/camera")
    )
    obj = unpack_ho3dv3_obj_payload(source_store.read(f"{record.frame_name}/obj"))
    if record.original_split == "train":
        hand = unpack_ho3dv3_train_hand_payload(
            source_store.read(f"{record.frame_name}/hand")
        )
        return {"camera": camera, "hand": hand, "obj": obj}, None

    eval_hand = unpack_ho3dv3_eval_hand_payload(
        source_store.read(f"{record.frame_name}/hand")
    )
    sib_sf = canonical_sib[record.seq_idx]
    _sf, fr_str = record.annotation_frame_key.split("/")
    sib_frame_name = _rgb_frame_name("train", f"{sib_sf}/{fr_str}")
    sib_hand = unpack_ho3dv3_train_hand_payload(
        source_store.read(f"{sib_frame_name}/hand")
    )
    sib_camera = unpack_ho3dv3_camera_payload(
        source_store.read(f"{sib_frame_name}/camera")
    )
    extr_d = np.asarray(camera["camera_to_world"], dtype=np.float64)
    extr_s = np.asarray(sib_camera["camera_to_world"], dtype=np.float64)
    t_rel = np.linalg.inv(extr_d) @ extr_s
    sibling_joints = np.asarray(sib_hand["joint3d"], dtype=np.float64).reshape(21, 3)
    transferred_joints = (t_rel @ np.hstack([sibling_joints, np.ones((21, 1))]).T).T[
        :, :3
    ]
    err_m = float(
        np.linalg.norm(
            transferred_joints
            - np.asarray(eval_hand["joint3d"], dtype=np.float64).reshape(21, 3),
            axis=1,
        ).mean()
    )
    pose_d, shape_d, trans_d = _transfer_mano(sib_hand, extr_s, extr_d)
    return (
        {
            "camera": camera,
            "hand": {
                "is_right": bool(eval_hand["is_right"]),
                "mano_pose": pose_d,
                "mano_shape": shape_d,
                "mano_trans": trans_d,
                "joint3d": eval_hand["joint3d"],
            },
            "obj": obj,
        },
        err_m,
    )


def _rgb_frame_name(original_split: str, annotation_frame_key: str) -> str:
    sequence_folder, frame_id = annotation_frame_key.split("/")
    return str(Path(original_split) / sequence_folder / "rgb" / f"{frame_id}.jpg")


def _write_packed_frame(
    store: Any, record: MvFrameRecord, frame_payload: dict[str, Any]
) -> None:
    store.create_dataset(
        f"{record.frame_name}/camera",
        data=pack_ho3dv3_camera_payload(frame_payload["camera"]),
        dtype=np.float32,
    )
    store.create_dataset(
        f"{record.frame_name}/hand",
        data=pack_ho3dv3_train_hand_payload(frame_payload["hand"]),
        dtype=np.float32,
    )
    store.create_dataset(
        f"{record.frame_name}/obj",
        data=pack_ho3dv3_obj_payload(frame_payload["obj"]),
        dtype=np.float32,
    )


def _write_split_files(
    split_dir: Path, split_frame_names: dict[str, list[str]]
) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    for split, frame_names in split_frame_names.items():
        split_path = split_dir / f"{split}.txt"
        tmp_path = split_path.with_suffix(".txt.tmp")
        tmp_path.write_text("\n".join(frame_names) + "\n", encoding="utf-8")
        tmp_path.replace(split_path)


@dataclass(frozen=True)
class _MultiviewIndex:
    """Frame records for one multiview split.

    Each record is ``(seq_idx, view_idx, frame_idx, subfolder, frame_str,
    original_split)``. Records are ordered by capture, then frame index, then
    physical view index, so consecutive blocks of ``num_cameras`` records form
    one complete multiview frame.
    """

    records: list[tuple[int, int, int, str, str, str]]


def _build_multiview_index(
    data_dir: Path, captures: list[str], cam_orders: dict[str, ndarray]
) -> _MultiviewIndex:
    """Build the frame index for one multiview split.

    Scans both official split files (``train.txt``, ``evaluation.txt``), folds
    per-view subfolders of each capture into one entry, and keeps only frames
    present in all cameras (5-view intersection). ``SB1`` is thereby merged
    across the official train and evaluation splits.

    Parameters
    ----------
    data_dir : Path
        HO3Dv3 root.
    captures : list[str]
        Capture names for this multiview split, in sequence order.
    cam_orders : dict[str, ndarray]
        Per-capture camera order from the official metadata.

    Returns
    -------
    _MultiviewIndex
        Ordered frame records.

    Raises
    ------
    FileNotFoundError
        If a capture has no frames in either official split.
    ValueError
        If a capture does not expose all cameras, or no frame is shared by all
        cameras.
    """
    rows: list[tuple[str, str, str]] = []
    for official_split in ("train", "evaluation"):
        split_file = data_dir / f"{official_split}.txt"
        if not split_file.is_file():
            continue
        for line in split_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            subfolder, frame_str = line.split("/")
            rows.append((subfolder, frame_str, official_split))

    records: list[tuple[int, int, int, str, str, str]] = []
    for seq_idx, cap in enumerate(captures):
        cap_rows = [
            (sf, fr, osp)
            for (sf, fr, osp) in rows
            if sf.startswith(cap) and sf[len(cap) :].isdigit()
        ]
        if not cap_rows:
            raise FileNotFoundError(
                f"No HO3Dv3 frames for capture {cap!r} in train/evaluation splits"
            )
        sub_original = {sf: osp for (sf, _fr, osp) in cap_rows}
        expected_views = len(cam_orders[cap])
        if len(sub_original) != expected_views:
            raise ValueError(
                f"Capture {cap!r} exposes {len(sub_original)} cameras, "
                f"expected {expected_views}: {sorted(sub_original)}"
            )
        sub_phys = {
            sf: int(np.flatnonzero(cam_orders[cap] == int(sf[len(cap) :]))[0])
            for sf in sub_original
        }
        sub_frame_strs: dict[str, dict[int, str]] = defaultdict(dict)
        for sf, fr, _osp in cap_rows:
            sub_frame_strs[sf][int(fr)] = fr
        common_frames = sorted(
            set.intersection(*[set(sub_frame_strs[sf]) for sf in sub_original])
        )
        if not common_frames:
            raise ValueError(
                f"Capture {cap!r} has no frame shared by all {expected_views} "
                "cameras"
            )
        for frame_int in common_frames:
            for sf in sorted(sub_original, key=lambda s: sub_phys[s]):
                records.append(
                    (
                        seq_idx,
                        sub_phys[sf],
                        frame_int,
                        sf,
                        sub_frame_strs[sf][frame_int],
                        sub_original[sf],
                    )
                )
    return _MultiviewIndex(records=records)


def _transfer_mano(
    sib_hand: dict[str, Any], extr_s: ndarray, extr_d: ndarray
) -> tuple[ndarray, ndarray, ndarray]:
    """Analytic sibling-view MANO transfer via calibration extrinsics.

    MANO local joint rotations and shape are view-invariant. Only the root
    rotation and root translation are transformed. ``cv2.Rodrigues`` is used
    for axis-angle <-> matrix so the build does not depend on torch.

    Parameters
    ----------
    sib_hand : dict[str, Any]
        Sibling train hand payload (unpacked train packed vector).
    extr_s : ndarray
        Sibling camera-to-reference extrinsic. Shape: (4, 4).
    extr_d : ndarray
        Target camera-to-reference extrinsic. Shape: (4, 4).

    Returns
    -------
    tuple[ndarray, ndarray, ndarray]
        ``(pose_d, shape, trans_d)`` with ``pose_d`` (16, 3) float32, ``shape``
        (10,) float32, ``trans_d`` (3,) float32.
    """
    pose_s = np.asarray(sib_hand["mano_pose"], dtype=np.float64).reshape(16, 3)
    shape = np.asarray(sib_hand["mano_shape"], dtype=np.float64).reshape(10)
    trans_s = np.asarray(sib_hand["mano_trans"], dtype=np.float64).reshape(3)

    r_rel = np.linalg.inv(extr_d)[:3, :3] @ extr_s[:3, :3]
    r_s = cv2.Rodrigues(np.ascontiguousarray(pose_s[0]))[0]
    r_d = r_rel @ r_s
    root_d = cv2.Rodrigues(r_d)[0].reshape(3)

    pose_d = pose_s.copy()
    pose_d[0] = root_d
    t_rel = np.linalg.inv(extr_d) @ extr_s
    trans_d = (t_rel @ np.append(trans_s, 1.0))[:3]
    return (
        pose_d.astype(np.float32),
        shape.astype(np.float32),
        trans_d.astype(np.float32),
    )


def _load_cam_orders(data_dir: Path, captures: list[str]) -> dict[str, ndarray]:
    """Load physical camera orders needed to construct the five-view index."""
    return {
        capture: np.atleast_1d(
            np.loadtxt(
                data_dir
                / "calibration"
                / capture
                / "calibration"
                / "cam_orders.txt",
                dtype=np.float64,
            )
        ).astype(np.int64)
        for capture in captures
    }


def _load_ycb_models(
    source_store: Any, ycb_ids: set[int]
) -> dict[str, dict[str, Any]]:
    """Load only YCB meshes referenced by the selected HO3Dv3-Mv frames."""
    return {
        str(ycb_id): read_h5_tree(source_store, f"metadata/ycb_models/{ycb_id}")
        for ycb_id in sorted(ycb_ids)
    }


if __name__ == "__main__":
    main()
