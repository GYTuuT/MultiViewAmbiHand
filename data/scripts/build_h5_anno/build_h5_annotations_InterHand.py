"""Build per-image InterHand single and interacting GroundTruth HDF5 files."""

from __future__ import annotations

import os
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, os.getcwd())

import numpy as np
import torch
from numpy.typing import NDArray
from tqdm import tqdm

from common.kinematics import (
    Mano_Rotvec_Mean_Left,
    Mano_Rotvec_Mean_Right,
    RotVectorManolayer,
)
from common.utils.geometry import RotationCvt
from common.utils.io import H5ReadWriteStore, atomic_replace_h5, write_h5_tree
from common.utils.io.cross_filesystem import load_json
from data.InterHand.dataset_reader_h5 import (
    InterHandCameraGroundTruth,
    InterHandHandGroundTruth,
    pack_interhand_camera_payload,
    pack_interhand_hand_payload,
)
from data.InterHand.frame_ops import project_camera_points
from ProjectPathManager import PROJECT_PATH_MANAGER

SPLITS = ("train", "val", "test")
SINGLE_PACKED_NAME = "InterHand_Single_GroundTruth_packed.h5"
INTERACT_PACKED_NAME = "InterHand_Interact_GroundTruth_packed.h5"
SOURCE_TO_NATURAL_JOINTS = np.asarray(
    [20, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16],
    dtype=np.int64,
)


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Direct-entry settings for one complete InterHand conversion run.

    Attributes
    ----------
    source_root : pathlib.Path
        InterHand2.6M root containing ``annotations`` and ``images``.
    annotation_dir : pathlib.Path
        Destination root for two packed HDF5 files and external split lists.
    mano_model_dir : pathlib.Path
        Directory containing left and right MANO pickle assets.
    mano_batch_size : int
        Number of source MANO fits decoded together on CPU.
    """

    source_root: Path
    annotation_dir: Path
    mano_model_dir: Path
    mano_batch_size: int = 4096


@dataclass(frozen=True)
class _WorldHand:
    pose: NDArray[np.float32]
    shape: NDArray[np.float32]
    joints: NDArray[np.float32]


@dataclass(frozen=True)
class _Camera:
    intrinsics: NDArray[np.float32]
    world_to_camera: NDArray[np.float32]
    center_world_m: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


@dataclass
class _CategoryRows:
    frame_names: list[str] = field(default_factory=list)
    frame_indexmap: list[tuple[int, int, int]] = field(default_factory=list)
    source_annotation_ids: list[int] = field(default_factory=list)
    subject_ids: list[int] = field(default_factory=list)
    capture_ids: list[int] = field(default_factory=list)
    sequence_names: list[str] = field(default_factory=list)
    view_names: list[str] = field(default_factory=list)
    split_frame_names: dict[str, list[str]] = field(
        default_factory=lambda: {split: [] for split in SPLITS}
    )
    _sequence_indices: dict[str, int] = field(default_factory=dict)
    _view_indices: dict[str, int] = field(default_factory=dict)
    _frame_name_set: set[str] = field(default_factory=set)
    _multiview_cells: set[tuple[int, int, int]] = field(default_factory=set)

    def append(
        self,
        *,
        split: str,
        frame_name: str,
        sequence_name: str,
        view_name: str,
        source_frame_idx: int,
        source_annotation_id: int,
        subject_id: int,
        capture_id: int,
    ) -> None:
        """Append one global image identity while preserving first-seen tables."""
        if frame_name in self._frame_name_set:
            raise ValueError(f"Duplicate InterHand frame key: {frame_name}")
        sequence_idx = self._sequence_indices.setdefault(
            sequence_name, len(self._sequence_indices)
        )
        if sequence_idx == len(self.sequence_names):
            self.sequence_names.append(sequence_name)
        view_idx = self._view_indices.setdefault(view_name, len(self._view_indices))
        if view_idx == len(self.view_names):
            self.view_names.append(view_name)
        cell = sequence_idx, view_idx, source_frame_idx
        if cell in self._multiview_cells:
            raise ValueError(
                "Duplicate InterHand multiview cell for "
                f"sequence={sequence_name}, view={view_name}, "
                f"frame={source_frame_idx}"
            )
        self._frame_name_set.add(frame_name)
        self._multiview_cells.add(cell)
        self.frame_names.append(frame_name)
        self.frame_indexmap.append(cell)
        self.source_annotation_ids.append(source_annotation_id)
        self.subject_ids.append(subject_id)
        self.capture_ids.append(capture_id)
        self.split_frame_names[split].append(frame_name)

    def metadata(self) -> dict[str, Any]:
        """Return typed row-aligned metadata for HDF5 persistence."""
        return {
            "frame_indexmap": np.asarray(self.frame_indexmap, dtype=np.int64),
            "frame_names": np.asarray(self.frame_names, dtype=object),
            "sequence_names": np.asarray(self.sequence_names, dtype=object),
            "view_names": np.asarray(self.view_names, dtype=object),
            "source_annotation_ids": np.asarray(
                self.source_annotation_ids, dtype=np.int64
            ),
            "subject_ids": np.asarray(self.subject_ids, dtype=np.int32),
            "capture_ids": np.asarray(self.capture_ids, dtype=np.int32),
        }


def main() -> None:
    """Build all configured InterHand GroundTruth artifacts."""
    paths = PROJECT_PATH_MANAGER.interhand
    config = H5AnnotationBuildConfig(
        source_root=paths.root,
        annotation_dir=paths.annotation_dir,
        mano_model_dir=PROJECT_PATH_MANAGER.mano_model_dir,
    )
    build_interhand_ground_truth(
        config.source_root,
        config.annotation_dir,
        config.mano_model_dir,
        config.mano_batch_size,
    )


def build_interhand_ground_truth(
    source_root: str | Path,
    annotation_dir: str | Path,
    mano_model_dir: str | Path,
    mano_batch_size: int = 4096,
) -> tuple[Path, Path]:
    """Convert full InterHand annotations into two packed per-frame artifacts.

    Single-hand and complete interacting-hand memberships are derived from the
    full COCO tables. Repository MANO forward kinematics is the sole 3D-joint
    authority, and every view projects those generated camera-space joints.

    Parameters
    ----------
    source_root : str or pathlib.Path
        InterHand2.6M root containing the official split annotations.
    annotation_dir : str or pathlib.Path
        Output root for fixed HDF5 names and ``splits/{single,interact}``.
    mano_model_dir : str or pathlib.Path
        Directory containing ``MANO_LEFT.pkl`` and ``MANO_RIGHT.pkl``.
    mano_batch_size : int, default=4096
        Positive CPU decoding batch size. It affects throughput, not row order.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Single packed and interact packed targets in that order.

    Side Effects
    ------------
    Atomically replaces each HDF5 after a clean conversion, then atomically
    installs six external split lists. Source annotations and images remain
    read-only.
    """
    if mano_batch_size <= 0:
        raise ValueError(f"mano_batch_size must be positive, got {mano_batch_size}")
    source_path = Path(source_root)
    output_root = Path(annotation_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    output_paths = (
        output_root / SINGLE_PACKED_NAME,
        output_root / INTERACT_PACKED_NAME,
    )
    mano_layers = {
        side: RotVectorManolayer(
            str(mano_model_dir),
            side,
            set_root_as_origin=False,
            fix_left_shapedirs=True,
            finger_tips_mode="manopth",
        ).eval()
        for side in ("left", "right")
    }
    single_rows = _CategoryRows()
    interact_rows = _CategoryRows()

    with ExitStack() as stack:
        stores = tuple(
            stack.enter_context(atomic_replace_h5(path)) for path in output_paths
        )
        for split in SPLITS:
            _write_split(
                source_path,
                split,
                stores,
                single_rows,
                interact_rows,
                mano_layers,
                mano_batch_size,
            )
        write_h5_tree(
            stores[0], "metadata", single_rows.metadata(), object_policy="json"
        )
        write_h5_tree(
            stores[1], "metadata", interact_rows.metadata(), object_policy="json"
        )
        for store in stores:
            store.flush()

    _install_split_lists(output_root, "single", single_rows.split_frame_names)
    _install_split_lists(output_root, "interact", interact_rows.split_frame_names)
    return output_paths


def _write_split(
    source_root: Path,
    split: str,
    stores: tuple[H5ReadWriteStore, ...],
    single_rows: _CategoryRows,
    interact_rows: _CategoryRows,
    mano_layers: dict[str, RotVectorManolayer],
    mano_batch_size: int,
) -> None:
    annotation_root = source_root / "annotations" / split
    prefix = f"InterHand2.6M_{split}"
    coco = load_json(annotation_root / f"{prefix}_data.json")
    camera_source = load_json(annotation_root / f"{prefix}_camera.json")
    mano_source = load_json(annotation_root / f"{prefix}_MANO_NeuralAnnot.json")
    images = coco["images"]
    annotations = coco["annotations"]
    if len(images) != len(annotations):
        raise ValueError(f"InterHand {split} image and annotation counts differ")
    cameras = _convert_cameras(camera_source)
    del camera_source
    world_hands = _decode_world_hands(mano_source, mano_layers, mano_batch_size)
    del mano_source

    rows = zip(images, annotations, strict=True)
    for image, annotation in tqdm(
        rows,
        total=len(images),
        desc=f"interhand-{split}",
        ascii=True,
        unit="image",
        disable=not sys.stderr.isatty(),
    ):
        if int(annotation["image_id"]) != int(image["id"]):
            raise ValueError(
                f"InterHand {split} image/annotation id mismatch at "
                f"image {image['id']}"
            )
        hand_type = str(annotation["hand_type"])
        if hand_type not in {"left", "right", "interacting"}:
            raise ValueError(f"Unknown InterHand hand_type: {hand_type!r}")
        capture = str(image["capture"])
        source_frame = int(image["frame_idx"])
        moment_key = capture, str(source_frame)
        camera_key = capture, str(image["camera"])
        moment = world_hands.get(moment_key, {})
        camera = cameras[camera_key]
        bbox, source_valid, hand_type_valid = _normalize_source_annotation(
            annotation
        )
        frame_name = f"images/{split}/{image['file_name']}"
        identity = {
            "split": split,
            "frame_name": frame_name,
            "sequence_name": (f"{split}/Capture{capture}/{image['seq_name']}"),
            "view_name": f"cam{image['camera']}",
            "source_frame_idx": source_frame,
            "source_annotation_id": int(annotation["id"]),
            "subject_id": int(image["subject"]),
            "capture_id": int(image["capture"]),
        }

        if hand_type in {"left", "right"} and hand_type in moment:
            hand = _convert_hand_to_camera(
                moment[hand_type], camera, source_valid, hand_type
            )
            _write_single_frame(
                stores[0], frame_name, camera, bbox, hand_type_valid, hand
            )
            single_rows.append(**identity)

        if hand_type == "interacting" and "left" in moment and "right" in moment:
            hand_left = _convert_hand_to_camera(
                moment["left"], camera, source_valid, "left"
            )
            hand_right = _convert_hand_to_camera(
                moment["right"], camera, source_valid, "right"
            )
            _write_interact_frame(
                stores[1],
                frame_name,
                camera,
                bbox,
                hand_type_valid,
                hand_left,
                hand_right,
            )
            interact_rows.append(**identity)


def _decode_world_hands(
    mano_source: dict[str, Any],
    mano_layers: dict[str, RotVectorManolayer],
    batch_size: int,
) -> dict[tuple[str, str], dict[str, _WorldHand]]:
    source_by_side: dict[str, list[tuple[tuple[str, str], dict[str, Any]]]] = {
        "left": [],
        "right": [],
    }
    for capture, frames in mano_source.items():
        for source_frame, hands in frames.items():
            for side in ("left", "right"):
                if hands.get(side) is not None:
                    source_by_side[side].append(
                        ((capture, source_frame), hands[side])
                    )

    result: dict[tuple[str, str], dict[str, _WorldHand]] = {}
    means = {
        "left": np.asarray(Mano_Rotvec_Mean_Left, dtype=np.float32),
        "right": np.asarray(Mano_Rotvec_Mean_Right, dtype=np.float32),
    }
    with torch.inference_mode():
        for side, records in source_by_side.items():
            layer = mano_layers[side]
            for start in range(0, len(records), batch_size):
                chunk = records[start : start + batch_size]
                poses = np.asarray(
                    [entry["pose"] for _key, entry in chunk], dtype=np.float32
                ).reshape(-1, 48)
                poses = poses + means[side][None]
                shapes = np.asarray(
                    [entry["shape"] for _key, entry in chunk], dtype=np.float32
                ).reshape(-1, 10)
                translations = np.asarray(
                    [entry["trans"] for _key, entry in chunk], dtype=np.float32
                ).reshape(-1, 3)
                if not (
                    np.isfinite(poses).all()
                    and np.isfinite(shapes).all()
                    and np.isfinite(translations).all()
                ):
                    raise ValueError(f"Non-finite InterHand {side} MANO source")
                pose_tensor = torch.from_numpy(poses)
                joints = layer.forward_joints(
                    pose_tensor[:, :3],
                    pose_tensor[:, 3:].reshape(-1, 15, 3),
                    torch.from_numpy(shapes),
                    torch.from_numpy(translations),
                ).numpy()
                for chunk_idx, (key, _entry) in enumerate(chunk):
                    result.setdefault(key, {})[side] = _WorldHand(
                        pose=poses[chunk_idx].copy(),
                        shape=shapes[chunk_idx].copy(),
                        joints=np.asarray(joints[chunk_idx], dtype=np.float32),
                    )
    return result


def _convert_cameras(
    camera_source: dict[str, Any],
) -> dict[tuple[str, str], _Camera]:
    cameras: dict[tuple[str, str], _Camera] = {}
    for capture, calibration in camera_source.items():
        camera_ids = calibration["focal"].keys()
        for camera_id in camera_ids:
            focal = np.asarray(calibration["focal"][camera_id], dtype=np.float32)
            principal = np.asarray(
                calibration["princpt"][camera_id], dtype=np.float32
            )
            world_to_camera = np.asarray(
                calibration["camrot"][camera_id], dtype=np.float32
            ).reshape(3, 3)
            center_world_m = (
                np.asarray(calibration["campos"][camera_id], dtype=np.float32)
                / 1000.0
            )
            if not (
                np.isfinite(focal).all()
                and np.isfinite(principal).all()
                and np.isfinite(world_to_camera).all()
                and np.isfinite(center_world_m).all()
            ):
                raise ValueError(
                    f"Non-finite InterHand camera {capture}/{camera_id}"
                )
            intrinsics = np.asarray(
                [
                    [focal[0], 0.0, principal[0]],
                    [0.0, focal[1], principal[1]],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            camera_to_world = np.eye(4, dtype=np.float32)
            camera_to_world[:3, :3] = world_to_camera.T
            camera_to_world[:3, 3] = center_world_m
            cameras[capture, camera_id] = _Camera(
                intrinsics=intrinsics,
                world_to_camera=world_to_camera,
                center_world_m=center_world_m,
                camera_to_world=camera_to_world,
            )
    return cameras


def _normalize_source_annotation(
    annotation: dict[str, Any],
) -> tuple[NDArray[np.float32], NDArray[np.bool_], bool]:
    bbox = np.asarray(annotation["bbox"], dtype=np.float32)
    if bbox.shape != (4,) or not np.isfinite(bbox).all():
        raise ValueError(f"Invalid InterHand bbox at annotation {annotation['id']}")
    if bbox[2] <= 0.0 or bbox[3] <= 0.0:
        raise ValueError(
            f"Non-positive InterHand bbox at annotation {annotation['id']}"
        )
    source_valid = np.asarray(annotation["joint_valid"])
    if source_valid.shape not in {(42,), (42, 1)}:
        raise ValueError(
            f"InterHand joint_valid must have 42 entries, got {source_valid.shape}"
        )
    source_valid = source_valid.reshape(42)
    if not np.all((source_valid == 0) | (source_valid == 1)):
        raise ValueError("InterHand joint_valid must contain only binary values")
    hand_type_valid = annotation["hand_type_valid"]
    if hand_type_valid not in (0, 1, False, True):
        raise ValueError("InterHand hand_type_valid must be binary")
    return bbox, np.asarray(source_valid, dtype=np.bool_), bool(hand_type_valid)


def _convert_hand_to_camera(
    world_hand: _WorldHand,
    camera: _Camera,
    source_valid: NDArray[np.bool_],
    side: str,
) -> InterHandHandGroundTruth:
    joints = (
        (world_hand.joints - camera.center_world_m) @ camera.world_to_camera.T
    ).astype(np.float32)
    if not np.isfinite(joints).all() or np.any(joints[:, 2] <= 0.0):
        raise ValueError("InterHand generated MANO joints must have positive depth")
    joint2d = project_camera_points(joints, camera.intrinsics)
    pose = world_hand.pose.copy()
    root_world = np.asarray(RotationCvt.rvc_2_rmt(pose[:3]), dtype=np.float32)
    pose[:3] = np.asarray(
        RotationCvt.rmt_2_rvc(camera.world_to_camera @ root_world), dtype=np.float32
    )
    side_valid = source_valid[:21] if side == "right" else source_valid[21:]
    joint_valid = side_valid[SOURCE_TO_NATURAL_JOINTS].copy()
    return {
        "is_right": side == "right",
        "joint2d": joint2d,
        "joint3d": joints,
        "joint_valid": joint_valid,
        "mano_pose": pose,
        "mano_shape": world_hand.shape.copy(),
        "mano_trans": joints[0].copy(),
    }


def _camera_ground_truth(camera: _Camera) -> InterHandCameraGroundTruth:
    return {
        "intrinsics": camera.intrinsics,
        "camera_to_world": camera.camera_to_world,
    }


def _write_single_frame(
    packed_store: H5ReadWriteStore,
    frame_name: str,
    camera: _Camera,
    bbox: NDArray[np.float32],
    hand_type_valid: bool,
    hand: InterHandHandGroundTruth,
) -> None:
    camera_truth = _camera_ground_truth(camera)
    _write_packed_common(
        packed_store, frame_name, camera_truth, bbox, hand_type_valid
    )
    packed_store.create_dataset(
        f"{frame_name}/hand",
        data=pack_interhand_hand_payload(hand),
        dtype=np.float32,
    )


def _write_interact_frame(
    packed_store: H5ReadWriteStore,
    frame_name: str,
    camera: _Camera,
    bbox: NDArray[np.float32],
    hand_type_valid: bool,
    hand_left: InterHandHandGroundTruth,
    hand_right: InterHandHandGroundTruth,
) -> None:
    camera_truth = _camera_ground_truth(camera)
    _write_packed_common(
        packed_store, frame_name, camera_truth, bbox, hand_type_valid
    )
    for name, hand in (("hand_left", hand_left), ("hand_right", hand_right)):
        packed_store.create_dataset(
            f"{frame_name}/{name}",
            data=pack_interhand_hand_payload(hand),
            dtype=np.float32,
        )


def _write_packed_common(
    store: H5ReadWriteStore,
    frame_name: str,
    camera: InterHandCameraGroundTruth,
    bbox: NDArray[np.float32],
    hand_type_valid: bool,
) -> None:
    store.create_dataset(
        f"{frame_name}/camera",
        data=pack_interhand_camera_payload(
            camera["intrinsics"], camera["camera_to_world"]
        ),
        dtype=np.float32,
    )
    store.create_dataset(f"{frame_name}/bbox", data=bbox, dtype=np.float32)
    store.create_dataset(
        f"{frame_name}/hand_type_valid",
        data=np.asarray(hand_type_valid, dtype=np.bool_),
        dtype=np.bool_,
    )


def _install_split_lists(
    annotation_dir: Path, category: str, split_frame_names: dict[str, list[str]]
) -> None:
    split_dir = annotation_dir / "splits" / category
    split_dir.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[tuple[Path, Path]] = []
    try:
        for split in SPLITS:
            target = split_dir / f"{split}.txt"
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=split_dir,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                for frame_name in split_frame_names[split]:
                    handle.write(f"{frame_name}\n")
                temporary_paths.append((Path(handle.name), target))
        for temporary, target in temporary_paths:
            os.replace(temporary, target)
    finally:
        for temporary, _target in temporary_paths:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
