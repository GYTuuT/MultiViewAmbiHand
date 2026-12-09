"""Build per-image ReInterHand bimanual GroundTruth HDF5 files."""

from __future__ import annotations

import os
import sys
import tempfile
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
from data.ReInterHand.dataset_reader_h5 import (
    ReInterHandCameraGroundTruth,
    ReInterHandHandGroundTruth,
    pack_reinterhand_camera_payload,
    pack_reinterhand_hand_payload,
)
from data.ReInterHand.frame_ops import project_camera_points
from ProjectPathManager import PROJECT_PATH_MANAGER

SPLITS = ("train", "test")
PACKED_NAME = "ReInterHand_GroundTruth_packed.h5"
IMAGE_SUBDIR = "Mugsy_cameras/envmap_per_frame/images"
TEST_CAPTURE_NAMES = (
    "m--20221215--0949--RNS217--pilot--ProjectGoliathScript--Hands--two-hands",
    "m--20221216--0953--NKC880--pilot--ProjectGoliathScript--Hands--two-hands",
    "m--20230317--1130--QZX685--pilot--ProjectGoliath--Hands--two-hands",
)


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Direct-entry settings for one complete ReInterHand conversion run.

    Attributes
    ----------
    source_root : pathlib.Path
        ReInterHand root containing the ``m--*`` capture directories.
    annotation_dir : pathlib.Path
        Destination root for the packed HDF5 and external split lists.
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
class _RowRegistry:
    frame_names: list[str] = field(default_factory=list)
    frame_indexmap: list[tuple[int, int, int]] = field(default_factory=list)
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
    ) -> None:
        """Append one global image identity while preserving first-seen tables."""
        if frame_name in self._frame_name_set:
            raise ValueError(f"Duplicate ReInterHand frame key: {frame_name}")
        sequence_idx = self._sequence_indices.setdefault(
            sequence_name, len(self._sequence_indices)
        )
        view_idx = self._view_indices.setdefault(view_name, len(self._view_indices))
        cell = sequence_idx, view_idx, source_frame_idx
        if cell in self._multiview_cells:
            raise ValueError(
                "Duplicate ReInterHand multiview cell for "
                f"sequence={sequence_name}, view={view_name}, "
                f"frame={source_frame_idx}"
            )
        self._frame_name_set.add(frame_name)
        self._multiview_cells.add(cell)
        self.frame_names.append(frame_name)
        self.frame_indexmap.append(cell)
        self.split_frame_names[split].append(frame_name)

    def metadata(self) -> dict[str, Any]:
        """Return typed row-aligned metadata for HDF5 persistence."""
        return {
            "frame_indexmap": np.asarray(self.frame_indexmap, dtype=np.int64),
            "frame_names": np.asarray(self.frame_names, dtype=object),
            "sequence_names": np.asarray(list(self._sequence_indices), dtype=object),
            "view_names": np.asarray(list(self._view_indices), dtype=object),
        }


def main() -> None:
    """Build all configured ReInterHand GroundTruth artifacts."""
    paths = PROJECT_PATH_MANAGER.reinterhand
    config = H5AnnotationBuildConfig(
        source_root=paths.root,
        annotation_dir=paths.annotation_dir,
        mano_model_dir=PROJECT_PATH_MANAGER.mano_model_dir,
    )
    build_reinterhand_ground_truth(
        config.source_root,
        config.annotation_dir,
        config.mano_model_dir,
        config.mano_batch_size,
    )


def build_reinterhand_ground_truth(
    source_root: str | Path,
    annotation_dir: str | Path,
    mano_model_dir: str | Path,
    mano_batch_size: int = 4096,
) -> Path:
    """Convert full ReInterHand fits into one packed per-frame bimanual artifact.

    JPG image membership defines the sample set. Repository MANO forward
    kinematics is the sole 3D-joint authority; every view projects those
    generated camera-space joints. Official capture assignment selects the
    external train and test splits.

    Parameters
    ----------
    source_root : str or pathlib.Path
        ReInterHand root containing the ``m--*`` capture directories.
    annotation_dir : str or pathlib.Path
        Output root for fixed HDF5 names and ``splits``.
    mano_model_dir : str or pathlib.Path
        Directory containing ``MANO_LEFT.pkl`` and ``MANO_RIGHT.pkl``.
    mano_batch_size : int, default=4096
        Positive CPU decoding batch size. It affects throughput, not row
        order.

    Returns
    -------
    pathlib.Path
        Packed target path.

    Side Effects
    ------------
    Atomically replaces each HDF5 after a clean conversion, then atomically
    installs the external train and test split lists. Source captures and
    images remain read-only.

    Notes
    -----
    Stored ``mano_pose`` already contains the official non-flat pose mean,
    and ``mano_trans`` is the camera-space wrist position, so both decode
    directly through the repository wrist-centred MANO layer.
    """
    if mano_batch_size <= 0:
        raise ValueError(f"mano_batch_size must be positive, got {mano_batch_size}")
    source_path = Path(source_root)
    output_root = Path(annotation_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / PACKED_NAME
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
    rows = _RowRegistry()
    capture_names = sorted(
        entry.name
        for entry in source_path.iterdir()
        if entry.is_dir() and entry.name.startswith("m--")
    )
    if not capture_names:
        raise ValueError(f"No ReInterHand capture directories under {source_path}")
    total_rows = 0
    capture_frames: dict[str, tuple[list[str], list[int]]] = {}
    for capture_name in capture_names:
        capture_frames[capture_name] = _collect_capture_frames(
            source_path / capture_name
        )
        total_rows += len(capture_frames[capture_name][1]) * len(
            capture_frames[capture_name][0]
        )

    with atomic_replace_h5(output_path) as store:
        with tqdm(
            total=total_rows,
            desc="reinterhand",
            ascii=True,
            unit="image",
            disable=not sys.stderr.isatty(),
        ) as progress:
            for capture_name in capture_names:
                _write_capture(
                    source_path / capture_name,
                    capture_frames[capture_name],
                    store,
                    rows,
                    mano_layers,
                    mano_batch_size,
                    progress,
                )
        write_h5_tree(store, "metadata", rows.metadata(), object_policy="json")
        store.flush()

    _install_split_lists(output_root, rows.split_frame_names)
    return output_path


def _collect_capture_frames(capture_dir: Path) -> tuple[list[str], list[int]]:
    """Return sorted camera serials and the shared frame set of one capture."""
    images_root = capture_dir / IMAGE_SUBDIR
    camera_serials = sorted(
        entry.name for entry in images_root.iterdir() if entry.is_dir()
    )
    if not camera_serials:
        raise ValueError(f"No ReInterHand camera views under {images_root}")
    frame_sets = {
        serial: {
            int(entry.name[:-4])
            for entry in (images_root / serial).iterdir()
            if entry.name.endswith(".jpg")
        }
        for serial in camera_serials
    }
    reference_serial = camera_serials[0]
    reference_frames = frame_sets[reference_serial]
    if not reference_frames:
        raise ValueError(
            f"ReInterHand camera {reference_serial} has no JPG frames "
            f"under {images_root / reference_serial}"
        )
    for serial, frames in frame_sets.items():
        if frames != reference_frames:
            raise ValueError(
                f"ReInterHand camera {serial} frame set differs from "
                f"{reference_serial} under {images_root}"
            )
    return camera_serials, sorted(reference_frames)


def _read_frame_segments(capture_dir: Path, frames: list[int]) -> dict[int, str]:
    """Map official frame ids to their action segment from ``frame_list.txt``."""
    segments: dict[int, str] = {}
    for line in (
        (capture_dir / "frame_list.txt").read_text(encoding="utf-8").splitlines()
    ):
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(
                f"Malformed ReInterHand frame_list row {line!r} in {capture_dir}"
            )
        segment_name, frame_idx = parts[0], int(parts[1])
        previous = segments.get(frame_idx)
        if previous is not None and previous != segment_name:
            raise ValueError(
                f"Conflicting ReInterHand segment for frame {frame_idx} in "
                f"{capture_dir}: {previous!r} vs {segment_name!r}"
            )
        segments[frame_idx] = segment_name
    missing = [frame for frame in frames if frame not in segments]
    if missing:
        raise ValueError(
            f"ReInterHand frame {missing[0]} has no frame_list segment in "
            f"{capture_dir}"
        )
    return segments


def _convert_cameras(capture_dir: Path) -> dict[str, _Camera]:
    """Convert one capture calibration into repository camera records."""
    calibration = load_json(capture_dir / "Mugsy_cameras" / "cam_params.json")
    cameras: dict[str, _Camera] = {}
    for serial, params in calibration.items():
        focal = np.asarray(params["focal"], dtype=np.float32)
        principal = np.asarray(params["princpt"], dtype=np.float32)
        world_to_camera = np.asarray(params["R"], dtype=np.float32).reshape(3, 3)
        center_world_m = (
            -world_to_camera.T @ np.asarray(params["t"], dtype=np.float32) / 1000.0
        )
        if not (
            np.isfinite(focal).all()
            and np.isfinite(principal).all()
            and np.isfinite(world_to_camera).all()
            and np.isfinite(center_world_m).all()
        ):
            raise ValueError(
                f"Non-finite ReInterHand camera {capture_dir.name}/{serial}"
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
        cameras[str(serial)] = _Camera(
            intrinsics=intrinsics,
            world_to_camera=world_to_camera,
            center_world_m=np.asarray(center_world_m, dtype=np.float32),
            camera_to_world=camera_to_world,
        )
    return cameras


def _decode_world_hands(
    capture_dir: Path,
    frames: list[int],
    mano_layers: dict[str, RotVectorManolayer],
    batch_size: int,
) -> dict[tuple[int, str], _WorldHand]:
    """Decode both hands of every image moment in the capture-world frame.

    Left and right fits never share a decode batch because each side needs
    its own MANO layer weights.
    """
    params_dir = capture_dir / "mano_fits" / "params"
    source_by_side: dict[str, list[tuple[int, dict[str, Any]]]] = {
        "left": [],
        "right": [],
    }
    for frame in frames:
        for side in ("left", "right"):
            param_path = params_dir / f"{frame}_{side}.json"
            if not param_path.is_file():
                raise ValueError(f"Missing ReInterHand MANO fit: {param_path}")
            source_by_side[side].append((frame, load_json(param_path)))
    means = {
        "left": np.asarray(Mano_Rotvec_Mean_Left, dtype=np.float32),
        "right": np.asarray(Mano_Rotvec_Mean_Right, dtype=np.float32),
    }
    result: dict[tuple[int, str], _WorldHand] = {}
    with torch.inference_mode():
        for side, records in source_by_side.items():
            layer = mano_layers[side]
            for start in range(0, len(records), batch_size):
                chunk = records[start : start + batch_size]
                poses = np.asarray(
                    [entry["pose"] for _frame, entry in chunk], dtype=np.float32
                ).reshape(-1, 48)
                poses = poses + means[side][None]
                shapes = np.asarray(
                    [entry["shape"] for _frame, entry in chunk], dtype=np.float32
                ).reshape(-1, 10)
                translations = np.asarray(
                    [entry["trans"] for _frame, entry in chunk], dtype=np.float32
                ).reshape(-1, 3)
                if not (
                    np.isfinite(poses).all()
                    and np.isfinite(shapes).all()
                    and np.isfinite(translations).all()
                ):
                    raise ValueError(
                        f"Non-finite ReInterHand {side} MANO source in {capture_dir}"
                    )
                pose_tensor = torch.from_numpy(poses)
                joints = layer.forward_joints(
                    pose_tensor[:, :3],
                    pose_tensor[:, 3:].reshape(-1, 15, 3),
                    torch.from_numpy(shapes),
                    torch.from_numpy(translations),
                ).numpy()
                for chunk_idx, (frame, _entry) in enumerate(chunk):
                    result[(frame, side)] = _WorldHand(
                        pose=poses[chunk_idx].copy(),
                        shape=shapes[chunk_idx].copy(),
                        joints=np.asarray(joints[chunk_idx], dtype=np.float32),
                    )
    return result


def _convert_hand_to_camera(
    world_hand: _WorldHand, camera: _Camera, side: str
) -> ReInterHandHandGroundTruth:
    """Express one capture-world hand in one camera's OpenCV frame."""
    joints = (
        (world_hand.joints - camera.center_world_m) @ camera.world_to_camera.T
    ).astype(np.float32)
    if not np.isfinite(joints).all() or np.any(joints[:, 2] <= 0.0):
        raise ValueError(
            "ReInterHand generated MANO joints must have positive depth"
        )
    joint2d = project_camera_points(joints, camera.intrinsics)
    pose = world_hand.pose.copy()
    root_world = np.asarray(RotationCvt.rvc_2_rmt(pose[:3]), dtype=np.float32)
    pose[:3] = np.asarray(
        RotationCvt.rmt_2_rvc(camera.world_to_camera @ root_world), dtype=np.float32
    )
    return {
        "is_right": side == "right",
        "joint2d": joint2d,
        "joint3d": joints,
        "joint_valid": np.ones(len(joints), dtype=np.bool_),
        "mano_pose": pose,
        "mano_shape": world_hand.shape.copy(),
        "mano_trans": joints[0].copy(),
    }


def _camera_ground_truth(camera: _Camera) -> ReInterHandCameraGroundTruth:
    return {
        "intrinsics": camera.intrinsics,
        "camera_to_world": camera.camera_to_world,
    }


def _write_frame(
    packed_store: H5ReadWriteStore,
    frame_name: str,
    camera: _Camera,
    bbox: NDArray[np.float32],
    hand_left: ReInterHandHandGroundTruth,
    hand_right: ReInterHandHandGroundTruth,
) -> None:
    camera_truth = _camera_ground_truth(camera)
    packed_store.create_dataset(
        f"{frame_name}/camera",
        data=pack_reinterhand_camera_payload(
            camera_truth["intrinsics"], camera_truth["camera_to_world"]
        ),
        dtype=np.float32,
    )
    packed_store.create_dataset(f"{frame_name}/bbox", data=bbox, dtype=np.float32)
    packed_store.create_dataset(
        f"{frame_name}/hand_type_valid",
        data=np.asarray(True, dtype=np.bool_),
        dtype=np.bool_,
    )
    for name, hand in (("hand_left", hand_left), ("hand_right", hand_right)):
        packed_store.create_dataset(
            f"{frame_name}/{name}",
            data=pack_reinterhand_hand_payload(hand),
            dtype=np.float32,
        )


def _write_capture(
    capture_dir: Path,
    capture_views: tuple[list[str], list[int]],
    store: H5ReadWriteStore,
    rows: _RowRegistry,
    mano_layers: dict[str, RotVectorManolayer],
    mano_batch_size: int,
    progress: tqdm,
) -> None:
    """Convert and persist every frame of one capture in deterministic order."""
    camera_serials, frames = capture_views
    segments = _read_frame_segments(capture_dir, frames)
    cameras = _convert_cameras(capture_dir)
    missing_views = [serial for serial in camera_serials if serial not in cameras]
    if missing_views:
        raise ValueError(
            f"ReInterHand calibration misses camera {missing_views[0]} in "
            f"{capture_dir}"
        )
    world_hands = _decode_world_hands(
        capture_dir, frames, mano_layers, mano_batch_size
    )
    split = "test" if capture_dir.name in TEST_CAPTURE_NAMES else "train"
    for frame in frames:
        segment = segments[frame]
        sequence_name = f"{capture_dir.name}/{segment}"
        for serial in camera_serials:
            camera = cameras[serial]
            frame_name = (
                f"{capture_dir.name}/{IMAGE_SUBDIR}/{serial}/{frame:06d}.jpg"
            )
            hand_left = _convert_hand_to_camera(
                world_hands[(frame, "left")], camera, "left"
            )
            hand_right = _convert_hand_to_camera(
                world_hands[(frame, "right")], camera, "right"
            )
            bbox = _union_bbox(hand_left["joint2d"], hand_right["joint2d"])
            _write_frame(store, frame_name, camera, bbox, hand_left, hand_right)
            rows.append(
                split=split,
                frame_name=frame_name,
                sequence_name=sequence_name,
                view_name=serial,
                source_frame_idx=frame,
            )
            progress.update(1)


def _union_bbox(
    joint2d_left: NDArray[np.floating], joint2d_right: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Derive one ``xywh`` box covering both hands' projected joints."""
    points = np.concatenate(
        (np.asarray(joint2d_left), np.asarray(joint2d_right)), axis=0
    )
    min_xy = points.min(axis=0)
    max_xy = points.max(axis=0)
    return np.asarray(
        [min_xy[0], min_xy[1], max_xy[0] - min_xy[0], max_xy[1] - min_xy[1]],
        dtype=np.float32,
    )


def _install_split_lists(
    annotation_dir: Path, split_frame_names: dict[str, list[str]]
) -> None:
    split_dir = annotation_dir / "splits"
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
