"""Build per-stream HOT3D train_aria bimanual GroundTruth HDF5 files."""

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
    ManoPcaLayer,
    RotVectorManolayer,
)
from common.utils.geometry import RotationCvt
from common.utils.io import H5ReadWriteStore, atomic_replace_h5, write_h5_tree
from common.utils.io.cross_filesystem import load_json
from data.HOT3D.dataset_reader_h5 import (
    HOT3DCameraGroundTruth,
    HOT3DCropCameraGroundTruth,
    HOT3DHandGroundTruth,
    pack_hot3d_camera_payload,
    pack_hot3d_hand_payload,
)
from data.HOT3D.frame_ops import fisheye624_project_points
from ProjectPathManager import PROJECT_PATH_MANAGER

SPLITS = ("train",)
PACKED_NAME = "HOT3D_GroundTruth_packed.h5"
CLIP_SUBDIR = "train_aria"
HAND_SHAPES_NAME = "__hand_shapes.json__"


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Direct-entry settings for one complete HOT3D conversion run.

    Attributes
    ----------
    source_root : pathlib.Path
        HOT3D dataset root containing ``train_aria`` clip directories.
    annotation_dir : pathlib.Path
        Destination root for the packed HDF5 and external split lists.
    mano_model_dir : pathlib.Path
        Directory containing left and right MANO pickle assets.
    mano_batch_size : int
        Number of source hand annotations decoded together on CPU.
    """

    source_root: Path
    annotation_dir: Path
    mano_model_dir: Path
    mano_batch_size: int = 2048


@dataclass(frozen=True)
class _WorldHand:
    pose: NDArray[np.float32]
    shape: NDArray[np.float32]
    joints: NDArray[np.float32]


@dataclass(frozen=True)
class _StreamCamera:
    projection_params: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]
    t_device_from_camera: NDArray[np.float32]
    world_to_camera: NDArray[np.float32]
    image_width: int
    image_height: int


@dataclass
class _RowRegistry:
    frame_names: list[str] = field(default_factory=list)
    frame_indexmap: list[tuple[int, int, int]] = field(default_factory=list)
    hand_availability: list[tuple[bool, bool]] = field(default_factory=list)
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
        hand_availability: tuple[bool, bool],
    ) -> None:
        """Append one global stream identity while preserving first-seen tables."""
        if frame_name in self._frame_name_set:
            raise ValueError(f"Duplicate HOT3D frame key: {frame_name}")
        sequence_idx = self._sequence_indices.setdefault(
            sequence_name, len(self._sequence_indices)
        )
        view_idx = self._view_indices.setdefault(view_name, len(self._view_indices))
        cell = sequence_idx, view_idx, source_frame_idx
        if cell in self._multiview_cells:
            raise ValueError(
                "Duplicate HOT3D multiview cell for "
                f"sequence={sequence_name}, view={view_name}, "
                f"frame={source_frame_idx}"
            )
        self._frame_name_set.add(frame_name)
        self._multiview_cells.add(cell)
        self.frame_names.append(frame_name)
        self.frame_indexmap.append(cell)
        self.hand_availability.append(hand_availability)
        self.split_frame_names[split].append(frame_name)

    def metadata(self) -> dict[str, Any]:
        """Return typed row-aligned metadata for HDF5 persistence."""
        return {
            "frame_indexmap": np.asarray(self.frame_indexmap, dtype=np.int64),
            "frame_names": np.asarray(self.frame_names, dtype=object),
            "sequence_names": np.asarray(list(self._sequence_indices), dtype=object),
            "view_names": np.asarray(list(self._view_indices), dtype=object),
            "hand_availability": np.asarray(self.hand_availability, dtype=np.bool_),
        }


def main() -> None:
    """Build all configured HOT3D GroundTruth artifacts."""
    paths = PROJECT_PATH_MANAGER.hot3d
    config = H5AnnotationBuildConfig(
        source_root=paths.root,
        annotation_dir=paths.annotation_dir,
        mano_model_dir=PROJECT_PATH_MANAGER.mano_model_dir,
    )
    build_hot3d_ground_truth(
        config.source_root,
        config.annotation_dir,
        config.mano_model_dir,
        config.mano_batch_size,
    )


def build_hot3d_ground_truth(
    source_root: str | Path,
    annotation_dir: str | Path,
    mano_model_dir: str | Path,
    mano_batch_size: int = 2048,
) -> Path:
    """Convert full HOT3D train_aria annotations into one packed per-frame artifact.

    Stream-image membership comes from the per-frame annotation JSONs; the
    source JPG files stay untouched and unread during conversion. Repository
    MANO forward kinematics with the official pose mean is the sole 3D-joint
    authority; every row projects those generated camera-space joints through
    the stream's physical FISHEYE624 model. All clips belong to the external
    train split, which is the only installed list.

    Parameters
    ----------
    source_root : str or pathlib.Path
        HOT3D dataset root containing ``train_aria``.
    annotation_dir : str or pathlib.Path
        Output root for fixed HDF5 names and ``splits``.
    mano_model_dir : str or pathlib.Path
        Directory containing ``MANO_LEFT.pkl`` and ``MANO_RIGHT.pkl``.
    mano_batch_size : int, default=2048
        Positive CPU decoding batch size. It affects throughput, not row
        order.

    Returns
    -------
    pathlib.Path
        Packed target path.

    Side Effects
    ------------
    Atomically replaces each HDF5 after a clean conversion, then atomically
    installs the external train split list. Source clips and images remain
    read-only.

    Notes
    -----
    Stored ``mano_pose`` already contains the official non-flat pose mean and
    is expressed in the physical stream camera frame, and ``mano_trans`` is
    that camera's wrist position, so both decode directly through the
    repository wrist-centred MANO layer. Per-hand ``crop_*`` payloads carry
    the official GT-conditioned virtual pinhole crop cameras; rows may lack
    them, which ``metadata/hand_availability`` records.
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
            finger_tips_mode="smplx",
        ).eval()
        for side in ("left", "right")
    }
    pca_layer = ManoPcaLayer(str(mano_model_dir))
    rows = _RowRegistry()
    clips_root = source_path / CLIP_SUBDIR
    clip_names = sorted(
        entry.name
        for entry in clips_root.iterdir()
        if entry.is_dir() and entry.name.startswith("clip-")
    )
    if not clip_names:
        raise ValueError(f"No HOT3D clip directories under {clips_root}")
    total_rows = 0
    clip_layouts: dict[str, tuple[list[str], list[int]]] = {}
    for clip_name in clip_names:
        clip_layouts[clip_name] = _collect_clip_streams(clips_root / clip_name)
        total_rows += len(clip_layouts[clip_name][1]) * len(
            clip_layouts[clip_name][0]
        )

    with atomic_replace_h5(output_path) as store:
        with tqdm(
            total=total_rows,
            desc="hot3d",
            ascii=True,
            unit="image",
            disable=not sys.stderr.isatty(),
        ) as progress:
            for clip_name in clip_names:
                _write_clip(
                    clips_root / clip_name,
                    clip_layouts[clip_name],
                    store,
                    rows,
                    mano_layers,
                    pca_layer,
                    mano_batch_size,
                    progress,
                )
        write_h5_tree(store, "metadata", rows.metadata(), object_policy="json")
        store.flush()

    _install_split_lists(output_root, rows.split_frame_names)
    return output_path


def _collect_clip_frames(clip_dir: Path) -> list[int]:
    """Return the sorted annotation frame set of one clip."""
    frames = sorted(
        int(entry.name.split(".")[0])
        for entry in clip_dir.iterdir()
        if entry.name.endswith(".hands.json")
    )
    if not frames:
        raise ValueError(f"No HOT3D hand annotations under {clip_dir}")
    return frames


def _collect_clip_streams(clip_dir: Path) -> tuple[list[str], list[int]]:
    """Return sorted stream labels and the clip frame set with set checks."""
    frames = _collect_clip_frames(clip_dir)
    reference_streams = _stream_labels(clip_dir, frames[0])
    for frame in frames:
        if _stream_labels(clip_dir, frame) != reference_streams:
            raise ValueError(
                f"HOT3D stream set differs at frame {frame} of {clip_dir}"
            )
    return reference_streams, frames


def _stream_labels(clip_dir: Path, frame: int) -> list[str]:
    cameras = load_json(clip_dir / f"{frame:06d}.cameras.json")
    return sorted(str(label) for label in cameras)


def _quaternion_wxyz_to_matrix(quaternion_wxyz: list[float]) -> NDArray[np.float64]:
    """Convert one wxyz quaternion into a column-vector rotation matrix."""
    w, x, y, z = (float(value) for value in quaternion_wxyz)
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _pose_to_matrix(pose: dict[str, Any]) -> NDArray[np.float64]:
    rotation = _quaternion_wxyz_to_matrix(pose["quaternion_wxyz"])
    translation = np.asarray(pose["translation_xyz"], dtype=np.float64)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def _read_frame_cameras(clip_dir: Path, frame: int) -> dict[str, _StreamCamera]:
    """Convert one frame's physical stream calibrations."""
    cameras = load_json(clip_dir / f"{frame:06d}.cameras.json")
    result: dict[str, _StreamCamera] = {}
    for label, entry in cameras.items():
        calibration = entry["calibration"]
        params = np.asarray(
            calibration["projection_params"], dtype=np.float32
        ).reshape(15)
        camera_to_world = _pose_to_matrix(entry["T_world_from_camera"])
        t_device_from_camera = _pose_to_matrix(calibration["T_device_from_camera"])
        if not (
            np.isfinite(params).all()
            and np.isfinite(camera_to_world).all()
            and np.isfinite(t_device_from_camera).all()
        ):
            raise ValueError(
                f"Non-finite HOT3D calibration in {clip_dir.name}/"
                f"{frame:06d}/{label}"
            )
        result[str(label)] = _StreamCamera(
            projection_params=params,
            camera_to_world=np.asarray(camera_to_world, dtype=np.float32),
            t_device_from_camera=np.asarray(t_device_from_camera, dtype=np.float32),
            world_to_camera=np.asarray(camera_to_world[:3, :3].T, dtype=np.float32),
            image_width=int(calibration["image_width"]),
            image_height=int(calibration["image_height"]),
        )
    return result


def _read_hand_shapes(clip_dir: Path) -> NDArray[np.float32]:
    shapes = load_json(clip_dir / HAND_SHAPES_NAME)
    betas = np.asarray(shapes["mano"], dtype=np.float32).reshape(10)
    if not np.isfinite(betas).all():
        raise ValueError(f"Non-finite HOT3D hand shapes in {clip_dir.name}")
    return betas


def _decode_world_hands(
    clip_dir: Path,
    frames: list[int],
    mano_layers: dict[str, RotVectorManolayer],
    pca_layer: ManoPcaLayer,
    batch_size: int,
) -> dict[tuple[int, str], _WorldHand]:
    """Decode both hands of every clip frame in the Aria device-world frame.

    Official HOT3D stores 15 PCA finger coefficients plus a separate wrist
    transform; the official pose mean is not part of the source values and is
    added here, matching the smplx ``use_pca`` decoding the annotations were
    fitted against. Left and right hands never share a decode batch because
    each side needs its own MANO layer weights.
    """
    means = {
        "left": np.asarray(Mano_Rotvec_Mean_Left, dtype=np.float32),
        "right": np.asarray(Mano_Rotvec_Mean_Right, dtype=np.float32),
    }
    pca_mats = {
        "left": pca_layer.l_pca_mat.numpy(),
        "right": pca_layer.r_pca_mat.numpy(),
    }
    source_by_side: dict[str, list[tuple[int, dict[str, Any]]]] = {
        "left": [],
        "right": [],
    }
    for frame in frames:
        hands = load_json(clip_dir / f"{frame:06d}.hands.json")
        for side in ("left", "right"):
            if side not in hands or hands[side] is None:
                raise ValueError(
                    f"Missing HOT3D {side}-hand annotation at {clip_dir.name}/"
                    f"{frame:06d}"
                )
            source_by_side[side].append((frame, hands[side]["mano_pose"]))

    result: dict[tuple[int, str], _WorldHand] = {}
    clip_betas = _read_hand_shapes(clip_dir)
    with torch.inference_mode():
        for side, records in source_by_side.items():
            layer = mano_layers[side]
            for start in range(0, len(records), batch_size):
                chunk = records[start : start + batch_size]
                thetas = np.asarray(
                    [entry["thetas"] for _frame, entry in chunk], dtype=np.float32
                ).reshape(-1, 15)
                wrist = np.asarray(
                    [entry["wrist_xform"] for _frame, entry in chunk],
                    dtype=np.float32,
                ).reshape(-1, 6)
                # PCA expansion adds the official finger pose mean; the wrist
                # translation passes straight into FK (the MANO root keeps its
                # native template offset).
                finger45 = thetas @ pca_mats[side][:15] + means[side][3:]
                poses = np.concatenate(
                    (wrist[:, :3], finger45.astype(np.float32)), axis=1
                )
                shapes = np.repeat(clip_betas[None], len(chunk), axis=0)
                translations = np.ascontiguousarray(wrist[:, 3:])
                if not (
                    np.isfinite(poses).all()
                    and np.isfinite(shapes).all()
                    and np.isfinite(translations).all()
                ):
                    raise ValueError(
                        f"Non-finite HOT3D {side}-hand source in {clip_dir.name}"
                    )
                joints = layer.forward_joints(
                    torch.from_numpy(poses[:, :3]),
                    torch.from_numpy(poses[:, 3:].reshape(-1, 15, 3)),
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
    world_hand: _WorldHand,
    camera: _StreamCamera,
    side: str,
    crop_pose: dict[str, Any] | None,
) -> HOT3DHandGroundTruth:
    """Express one world hand in one stream's physical camera frame."""
    world_to_camera = np.asarray(camera.world_to_camera, dtype=np.float64)
    source_to_world = np.asarray(camera.camera_to_world[:3, :3], dtype=np.float64)
    t_world = np.asarray(camera.camera_to_world[:3, 3], dtype=np.float64)
    joints = np.asarray(
        (np.asarray(world_hand.joints, dtype=np.float64) - t_world[None, :])
        @ source_to_world,
        dtype=np.float32,
    )
    if not np.isfinite(joints).all():
        raise ValueError("HOT3D generated MANO joints must be finite")
    joint2d = fisheye624_project_points(joints, camera.projection_params)
    pose = world_hand.pose.copy()
    root_world = np.asarray(RotationCvt.rvc_2_rmt(pose[:3]), dtype=np.float64)
    pose[:3] = np.asarray(
        RotationCvt.rmt_2_rvc(world_to_camera @ root_world), dtype=np.float32
    )
    if crop_pose is not None:
        crop_camera: HOT3DCropCameraGroundTruth = {
            "camera_to_world": np.asarray(
                _pose_to_matrix(crop_pose["T_world_from_crop_camera"]),
                dtype=np.float32,
            ),
            "fov": float(crop_pose["crop_camera_fov"]),
        }
        crop_valid = True
    else:
        crop_camera = {
            "camera_to_world": np.zeros((4, 4), dtype=np.float32),
            "fov": 0.0,
        }
        crop_valid = False
    return {
        "is_right": side == "right",
        "joint2d": joint2d,
        "joint3d": joints,
        "joint_valid": np.ones(len(joints), dtype=np.bool_),
        "mano_pose": pose,
        "mano_shape": world_hand.shape.copy(),
        "mano_trans": joints[0].copy(),
        "crop_valid": crop_valid,
        "crop_camera": crop_camera,
    }


def _camera_ground_truth(camera: _StreamCamera) -> HOT3DCameraGroundTruth:
    return {
        "projection_params": camera.projection_params,
        "camera_to_world": camera.camera_to_world,
        "t_device_from_camera": camera.t_device_from_camera,
        "image_width": camera.image_width,
        "image_height": camera.image_height,
    }


def _write_frame(
    packed_store: H5ReadWriteStore,
    frame_name: str,
    camera: _StreamCamera,
    bbox: NDArray[np.float32],
    hand_left: HOT3DHandGroundTruth,
    hand_right: HOT3DHandGroundTruth,
) -> None:
    camera_truth = _camera_ground_truth(camera)
    packed_store.create_dataset(
        f"{frame_name}/camera",
        data=pack_hot3d_camera_payload(camera_truth),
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
            data=pack_hot3d_hand_payload(hand),
            dtype=np.float32,
        )


def _write_clip(
    clip_dir: Path,
    clip_layout: tuple[list[str], list[int]],
    store: H5ReadWriteStore,
    rows: _RowRegistry,
    mano_layers: dict[str, RotVectorManolayer],
    pca_layer: ManoPcaLayer,
    mano_batch_size: int,
    progress: tqdm,
) -> None:
    """Convert and persist every frame of one clip in deterministic order."""
    streams, frames = clip_layout
    world_hands = _decode_world_hands(
        clip_dir, frames, mano_layers, pca_layer, mano_batch_size
    )
    for frame in frames:
        cameras = _read_frame_cameras(clip_dir, frame)
        hand_crops = load_json(clip_dir / f"{frame:06d}.hand_crops.json")
        for stream in streams:
            camera = cameras[stream]
            frame_name = (
                f"{CLIP_SUBDIR}/{clip_dir.name}/{frame:06d}.image_{stream}.jpg"
            )
            hands: dict[str, HOT3DHandGroundTruth] = {}
            for side in ("left", "right"):
                crop_pose = hand_crops.get(side, {}).get(stream)
                hands[side] = _convert_hand_to_camera(
                    world_hands[(frame, side)], camera, side, crop_pose
                )
            bbox = _union_bbox(hands["left"]["joint2d"], hands["right"]["joint2d"])
            _write_frame(
                store, frame_name, camera, bbox, hands["left"], hands["right"]
            )
            rows.append(
                split="train",
                frame_name=frame_name,
                sequence_name=clip_dir.name,
                view_name=stream,
                source_frame_idx=frame,
                hand_availability=(
                    bool("left" in hand_crops and stream in hand_crops["left"]),
                    bool("right" in hand_crops and stream in hand_crops["right"]),
                ),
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
