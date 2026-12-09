"""Build ARCTIC GroundTruth from official sequences and migrate AmbiHand banks.

Run from the repository root after adjusting CONFIG. Image frame f reads raw
annotation f - ioi_offset. Custom pickles use that raw annotation index and
supply only the independent AmbiHand visibility and finger-pose banks.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, os.getcwd())

import numpy as np
import torch
import trimesh
from tqdm import tqdm

from common.kinematics import RotVectorManolayer
from common.kinematics.mano import Mano_Rotvec_Mean_Left, Mano_Rotvec_Mean_Right
from common.utils.geometry import RotationCvt
from common.utils.io import atomic_replace_h5, write_h5_tree
from data.Arctic.dataset_reader_h5 import (
    pack_arctic_ambihand_payload,
    pack_arctic_camera_payload,
    pack_arctic_hand_payload,
    pack_arctic_obj_payload,
)
from data.Arctic.image_geometry import (
    ego_pinhole_intrinsics,
    project_distorted_points,
)
from ProjectPathManager import PROJECT_PATH_MANAGER

CONFIG: dict[str, Any] = {
    "data_dir": PROJECT_PATH_MANAGER.arctic.root,
    "output_dir": PROJECT_PATH_MANAGER.arctic.annotation_dir,
    "split_dir": PROJECT_PATH_MANAGER.arctic.annotation_dir / "splits",
    "protocols": ("p1", "p2"),
    "splits": ("train", "val"),
    "overwrite": True,
    "max_physical_frames_per_split": None,
    "batch_size": 32,
}


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Settings for the executable conversion; a limit retains all P1 views."""

    data_dir: Path
    output_dir: Path
    split_dir: Path
    protocols: tuple[str, ...]
    splits: tuple[str, ...]
    overwrite: bool
    max_physical_frames_per_split: int | None
    batch_size: int = 32

    @classmethod
    def from_mapping(cls, config: dict[str, Any]) -> H5AnnotationBuildConfig:
        data_dir = Path(config["data_dir"])
        output_dir = Path(config.get("output_dir", data_dir / "H5Annotation"))
        limit = config.get("max_physical_frames_per_split")
        return cls(
            data_dir=data_dir,
            output_dir=output_dir,
            split_dir=Path(config.get("split_dir", output_dir / "splits")),
            protocols=tuple(config["protocols"]),
            splits=tuple(config["splits"]),
            overwrite=bool(config["overwrite"]),
            max_physical_frames_per_split=None if limit is None else int(limit),
            batch_size=int(config.get("batch_size", 32)),
        )


def main() -> None:
    build_h5_annotations(H5AnnotationBuildConfig.from_mapping(CONFIG))


def build_h5_annotations(config: H5AnnotationBuildConfig) -> list[Path]:
    """Write official GT and re-keyed AmbiHand payloads in packed format.

    Only the current sequence's raw arrays and a small geometry batch are held
    in memory. Selected H5 files are atomically replaced before split lists.
    The full build still needs custom_annotations for the derived banks.
    """
    if config.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    limit = config.max_physical_frames_per_split
    if limit is not None and limit <= 0:
        raise ValueError("max_physical_frames_per_split must be positive")
    paths = [config.output_dir / "Arctic_GroundTruth_packed.h5"]
    if not config.overwrite:
        for path in paths + [
            config.split_dir / protocol / f"{split}.txt"
            for protocol in config.protocols
            for split in config.splits
        ]:
            if path.exists():
                raise FileExistsError(path)

    selections, split_names = _select_source_frames(
        config.data_dir, config.protocols, config.splits, limit
    )
    with (config.data_dir / "meta/misc.json").open(encoding="utf-8") as file:
        misc = json.load(file)
    object_ids, object_models = _load_object_models(config.data_dir)
    object_indices = {name: i for i, name in enumerate(object_ids)}
    sequence_names = list(selections)
    frame_names: list[str] = []
    index_rows: list[tuple[int, int, int]] = []
    for sequence_idx, (sequence_name, frame_views) in enumerate(selections.items()):
        for image_frame, views in sorted(frame_views.items()):
            for view in sorted(views):
                frame_names.append(_frame_name(sequence_name, view, image_frame))
                index_rows.append((sequence_idx, view, image_frame))
    if not frame_names:
        raise ValueError("ARCTIC source selection produced no global frames")
    metadata = {
        "frame_names": np.asarray(frame_names, dtype=object),
        "frame_indexmap": np.asarray(index_rows, dtype=np.int64),
        "sequence_names": np.asarray(sequence_names, dtype=object),
        "view_names": np.asarray([str(i) for i in range(9)], dtype=object),
        "object_ids": np.asarray(object_ids, dtype=object),
        "object_models": object_models,
    }
    del frame_names, index_rows
    layers = {
        side: RotVectorManolayer(
            str(PROJECT_PATH_MANAGER.mano_model_dir),
            side,
            set_root_as_origin=False,
            fix_left_shapedirs=False,
            finger_tips_mode="smplx",
        )
        for side in ("left", "right")
    }
    validity: list[tuple[bool, bool]] = []
    source_intrinsics: list[np.ndarray] = []
    distortions: list[np.ndarray] = []
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, torch.inference_mode():
        store = stack.enter_context(atomic_replace_h5(paths[0]))
        progress = stack.enter_context(
            tqdm(
                total=len(metadata["frame_names"]),
                desc="arctic-official-h5",
                unit="frame",
                ascii=True,
            )
        )
        write_h5_tree(store, "metadata", metadata, object_policy="json")
        del metadata
        for sequence_name, frame_views in selections.items():
            subject, sequence = sequence_name.split("/")
            raw_root = config.data_dir / "raw_seqs" / subject
            mano = np.load(
                raw_root / f"{sequence}.mano.npy", allow_pickle=True
            ).item()
            ego = np.load(
                raw_root / f"{sequence}.egocam.dist.npy", allow_pickle=True
            ).item()
            objects = np.load(raw_root / f"{sequence}.object.npy")
            source_k = np.asarray(ego["intrinsics"], dtype=np.float32).copy()
            source_k[:2] *= 0.3
            distortion = np.asarray(ego["dist8"], dtype=np.float32)
            target_k = ego_pinhole_intrinsics(source_k, distortion)
            source_intrinsics.append(source_k)
            distortions.append(distortion)
            subject_meta = misc[subject]
            offset = int(subject_meta["ioi_offset"])
            object_id = sequence.split("_")[0]
            model = object_models[object_id]
            image_frames = sorted(frame_views)
            for start in range(0, len(image_frames), config.batch_size):
                image_batch = image_frames[start : start + config.batch_size]
                raw_indices = np.asarray(image_batch, dtype=np.int64) - offset
                hands = _world_hands(mano, raw_indices, layers)
                object_transforms, object_vertices = _world_object(
                    objects[raw_indices], model
                )
                for batch_idx, (image_frame, raw_idx) in enumerate(
                    zip(image_batch, raw_indices, strict=True)
                ):
                    for view in sorted(frame_views[image_frame]):
                        world_to_camera = _world_to_camera(
                            subject_meta, ego, int(raw_idx), view
                        )
                        payload, hand_valid = _frame_payload(
                            hands,
                            batch_idx,
                            object_transforms[batch_idx],
                            object_vertices[batch_idx],
                            object_indices[object_id],
                            world_to_camera,
                            subject_meta,
                            view,
                            source_k,
                            target_k,
                            distortion,
                        )
                        source_path = (
                            config.data_dir
                            / "custom_annotations"
                            / sequence_name
                            / str(view)
                            / f"{raw_idx:05d}.pkl"
                        )
                        ambihand = _read_ambihand(source_path, payload)
                        frame_name = _frame_name(sequence_name, view, image_frame)
                        _write_packed_frame(store, frame_name, payload, ambihand)
                        validity.append(hand_valid)
                        progress.update()
        store.create_dataset(
            "metadata/frame_hand_valid", data=np.asarray(validity, dtype=np.bool_)
        )
        write_h5_tree(
            store,
            "metadata/egocam_calibration",
            {
                "source_intrinsics": np.asarray(source_intrinsics, dtype=np.float32),
                "distortion": np.asarray(distortions, dtype=np.float32),
            },
        )
    _write_split_files(config.split_dir, split_names)
    return paths


def _frame_name(sequence_name: str, view: int, image_frame: int) -> str:
    return f"cropped_images/{sequence_name}/{view}/{image_frame:05d}.jpg"


def _select_source_frames(
    data_dir: Path,
    protocols: tuple[str, ...],
    splits: tuple[str, ...],
    limit: int | None,
) -> tuple[dict[str, dict[int, set[int]]], dict[tuple[str, str], list[str]]]:
    """Apply the official split image range before converting to raw indices."""
    selections: dict[str, dict[int, set[int]]] = {}
    split_names: dict[tuple[str, str], list[str]] = {}
    lengths: dict[str, int] = {}
    for protocol in protocols:
        if protocol not in {"p1", "p2"}:
            raise ValueError(f"Unknown ARCTIC protocol: {protocol!r}")
        with (data_dir / "splits_json" / f"protocol_{protocol}.json").open(
            encoding="utf-8"
        ) as file:
            spec = json.load(file)
        views = range(1, 9) if protocol == "p1" else (0,)
        for split in splits:
            if split not in {"train", "val"}:
                raise ValueError(f"Unknown ARCTIC split: {split!r}")
            members: list[str] = []
            count = 0
            for sequence_name in spec[split]:
                if limit is not None and count >= limit:
                    break
                if sequence_name not in lengths:
                    path = data_dir / "raw_seqs" / f"{sequence_name}.object.npy"
                    # The official numeric object array supplies N without loading
                    # aggregated protocol dictionaries or mapping external storage.
                    with path.open("rb") as file:
                        version = np.lib.format.read_magic(file)
                        header = (
                            np.lib.format.read_array_header_1_0
                            if version == (1, 0)
                            else np.lib.format.read_array_header_2_0
                        )
                        shape, _, _ = header(file)
                    lengths[sequence_name] = shape[0]
                frames = range(10, lengths[sequence_name] - 10)
                if limit is not None:
                    frames = frames[: limit - count]
                selected = selections.setdefault(sequence_name, {})
                for image_frame in frames:
                    selected.setdefault(image_frame, set()).update(views)
                    members.extend(
                        _frame_name(sequence_name, view, image_frame)
                        for view in views
                    )
                count += len(frames)
            split_names[(protocol, split)] = members
    return selections, split_names


def _load_object_models(
    data_dir: Path,
) -> tuple[list[str], dict[str, dict[str, np.ndarray]]]:
    root = data_dir / "meta/object_vtemplates"
    object_ids = sorted(path.name for path in root.iterdir() if path.is_dir())
    models = {}
    for object_id in object_ids:
        mesh = trimesh.load_mesh(root / object_id / "mesh.obj", process=False)
        with (root / object_id / "parts.json").open(encoding="utf-8") as file:
            parts = np.asarray(json.load(file))
        models[object_id] = {
            "verts": np.asarray(mesh.vertices, dtype=np.float32) / 1000,
            "faces": np.asarray(mesh.faces, dtype=np.int32),
            "is_top": parts == 0,
        }
    return object_ids, models


def _world_hands(
    mano: dict[str, Any],
    raw_indices: np.ndarray,
    layers: dict[str, RotVectorManolayer],
) -> dict[str, dict[str, np.ndarray]]:
    result = {}
    for side, mean in (
        ("left", Mano_Rotvec_Mean_Left),
        ("right", Mano_Rotvec_Mean_Right),
    ):
        raw = mano[side]
        pose = np.concatenate(
            (raw["rot"][raw_indices], raw["pose"][raw_indices]), axis=1
        ).astype(np.float32)
        pose += np.asarray(mean, dtype=np.float32)
        shape = np.asarray(raw["shape"], dtype=np.float32)
        poses = torch.from_numpy(pose).reshape(-1, 16, 3)
        joints = (
            layers[side]
            .forward_joints(
                poses[:, :1],
                poses[:, 1:],
                torch.from_numpy(shape)[None].expand(len(raw_indices), -1),
                torch.as_tensor(raw["trans"][raw_indices], dtype=torch.float32),
            )
            .numpy()
        )
        result[side] = {"pose": pose, "shape": shape, "joints": joints}
    return result


def _rotation(vectors: np.ndarray) -> np.ndarray:
    return np.asarray(
        RotationCvt.rvc_2_rmt(np.asarray(vectors, dtype=np.float32)),
        dtype=np.float32,
    )


def _world_object(
    raw: np.ndarray, model: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    count = len(raw)
    bottom = np.broadcast_to(np.eye(4, dtype=np.float32), (count, 4, 4)).copy()
    bottom[:, :3, :3] = _rotation(raw[:, 1:4])
    bottom[:, :3, 3] = raw[:, 4:7] / 1000
    articulation = np.broadcast_to(np.eye(4, dtype=np.float32), (count, 4, 4)).copy()
    angles = np.zeros((count, 3), dtype=np.float32)
    angles[:, 2] = -raw[:, 0]
    articulation[:, :3, :3] = _rotation(angles)
    transforms = np.stack((bottom @ articulation, bottom), axis=1)
    vertices = np.empty((count, len(model["verts"]), 3), dtype=np.float32)
    for part, mask in enumerate((model["is_top"], ~model["is_top"])):
        vertices[:, mask] = (
            model["verts"][mask] @ transforms[:, part, :3, :3].transpose(0, 2, 1)
            + transforms[:, part, None, :3, 3]
        )
    return transforms, vertices


def _world_to_camera(
    meta: dict[str, Any], ego: dict[str, Any], index: int, view: int
) -> np.ndarray:
    if view:
        return np.asarray(meta["world2cam"][view - 1], dtype=np.float32)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = ego["R_k_cam_np"][index]
    transform[:3, 3] = np.asarray(ego["T_k_cam_np"][index]).reshape(3)
    return transform


def _project(points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    projected = points @ intrinsics.T
    return (projected[..., :2] / projected[..., 2:]).astype(np.float32)


def _inside(points: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    return ((points >= bounds[:2]) & (points <= bounds[2:])).all(axis=-1)


def _frame_payload(
    hands: dict[str, dict[str, np.ndarray]],
    batch_idx: int,
    object_world_transforms: np.ndarray,
    object_world_vertices: np.ndarray,
    object_index: int,
    world_to_camera: np.ndarray,
    meta: dict[str, Any],
    view: int,
    ego_source_k: np.ndarray,
    ego_target_k: np.ndarray,
    distortion: np.ndarray,
) -> tuple[dict[str, Any], tuple[bool, bool]]:
    rotation, translation = world_to_camera[:3, :3], world_to_camera[:3, 3]
    object_camera = object_world_vertices @ rotation.T + translation
    if view:
        source_k = np.asarray(meta["intris_mat"][view - 1], dtype=np.float32)
        object_2d = _project(object_camera, source_k)
        low, high = object_2d.min(axis=0), object_2d.max(axis=0)
        center = (low + high) * 0.5
        dimension = max(float((high - low).max()) * 1.7, 600.0)
        width, height = meta["image_size"][view]
        bounds = np.concatenate(
            (
                np.maximum(center - dimension / 2, 1),
                np.minimum(center + dimension / 2, [width, height]),
            )
        )
        affine = np.eye(3, dtype=np.float32)
        affine[:2, :2] *= 1000 / (1.5 * dimension)
        affine[:2, 2] = (-(center - 0.75 * dimension)) * 1000 / (1.5 * dimension)
        target_k = affine @ source_k
    else:
        # Official validity is measured in the distorted full-size sensor.
        source_k = ego_source_k.copy()
        source_k[:2] /= 0.3
        object_2d = project_distorted_points(object_camera, source_k, distortion)
        bounds = np.asarray([1, 1, 2800, 2000])
        target_k = ego_target_k
    object_valid = bool(_inside(object_2d.mean(axis=0), bounds))
    payload: dict[str, Any] = {
        "camera": {
            "intrinsics": target_k,
            "camera_to_world": np.linalg.inv(world_to_camera).astype(np.float32),
        },
        "obj": {
            "object_index": np.int32(object_index),
            "transforms": world_to_camera @ object_world_transforms,
        },
    }
    validity = []
    for side in ("left", "right"):
        hand = hands[side]
        joints = hand["joints"][batch_idx] @ rotation.T + translation
        pose = hand["pose"][batch_idx].copy()
        pose[:3] = RotationCvt.rmt_2_rvc(rotation @ _rotation(pose[:3]))
        source_2d = (
            _project(joints, source_k)
            if view
            else project_distorted_points(joints, source_k, distortion)
        )
        inside = _inside(source_2d, bounds)
        validity.append(bool(object_valid and inside[0] and inside.sum() >= 3))
        payload[f"hand_{side}"] = {
            "is_right": np.bool_(side == "right"),
            "joint2d": _project(joints, target_k),
            "joint3d": joints.astype(np.float32),
            "mano_pose": pose,
            "mano_shape": hand["shape"],
            "mano_trans": joints[0].copy(),
        }
    return payload, (validity[0], validity[1])


def _read_ambihand(path: Path, official: dict[str, Any]) -> dict[str, Any]:
    """Read derived labels only after confirming their geometric time anchor."""
    with path.open("rb") as file:
        annotation = pickle.load(file)
    payload = {}
    for side, suffix in (("left", "l"), ("right", "r")):
        hand = official[f"hand_{side}"]
        old_pose = np.asarray(
            annotation[f"mano_pose_{suffix}"], dtype=np.float32
        ).reshape(16, 3)
        new_pose = hand["mano_pose"].reshape(16, 3)
        if not (
            np.allclose(_rotation(old_pose), _rotation(new_pose), atol=2e-5, rtol=0)
            and np.allclose(
                annotation[f"j3d_{suffix}"], hand["joint3d"], atol=2e-5, rtol=0
            )
            and np.allclose(
                annotation[f"mano_shape_{suffix}"],
                hand["mano_shape"],
                atol=2e-5,
                rtol=0,
            )
        ):
            raise ValueError(
                f"AmbiHand geometry does not match official annotation: {path} ({side})"
            )
        payload[f"hand_{side}"] = {
            "jvis": np.asarray(annotation[f"jvis_{suffix}"])[1:].reshape(5, 4),
            "amb_finger_pose": {
                f"finger_{i}": np.asarray(bank, dtype=np.float32).reshape(-1, 3, 3)
                for i, bank in enumerate(annotation[f"multi_finger_pose_{suffix}"])
            },
        }
    return payload


def _write_packed_frame(
    store: Any,
    frame_name: str,
    frame_payload: dict[str, Any],
    ambihand_payload: dict[str, Any],
) -> None:
    store.create_dataset(
        f"{frame_name}/camera",
        data=pack_arctic_camera_payload(frame_payload["camera"]),
        dtype=np.float32,
    )
    for hand_name in ("hand_left", "hand_right"):
        store.create_dataset(
            f"{frame_name}/{hand_name}",
            data=pack_arctic_hand_payload(frame_payload[hand_name]),
            dtype=np.float32,
        )
        store.create_dataset(
            f"fromAmbiHand/{frame_name}/{hand_name}/annotations",
            data=pack_arctic_ambihand_payload(ambihand_payload[hand_name]),
            dtype=np.float32,
        )
    store.create_dataset(
        f"{frame_name}/obj",
        data=pack_arctic_obj_payload(frame_payload["obj"]),
        dtype=np.float32,
    )


def _write_split_files(
    split_dir: Path, split_frame_names: dict[tuple[str, str], list[str]]
) -> None:
    for (protocol, split), frame_names in split_frame_names.items():
        protocol_dir = split_dir / protocol
        protocol_dir.mkdir(parents=True, exist_ok=True)
        split_path = protocol_dir / f"{split}.txt"
        temporary_path = split_path.with_suffix(".txt.tmp")
        temporary_path.write_text("\n".join(frame_names) + "\n", encoding="utf-8")
        temporary_path.replace(split_path)


if __name__ == "__main__":
    main()
