"""Ground-truth contracts and collection shared by dataset evaluators."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from common.kinematics import RotMatrixManolayer

__all__ = [
    "GroundTruthData",
    "collect_frame_mano_ground_truth",
    "collect_mano_ground_truth",
]


@dataclass(frozen=True)
class GroundTruthData:
    """Carry dataset-aligned hand geometry and evaluation masks.

    All geometry is stored in metres before alignment. Sequence indices refer
    to rows in the arrays and may be omitted for static-only evaluation.
    """

    joints_3d: NDArray[np.float32]
    vertices_3d: NDArray[np.float32]
    valid: NDArray[np.bool_]
    is_right: NDArray[np.bool_]
    sequence_indices: tuple[NDArray[np.int64], ...] | None = None


def collect_mano_ground_truth(
    dataset: Dataset[Any],
    *,
    cache_path: Path | None,
    left_mano: RotMatrixManolayer,
    right_mano: RotMatrixManolayer,
    batch_size: int = 128,
    num_workers: int = 6,
    verbose: bool = True,
) -> tuple[GroundTruthData, NDArray[np.bool_]]:
    """Collect MANO-derived geometry and joint visibility from a frame dataset.

    Existing cache files are loaded directly. Changes to dataset membership or
    the MANO geometry convention require explicitly rebuilding the cache.
    Passing ``None`` collects an uncached view.
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
    if cache_path is not None and cache_path.exists():
        if verbose:
            print(f"Loading ground truth data from {cache_path}...")
        with cache_path.open("rb") as file:
            cached = pickle.load(file)
        return _restore_ground_truth(cached)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    collections: dict[str, list[NDArray[Any]]] = {
        "J3d": [],
        "V3d": [],
        "Jvis": [],
        "is_right": [],
        "valid": [],
    }
    for batch in tqdm(
        loader, desc="Collecting Ground Truth", ascii=True, disable=not verbose
    ):
        is_right = batch["is_right"].bool()
        is_left = ~is_right
        vertices = torch.zeros(
            (batch["joint3d"].shape[0], 778, 3), dtype=torch.float32
        )
        joints = torch.zeros((batch["joint3d"].shape[0], 21, 3), dtype=torch.float32)
        if is_left.any():
            vertices[is_left], joints[is_left] = left_mano(
                batch["root_rmt"][is_left],
                batch["hand_rmt"][is_left],
                batch["hand_shape"][is_left],
            )
        if is_right.any():
            vertices[is_right], joints[is_right] = right_mano(
                batch["root_rmt"][is_right],
                batch["hand_rmt"][is_right],
                batch["hand_shape"][is_right],
            )
        # Collect owned arrays: retaining views of worker-received tensors
        # pins their shared-memory file descriptors.
        collections["J3d"].append(joints.numpy().copy())
        collections["V3d"].append(vertices.numpy().copy())
        collections["Jvis"].append(
            batch["joint_vis"].numpy().reshape(len(joints), -1).copy()
        )
        collections["is_right"].append(is_right.numpy().copy())
        collections["valid"].append(batch["hand_supervision_valid"].numpy().copy())

    sequence_indices = tuple(
        np.asarray(indices, dtype=np.int64)
        for indices in dataset.sequence_frame_indices()  # type: ignore[attr-defined]
    )
    cached: dict[str, Any] = {
        key: np.concatenate(values, axis=0).astype(np.float32)
        for key, values in collections.items()
    }
    cached["seq_indices"] = list(sequence_indices)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if verbose:
            print(f"Saving ground truth data to {cache_path}...")
        with cache_path.open("wb") as file:
            pickle.dump(cached, file)
    return _restore_ground_truth(cached)


def collect_frame_mano_ground_truth(
    dataset: Dataset[dict[str, torch.Tensor]],
    *,
    left_mano: RotMatrixManolayer,
    right_mano: RotMatrixManolayer,
    cache_path: Path | None = None,
    batch_size: int = 128,
    num_workers: int = 6,
    verbose: bool = True,
) -> GroundTruthData:
    """Collect MANO-derived joints and vertices from a frame dataset.

    Dataset-specific evaluators use this path when source annotations provide
    camera-space joints and MANO parameters but no labelled joint visibility.
    Both joints and vertices are decoded from GT parameters with the evaluation
    layers. The native wrist supplies only a shared camera-space translation.
    Existing geometry caches must be explicitly rebuilt after convention changes.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Native-side frame dataset returning ``joint3d``, MANO rotation matrices,
        shape, handedness, and hand validity in its deterministic evaluation
        order.
    left_mano, right_mano : common.kinematics.RotMatrixManolayer
        Native-side manopth layers used to decode GT joints and vertices.
    cache_path : pathlib.Path or None, default=None
        Optional cache file. An existing file is loaded directly without
        iterating ``dataset``; otherwise the collected arrays are written there.
        The frame-variant cache stores only joints, vertices, handedness, and
        validity because these datasets carry no visibility or sequence
        contract.
    batch_size : int, default=128
        Number of frames decoded per collection batch.
    num_workers : int, default=6
        DataLoader workers used for GT collection.
    verbose : bool, default=True
        Whether to show collection progress.

    Returns
    -------
    GroundTruthData
        MANO joints and vertices translated to the native wrist, in metres.
        Sequence indices are omitted because callers select their own protocol.
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
    if cache_path is not None and cache_path.exists():
        if verbose:
            print(f"Loading ground truth data from {cache_path}...")
        with cache_path.open("rb") as file:
            cached = pickle.load(file)
        return GroundTruthData(
            joints_3d=np.asarray(cached["J3d"], dtype=np.float32),
            vertices_3d=np.asarray(cached["V3d"], dtype=np.float32),
            valid=np.asarray(cached["valid"], dtype=np.bool_),
            is_right=np.asarray(cached["is_right"], dtype=np.bool_),
        )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    collections: dict[str, list[NDArray[Any]]] = {
        "J3d": [],
        "V3d": [],
        "is_right": [],
        "valid": [],
    }
    for batch in tqdm(
        loader, desc="Collecting Ground Truth", ascii=True, disable=not verbose
    ):
        target_joints = batch["joint3d"].float()
        is_right = batch["is_right"].bool()
        is_left = ~is_right
        decoded_vertices = target_joints.new_zeros((len(target_joints), 778, 3))
        decoded_joints = target_joints.new_zeros((len(target_joints), 21, 3))
        if is_left.any():
            decoded_vertices[is_left], decoded_joints[is_left] = left_mano(
                batch["root_rmt"][is_left],
                batch["hand_rmt"][is_left],
                batch["hand_shape"][is_left],
            )
        if is_right.any():
            decoded_vertices[is_right], decoded_joints[is_right] = right_mano(
                batch["root_rmt"][is_right],
                batch["hand_rmt"][is_right],
                batch["hand_shape"][is_right],
            )
        root_offset = target_joints[:, :1] - decoded_joints[:, :1]
        # Collect owned arrays: retaining views of worker-received tensors
        # pins their shared-memory file descriptors.
        collections["J3d"].append((decoded_joints + root_offset).numpy().copy())
        collections["V3d"].append((decoded_vertices + root_offset).numpy().copy())
        collections["is_right"].append(is_right.numpy().copy())
        collections["valid"].append(batch["hand_supervision_valid"].numpy().copy())

    ground_truth = GroundTruthData(
        joints_3d=np.concatenate(collections["J3d"]).astype(np.float32),
        vertices_3d=np.concatenate(collections["V3d"]).astype(np.float32),
        valid=np.concatenate(collections["valid"]).astype(np.bool_),
        is_right=np.concatenate(collections["is_right"]).astype(np.bool_),
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if verbose:
            print(f"Saving ground truth data to {cache_path}...")
        cached = {
            "J3d": ground_truth.joints_3d,
            "V3d": ground_truth.vertices_3d,
            "is_right": ground_truth.is_right,
            "valid": ground_truth.valid,
        }
        with cache_path.open("wb") as file:
            pickle.dump(cached, file)
    return ground_truth


def _restore_ground_truth(
    cached: dict[str, Any],
) -> tuple[GroundTruthData, NDArray[np.bool_]]:
    sequence_indices = tuple(
        np.asarray(indices, dtype=np.int64) for indices in cached["seq_indices"]
    )
    ground_truth = GroundTruthData(
        joints_3d=np.asarray(cached["J3d"], dtype=np.float32),
        vertices_3d=np.asarray(cached["V3d"], dtype=np.float32),
        valid=np.asarray(cached["valid"], dtype=np.bool_),
        is_right=np.asarray(cached["is_right"], dtype=np.bool_),
        sequence_indices=sequence_indices,
    )
    return ground_truth, np.asarray(cached["Jvis"], dtype=np.bool_)
