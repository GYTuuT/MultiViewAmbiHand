"""Optional sample- and sequence-wise occlusion evaluation."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from common.utils import compute_points_acceleration_error

from .geometry import AlignedData
from .metrics import ACCEL_FPS

__all__ = [
    "OCCLUSION_RANGES",
    "SampleOcclusion",
    "SequenceOcclusion",
    "compute_sample_occlusion_metrics",
    "compute_sequence_occlusion_metrics",
    "load_sequence_occlusion",
]

OCCLUSION_RANGES: tuple[tuple[float, float, str], ...] = (
    (0.00, 0.25, "0~25%"),
    (0.25, 0.50, "25~50%"),
    (0.50, 0.75, "50~75%"),
    (0.75, 1.00, "75~100%"),
)


@dataclass(frozen=True)
class SampleOcclusion:
    """Carry per-sample joint visibility annotations."""

    joint_visibility: NDArray[np.bool_]


@dataclass(frozen=True)
class SequenceOcclusion:
    """Carry externally assembled sequence-occlusion subsets."""

    subsets: dict[str, Any]


def load_sequence_occlusion(
    path: Path, *, verbose: bool = True
) -> SequenceOcclusion:
    """Load explicit sequence-wise occlusion subsets from a pickle file."""
    path = Path(path)
    if verbose:
        print(f"Loading occlusion subset data from {path}...")
    with path.open("rb") as file:
        return SequenceOcclusion(pickle.load(file))


def compute_sample_occlusion_metrics(
    aligned: AlignedData, valid: NDArray[np.bool_], annotations: SampleOcclusion
) -> dict[str, float]:
    """Compute position errors grouped by per-sample joint occlusion ratio."""
    visibility = np.asarray(annotations.joint_visibility, dtype=np.bool_)
    if visibility.ndim != 2:
        visibility = visibility.reshape(visibility.shape[0], -1)
    occlusion_ratio = (~visibility).sum(axis=-1) / float(visibility.shape[-1])
    occlusion_ratio[~np.asarray(valid, dtype=np.bool_)] = -1.0
    errors = {
        "RA-MPJPE": np.linalg.norm(aligned.ra_j3d - aligned.gt_j3d, axis=-1).mean(
            -1
        ),
        "PA-MPJPE": np.linalg.norm(aligned.pa_j3d - aligned.gt_j3d, axis=-1).mean(
            -1
        ),
        "RA-MPVPE": np.linalg.norm(aligned.ra_v3d - aligned.gt_v3d, axis=-1).mean(
            -1
        ),
        "PA-MPVPE": np.linalg.norm(aligned.pa_v3d - aligned.gt_v3d, axis=-1).mean(
            -1
        ),
    }
    metrics: dict[str, float] = {}
    for lower, upper, label in OCCLUSION_RANGES:
        mask = (occlusion_ratio >= lower) & (occlusion_ratio < upper)
        for name, values in errors.items():
            metrics[f"{name}-Occ-{label}"] = (
                float(values[mask].mean()) if np.any(mask) else float("nan")
            )
    return metrics


def compute_sequence_occlusion_metrics(
    aligned: AlignedData,
    sequence_indices: tuple[NDArray[np.int64], ...],
    valid: NDArray[np.bool_],
    annotations: SequenceOcclusion,
) -> dict[str, float]:
    """Compute metrics for explicit sequence-occlusion subsets."""
    levels = annotations.subsets["occlusion_levels"]
    num_sequences = len(sequence_indices)
    sequence_errors = {
        "RA-MPJPE": np.zeros(num_sequences, dtype=np.float32),
        "PA-MPJPE": np.zeros(num_sequences, dtype=np.float32),
        "RA-MPVPE": np.zeros(num_sequences, dtype=np.float32),
        "PA-MPVPE": np.zeros(num_sequences, dtype=np.float32),
    }
    sources = {
        "RA-MPJPE": (aligned.ra_j3d, aligned.gt_j3d),
        "PA-MPJPE": (aligned.pa_j3d, aligned.gt_j3d),
        "RA-MPVPE": (aligned.ra_v3d, aligned.gt_v3d),
        "PA-MPVPE": (aligned.pa_v3d, aligned.gt_v3d),
    }
    valid = np.asarray(valid, dtype=np.bool_)
    for sequence_index, indices in enumerate(sequence_indices):
        mask = valid[indices]
        if not np.any(mask):
            continue
        for name, (prediction, target) in sources.items():
            values = np.linalg.norm(
                prediction[indices][mask] - target[indices][mask], axis=-1
            ).mean(axis=-1)
            sequence_errors[name][sequence_index] = float(values.mean())

    metrics: dict[str, float] = {}
    for level_name, level_data in levels.items():
        selected = np.asarray(level_data.get("sequence_indices", []), dtype=np.int64)
        if selected.size and (selected.min() < 0 or selected.max() >= num_sequences):
            raise ValueError(
                f"Invalid sequence indices for occlusion level {level_name!r}"
            )
        has_values = np.zeros(selected.shape, dtype=np.bool_)
        for values in sequence_errors.values():
            has_values |= values[selected] > 0
        selected = selected[has_values]
        for name, values in sequence_errors.items():
            key = f"{name}-Seq-Occlusion-{level_name}"
            metrics[key] = (
                float(values[selected].mean()) if selected.size else float("nan")
            )
        accel_key = f"Accel-Seq-Occlusion-{level_name}"
        if selected.size:
            indices = [sequence_indices[index] for index in selected]
            metrics[accel_key] = compute_points_acceleration_error(
                [aligned.ra_j3d[index] for index in indices],
                [aligned.gt_j3d[index] for index in indices],
                [valid[index] for index in indices],
                fps=ACCEL_FPS,
                align_root=False,
            )
        else:
            metrics[accel_key] = float("nan")
    return metrics
