"""Build split and sequence views over global HO3Dv3 annotation rows.

This module reads only HDF5 metadata and external split lists. It does not open
per-frame annotation groups or source images.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from common.utils.io import H5ReadOnlyStore, open_h5_readonly

from .dataset_reader_h5 import Ho3dv3AnnotationSplit

__all__ = ["Ho3dv3DatasetIndex"]


@dataclass(frozen=True, eq=False)
class Ho3dv3DatasetIndex:
    """Describe one all-frame, official-split, or subset HO3Dv3 view.

    ``sample_idx`` addresses this view. ``annotation_indices[sample_idx]`` maps
    it to the stable global row consumed by a ground-truth reader.

    Attributes
    ----------
    annotation_h5_path : pathlib.Path
        GroundTruth HDF5 whose metadata defines this view.
    annotation_indices : numpy.ndarray
        Local-to-global row mapping. Shape: (N,). Dtype: int64.
    frame_indexmap : numpy.ndarray
        Selected global ``(seq_idx, view_idx, frame_idx)`` rows. Shape: (N, 3).
    annotation_splits : tuple[str, ...]
        Owner of each local frame, derived from its global frame key.
    split : str | None
        External split name, or ``None`` for an all-frame view.
    """

    annotation_h5_path: Path
    annotation_indices: NDArray[np.int64]
    frame_indexmap: NDArray[np.int64]
    frame_names: tuple[str, ...]
    annotation_splits: tuple[Ho3dv3AnnotationSplit, ...]
    sequence_names: tuple[str, ...]
    serial_names: tuple[str, ...]
    split: str | None

    def __post_init__(self) -> None:
        annotation_indices = _freeze_int64(self.annotation_indices, shape=(-1,))
        frame_indexmap = _freeze_int64(self.frame_indexmap, shape=(-1, 3))
        if len(annotation_indices) == 0:
            raise ValueError("HO3Dv3 index views must contain at least one frame")
        if len(annotation_indices) != len(frame_indexmap):
            raise ValueError(
                "annotation_indices and frame_indexmap must have equal length"
            )
        if len(self.frame_names) != len(annotation_indices):
            raise ValueError("frame_names must align with annotation_indices")
        if len(self.annotation_splits) != len(annotation_indices):
            raise ValueError("annotation_splits must align with annotation_indices")
        if len(np.unique(annotation_indices)) != len(annotation_indices):
            raise ValueError("HO3Dv3 index views must not repeat annotation rows")
        expected_splits = tuple(_frame_owner(name) for name in self.frame_names)
        if self.annotation_splits != expected_splits:
            raise ValueError("annotation_splits must match frame-name owners")

        object.__setattr__(self, "annotation_h5_path", Path(self.annotation_h5_path))
        object.__setattr__(self, "annotation_indices", annotation_indices)
        object.__setattr__(self, "frame_indexmap", frame_indexmap)

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> Ho3dv3DatasetIndex:
        """Build the all-frame metadata view for one GroundTruth HDF5."""
        metadata = _read_global_metadata(Path(annotation_h5_path))
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=np.arange(len(metadata.frame_names), dtype=np.int64),
            frame_indexmap=metadata.frame_indexmap,
            frame_names=metadata.frame_names,
            annotation_splits=metadata.annotation_splits,
            sequence_names=metadata.sequence_names,
            serial_names=metadata.serial_names,
            split=None,
        )

    @classmethod
    def from_split(
        cls, annotation_h5_path: str | Path, split_path: str | Path, *, split: str
    ) -> Ho3dv3DatasetIndex:
        """Build a split-local view using an external frame-name list."""
        if not split:
            raise ValueError("split must be non-empty")
        metadata = _read_global_metadata(Path(annotation_h5_path))
        split_file = Path(split_path)
        split_frame_names = _read_split_frame_names(split_file)
        if len(set(split_frame_names)) != len(split_frame_names):
            raise ValueError(
                f"Split file contains duplicate frame names: {split_file}"
            )

        frame_name_to_index = {
            frame_name: annotation_idx
            for annotation_idx, frame_name in enumerate(metadata.frame_names)
        }
        missing_names = [
            frame_name
            for frame_name in split_frame_names
            if frame_name not in frame_name_to_index
        ]
        if missing_names:
            raise ValueError(
                f"Split frame {missing_names[0]!r} is absent from "
                f"{metadata.annotation_h5_path}"
            )

        annotation_indices = np.asarray(
            [frame_name_to_index[frame_name] for frame_name in split_frame_names],
            dtype=np.int64,
        )
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=annotation_indices,
            frame_indexmap=metadata.frame_indexmap[annotation_indices],
            frame_names=tuple(split_frame_names),
            annotation_splits=tuple(
                metadata.annotation_splits[int(idx)] for idx in annotation_indices
            ),
            sequence_names=metadata.sequence_names,
            serial_names=metadata.serial_names,
            split=split,
        )

    def __len__(self) -> int:
        """Return the number of local samples in this view."""
        return len(self.annotation_indices)

    def annotation_index(self, sample_idx: int) -> int:
        """Map one local sample index to its global HDF5 row."""
        if sample_idx < 0 or sample_idx >= len(self):
            raise IndexError(
                f"sample_idx {sample_idx} out of range [0, {len(self)})"
            )
        return int(self.annotation_indices[sample_idx])

    def select(
        self, sample_indices: Sequence[int] | NDArray[np.integer]
    ) -> Ho3dv3DatasetIndex:
        """Create a local subset while preserving global annotation identities."""
        selected = np.asarray(sample_indices, dtype=np.int64)
        if selected.ndim != 1:
            raise ValueError(
                f"sample_indices must be one-dimensional, got {selected.shape}"
            )
        if len(selected) == 0:
            raise ValueError("sample_indices must not be empty")
        if selected.min() < 0 or selected.max() >= len(self):
            raise IndexError(
                f"sample_indices must be in [0, {len(self)}), got range "
                f"[{int(selected.min())}, {int(selected.max())}]"
            )
        if len(np.unique(selected)) != len(selected):
            raise ValueError("sample_indices must not contain duplicates")
        return Ho3dv3DatasetIndex(
            annotation_h5_path=self.annotation_h5_path,
            annotation_indices=self.annotation_indices[selected],
            frame_indexmap=self.frame_indexmap[selected],
            frame_names=tuple(self.frame_names[int(idx)] for idx in selected),
            annotation_splits=tuple(
                self.annotation_splits[int(idx)] for idx in selected
            ),
            sequence_names=self.sequence_names,
            serial_names=self.serial_names,
            split=self.split,
        )

    @property
    def sequence_view_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Group local samples by sequence and view in temporal order."""
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for sample_idx, (seq_idx, view_idx, frame_idx) in enumerate(
            self.frame_indexmap
        ):
            groups.setdefault((int(seq_idx), int(view_idx)), []).append(
                (int(frame_idx), sample_idx)
            )
        return tuple(
            _freeze_int64(
                np.asarray(
                    [sample_idx for _frame_idx, sample_idx in sorted(groups[key])],
                    dtype=np.int64,
                ),
                shape=(-1,),
            )
            for key in sorted(groups)
        )

    def sequence_sample_indices(
        self, max_frames_per_sequence: int | None = None
    ) -> tuple[NDArray[np.int64], ...]:
        """Return sequence-view groups, optionally subdividing long groups.

        A short final part is merged into its predecessor when it contains fewer
        than half of ``max_frames_per_sequence`` samples.
        """
        groups = self.sequence_view_sample_indices
        if max_frames_per_sequence is None:
            return groups
        if max_frames_per_sequence <= 0:
            raise ValueError(
                "max_frames_per_sequence must be positive, got "
                f"{max_frames_per_sequence}"
            )

        subdivided: list[NDArray[np.int64]] = []
        minimum_length = max_frames_per_sequence // 2
        for group in groups:
            parts = [
                group[start : start + max_frames_per_sequence]
                for start in range(0, len(group), max_frames_per_sequence)
            ]
            if len(parts) > 1 and len(parts[-1]) < minimum_length:
                parts[-2] = _freeze_int64(
                    np.concatenate((parts[-2], parts[-1])), shape=(-1,)
                )
                parts.pop()
            subdivided.extend(_freeze_int64(part, shape=(-1,)) for part in parts)
        return tuple(subdivided)

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return one local ``(T, V)`` matrix per sequence.

        Different sequences may have different values of ``V``. Within one
        sequence, every temporal row must have the same physical view set.
        """
        frame_groups = _group_multiview_cells(self.frame_indexmap)
        sequence_groups: dict[int, dict[tuple[int, int], dict[int, int]]] = {}
        for key, cells in frame_groups.items():
            sequence_groups.setdefault(key[0], {})[key] = cells

        matrices = []
        for seq_idx in sorted(sequence_groups):
            frames = sequence_groups[seq_idx]
            view_order = _require_shared_view_order(frames, seq_idx)
            rows = [
                [frames[key][view_idx] for view_idx in view_order]
                for key in sorted(frames)
            ]
            matrices.append(_freeze_int64(np.asarray(rows, dtype=np.int64)))
        return tuple(matrices)


@dataclass(frozen=True)
class _GlobalMetadata:
    annotation_h5_path: Path
    frame_indexmap: NDArray[np.int64]
    frame_names: tuple[str, ...]
    annotation_splits: tuple[Ho3dv3AnnotationSplit, ...]
    sequence_names: tuple[str, ...]
    serial_names: tuple[str, ...]


def _read_global_metadata(annotation_h5_path: Path) -> _GlobalMetadata:
    if not annotation_h5_path.is_file():
        raise FileNotFoundError(
            f"Missing HO3Dv3 GroundTruth HDF5: {annotation_h5_path}"
        )
    with open_h5_readonly(annotation_h5_path) as store:
        raw_frame_indexmap = np.asarray(store.read("metadata/frame_indexmap"))
        frame_names = _read_string_table(store, "metadata/frame_names")
        sequence_names = _read_string_table(store, "metadata/sequence_names")
        serial_names = _read_string_table(store, "metadata/serial_names")

    if (
        raw_frame_indexmap.ndim != 2
        or raw_frame_indexmap.shape[0] == 0
        or raw_frame_indexmap.shape[1] != 3
    ):
        raise ValueError(
            "metadata/frame_indexmap must have shape (N, 3), got "
            f"{raw_frame_indexmap.shape}"
        )
    if not np.issubdtype(raw_frame_indexmap.dtype, np.integer):
        raise ValueError("metadata/frame_indexmap must use an integer dtype")
    frame_indexmap = np.asarray(raw_frame_indexmap, dtype=np.int64)
    if len(frame_indexmap) != len(frame_names):
        raise ValueError(
            "metadata/frame_indexmap and metadata/frame_names must align"
        )
    if len(set(frame_names)) != len(frame_names):
        raise ValueError("metadata/frame_names must be unique")
    if np.any(frame_indexmap < 0):
        raise ValueError("metadata/frame_indexmap must contain non-negative indices")
    if int(frame_indexmap[:, 0].max()) >= len(sequence_names):
        raise ValueError("frame_indexmap seq_idx exceeds sequence_names")
    if int(frame_indexmap[:, 1].max()) >= len(serial_names):
        raise ValueError("frame_indexmap view_idx exceeds serial_names")

    return _GlobalMetadata(
        annotation_h5_path=annotation_h5_path,
        frame_indexmap=_freeze_int64(frame_indexmap, shape=(-1, 3)),
        frame_names=frame_names,
        annotation_splits=tuple(_frame_owner(name) for name in frame_names),
        sequence_names=sequence_names,
        serial_names=serial_names,
    )


def _read_split_frame_names(split_path: Path) -> list[str]:
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing HO3Dv3 split frame list: {split_path}")
    frame_names = [
        line.strip()
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not frame_names:
        raise ValueError(f"HO3Dv3 split frame list is empty: {split_path}")
    return frame_names


def _read_string_table(store: H5ReadOnlyStore, path: str) -> tuple[str, ...]:
    values = np.asarray(store.read(path, asstr=True))
    if values.ndim != 1 or values.shape[0] == 0:
        raise ValueError(f"{path} must be a non-empty one-dimensional string table")
    result = tuple(_as_str(value) for value in values.tolist())
    if any(not value for value in result):
        raise ValueError(f"{path} must not contain empty strings")
    return result


def _group_multiview_cells(
    frame_indexmap: NDArray[np.int64],
) -> dict[tuple[int, int], dict[int, int]]:
    frame_groups: dict[tuple[int, int], dict[int, int]] = {}
    for sample_idx, (seq_idx, view_idx, frame_idx) in enumerate(frame_indexmap):
        key = (int(seq_idx), int(frame_idx))
        view_cells = frame_groups.setdefault(key, {})
        view_idx_int = int(view_idx)
        if view_idx_int in view_cells:
            raise ValueError(
                "Duplicate HO3Dv3 multiview cell for "
                f"seq_idx={key[0]}, frame_idx={key[1]}, view_idx={view_idx_int}"
            )
        view_cells[view_idx_int] = sample_idx
    return frame_groups


def _require_shared_view_order(
    frame_groups: dict[tuple[int, int], dict[int, int]], seq_idx: int
) -> tuple[int, ...]:
    view_orders = {tuple(sorted(view_cells)) for view_cells in frame_groups.values()}
    if len(view_orders) != 1:
        raise ValueError(
            "HO3Dv3 multiview grouping requires a rectangular view set within "
            f"seq_idx={seq_idx}, got {sorted(view_orders)}"
        )
    return next(iter(view_orders))


def _freeze_int64(
    value: NDArray[np.integer], *, shape: tuple[int, ...] | None = None
) -> NDArray[np.int64]:
    array = np.asarray(value, dtype=np.int64)
    if shape is not None:
        array = array.reshape(shape)
    array = array.copy()
    array.setflags(write=False)
    return array


def _frame_owner(frame_name: str) -> Ho3dv3AnnotationSplit:
    owner = frame_name.split("/", 1)[0]
    if owner == "train" or owner == "evaluation":
        return owner
    raise ValueError(f"Unknown HO3Dv3 frame owner in {frame_name!r}")


def _as_str(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)
