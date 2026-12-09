"""Build split and sequence views over global HO3Dv3 annotation rows.

This module reads only HDF5 metadata and external split lists. It does not
open per-frame annotation groups or source images.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .._base.index import (
    _DatasetIndexBase,
    _IdentityMetadata,
    freeze_int64,
    group_multiview_cells,
    read_identity_metadata,
    split_annotation_indices,
    validated_selection,
)
from .dataset_reader_h5 import Ho3dv3AnnotationSplit

__all__ = ["Ho3dv3DatasetIndex"]


@dataclass(frozen=True, eq=False)
class Ho3dv3DatasetIndex(_DatasetIndexBase):
    """Describe one all-frame, official-split, or subset HO3Dv3 view.

    ``sample_idx`` addresses this view. ``annotation_indices[sample_idx]`` maps
    it to the stable global row consumed by a ground-truth reader.

    Parameters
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

    annotation_splits: tuple[Ho3dv3AnnotationSplit, ...]
    serial_names: tuple[str, ...]
    split: str | None

    _LABEL = "HO3Dv3"

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.annotation_splits) != len(self.annotation_indices):
            raise ValueError("annotation_splits must align with annotation_indices")
        expected_splits = tuple(_frame_owner(name) for name in self.frame_names)
        if self.annotation_splits != expected_splits:
            raise ValueError("annotation_splits must match frame-name owners")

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
            serial_names=metadata.view_names,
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
        annotation_indices, frame_names = split_annotation_indices(
            metadata.frame_names, split_path, cls._LABEL, metadata.annotation_h5_path
        )
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=annotation_indices,
            frame_indexmap=metadata.frame_indexmap[annotation_indices],
            frame_names=frame_names,
            annotation_splits=tuple(
                metadata.annotation_splits[int(idx)] for idx in annotation_indices
            ),
            sequence_names=metadata.sequence_names,
            serial_names=metadata.view_names,
            split=split,
        )

    def select(
        self, sample_indices: Sequence[int] | NDArray[np.integer]
    ) -> Ho3dv3DatasetIndex:
        """Create a local subset while preserving global annotation identities."""
        selected = validated_selection(sample_indices, len(self))
        return replace(
            self,
            **self._selected_fields(selected),
            annotation_splits=tuple(
                self.annotation_splits[int(idx)] for idx in selected
            ),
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
                parts[-2] = freeze_int64(
                    np.concatenate((parts[-2], parts[-1])), shape=(-1,)
                )
                parts.pop()
            subdivided.extend(freeze_int64(part, shape=(-1,)) for part in parts)
        return tuple(subdivided)

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return one local ``(T, V)`` matrix per sequence.

        Different sequences may have different values of ``V``. Within one
        sequence, every temporal row must have the same physical view set.
        """
        frame_groups = group_multiview_cells(self.frame_indexmap, self._LABEL)
        sequence_groups: dict[int, dict[tuple[int, int], dict[int, int]]] = {}
        for key, cells in frame_groups.items():
            sequence_groups.setdefault(key[0], {})[key] = cells

        matrices = []
        for seq_idx in sorted(sequence_groups):
            frames = sequence_groups[seq_idx]
            view_order = _require_sequence_view_order(frames, seq_idx)
            rows = [
                [frames[key][view_idx] for view_idx in view_order]
                for key in sorted(frames)
            ]
            matrices.append(freeze_int64(np.asarray(rows, dtype=np.int64)))
        return tuple(matrices)


@dataclass(frozen=True)
class _GlobalMetadata(_IdentityMetadata):
    annotation_splits: tuple[Ho3dv3AnnotationSplit, ...]


def _read_global_metadata(annotation_h5_path: Path) -> _GlobalMetadata:
    identity = read_identity_metadata(annotation_h5_path, "serial_names", "HO3Dv3")
    return _GlobalMetadata(
        annotation_h5_path=identity.annotation_h5_path,
        frame_indexmap=identity.frame_indexmap,
        frame_names=identity.frame_names,
        sequence_names=identity.sequence_names,
        view_names=identity.view_names,
        annotation_splits=tuple(_frame_owner(name) for name in identity.frame_names),
    )


def _require_sequence_view_order(
    frame_groups: dict[tuple[int, int], dict[int, int]], seq_idx: int
) -> tuple[int, ...]:
    view_orders = {tuple(sorted(view_cells)) for view_cells in frame_groups.values()}
    if len(view_orders) != 1:
        raise ValueError(
            "HO3Dv3 multiview grouping requires a rectangular view set within "
            f"seq_idx={seq_idx}, got {sorted(view_orders)}"
        )
    return next(iter(view_orders))


def _frame_owner(frame_name: str) -> Ho3dv3AnnotationSplit:
    owner = frame_name.split("/", 1)[0]
    if owner == "train" or owner == "evaluation":
        return owner
    raise ValueError(f"Unknown HO3Dv3 frame owner in {frame_name!r}")
