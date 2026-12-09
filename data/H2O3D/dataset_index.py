"""Build split and sequence views over global H2O3D annotation rows.

This module reads only HDF5 metadata and external split lists. It does not
open per-frame annotation groups or source images.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from common.utils.io import open_h5_readonly

from .._base.index import (
    _DatasetIndexBase,
    _IdentityMetadata,
    freeze_int64,
    group_multiview_cells,
    read_identity_metadata,
    read_string_table,
    split_annotation_indices,
    validated_selection,
)
from .dataset_reader_h5 import H2O3DAnnotationSplit

__all__ = ["H2O3DDatasetIndex"]


@dataclass(frozen=True, eq=False)
class H2O3DDatasetIndex(_DatasetIndexBase):
    """Describe one all-frame, official-split, or subset H2O3D view.

    ``sample_idx`` addresses this view. ``annotation_indices[sample_idx]`` maps
    it to the stable global row consumed by a ground-truth reader. H2O3D
    physical moments may carry 5, 4, or 1 official views, so multiview access
    is expressed through variable-length groups and per-segment matrices
    instead of one fixed-width matrix.

    Parameters
    ----------
    annotation_h5_path : pathlib.Path
        GroundTruth HDF5 whose metadata defines this view.
    annotation_indices : numpy.ndarray
        Local-to-global row mapping. Shape: (N,). Dtype: int64.
    frame_indexmap : numpy.ndarray
        Selected global ``(seq_idx, view_idx, physical_frame_idx)`` rows.
        Shape: (N, 3).
    frame_names : tuple[str, ...]
        Frame keys of the selected global rows.
    annotation_splits : tuple[str, ...]
        Owner of each local frame, derived from its global frame key.
    sequence_names : tuple[str, ...]
        Sorted physical sequence names.
    view_names : tuple[str, ...]
        The five physical camera labels ``"cam0"`` .. ``"cam4"``.
    split : str or None
        External split name, or ``None`` for an all-frame view.
    """

    annotation_splits: tuple[H2O3DAnnotationSplit, ...]
    view_names: tuple[str, ...]
    split: str | None

    _LABEL = "H2O3D"

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.annotation_splits) != len(self.annotation_indices):
            raise ValueError("annotation_splits must align with annotation_indices")
        expected_splits = tuple(_frame_owner(name) for name in self.frame_names)
        if self.annotation_splits != expected_splits:
            raise ValueError("annotation_splits must match frame-name owners")

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> H2O3DDatasetIndex:
        """Build the all-frame metadata view for one GroundTruth HDF5."""
        metadata = _read_global_metadata(Path(annotation_h5_path))
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=np.arange(len(metadata.frame_names), dtype=np.int64),
            frame_indexmap=metadata.frame_indexmap,
            frame_names=metadata.frame_names,
            annotation_splits=metadata.annotation_splits,
            sequence_names=metadata.sequence_names,
            view_names=metadata.view_names,
            split=None,
        )

    @classmethod
    def from_split(
        cls, annotation_h5_path: str | Path, split_path: str | Path, *, split: str
    ) -> H2O3DDatasetIndex:
        """Build a split-local view using an external frame-name list.

        The local order follows the external list, which reproduces the
        official split order rather than the global row order.
        """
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
            view_names=metadata.view_names,
            split=split,
        )

    def select(
        self, sample_indices: Sequence[int] | NDArray[np.integer]
    ) -> H2O3DDatasetIndex:
        """Create a local subset while preserving global annotation identities."""
        selected = validated_selection(sample_indices, len(self))
        return replace(
            self,
            **self._selected_fields(selected),
            annotation_splits=tuple(
                self.annotation_splits[int(idx)] for idx in selected
            ),
        )

    @property
    def multiview_sample_groups(self) -> tuple[NDArray[np.int64], ...]:
        """Return one view-sorted local index array per physical moment.

        Groups are ordered by ``(seq_idx, physical_frame_idx)``. Each group
        holds the local sample indices of one physical moment sorted by view
        and may have shape ``(1,)``, ``(4,)``, or ``(5,)``; no view is padded,
        dropped, or synthesized.
        """
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        return tuple(
            freeze_int64(
                np.asarray(
                    [cells[key][view] for view in sorted(cells[key])], dtype=np.int64
                ),
                shape=(-1,),
            )
            for key in sorted(cells)
        )

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return contiguous rectangular ``(T, V)`` matrices per sequence.

        Within one sequence, a new matrix starts wherever the physical frame
        index is not consecutive or the view set changes. Every selected local
        row appears in exactly one matrix position; different matrices may
        have different ``V``.
        """
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        sequence_cells: dict[int, dict[int, dict[int, int]]] = {}
        for key, views in cells.items():
            sequence_cells.setdefault(key[0], {})[key[1]] = views

        matrices = []
        for seq_idx in sorted(sequence_cells):
            times = sequence_cells[seq_idx]
            segments: list[list[tuple[int, tuple[int, ...]]]] = []
            previous_time: int | None = None
            previous_views: tuple[int, ...] | None = None
            for frame_idx in sorted(times):
                views = tuple(sorted(times[frame_idx]))
                if (
                    previous_time is None
                    or frame_idx != previous_time + 1
                    or views != previous_views
                ):
                    segments.append([])
                segments[-1].append((frame_idx, views))
                previous_time = frame_idx
                previous_views = views
            for segment in segments:
                view_order = segment[0][1]
                rows = [
                    [times[frame_idx][view] for view in view_order]
                    for frame_idx, _views in segment
                ]
                matrices.append(
                    freeze_int64(
                        np.asarray(rows, dtype=np.int64), shape=(-1, len(view_order))
                    )
                )
        return tuple(matrices)


@dataclass(frozen=True)
class _GlobalMetadata(_IdentityMetadata):
    annotation_splits: tuple[H2O3DAnnotationSplit, ...]


def _read_global_metadata(annotation_h5_path: Path) -> _GlobalMetadata:
    identity = read_identity_metadata(annotation_h5_path, "view_names", "H2O3D")
    with open_h5_readonly(annotation_h5_path) as store:
        read_string_table(store, "metadata/object_names")
    return _GlobalMetadata(
        annotation_h5_path=identity.annotation_h5_path,
        frame_indexmap=identity.frame_indexmap,
        frame_names=identity.frame_names,
        sequence_names=identity.sequence_names,
        view_names=identity.view_names,
        annotation_splits=tuple(_frame_owner(name) for name in identity.frame_names),
    )


def _frame_owner(frame_name: str) -> H2O3DAnnotationSplit:
    owner = frame_name.split("/", 1)[0]
    if owner == "train" or owner == "evaluation":
        return owner
    raise ValueError(f"Unknown H2O3D frame owner in {frame_name!r}")
