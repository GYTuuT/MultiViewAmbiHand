"""Build split and sequence views over global HO3Dv3-Mv annotation rows.

This module reads only HDF5 metadata and external split lists. It does not open
per-frame annotation groups or source images.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .._base.index import (
    _DatasetIndexBase,
    _IdentityMetadata,
    freeze_int64,
    group_multiview_cells,
    read_identity_metadata,
    require_shared_view_order,
    split_annotation_indices,
)

__all__ = ["Ho3dv3MvDatasetIndex"]


@dataclass(frozen=True, eq=False)
class Ho3dv3MvDatasetIndex(_DatasetIndexBase):
    """Describe one all-frame, split, or subset HO3Dv3-Mv metadata view.

    ``sample_idx`` addresses this view. ``annotation_indices[sample_idx]`` maps
    it to the stable global row consumed by a ground-truth reader.

    Parameters
    ----------
    annotation_h5_path : pathlib.Path
        GroundTruth HDF5 whose metadata defines this view.
    annotation_indices : numpy.ndarray
        Local-to-global row mapping. Shape: (N,). Dtype: int64.
    frame_indexmap : numpy.ndarray
        Selected global identity rows ``(seq_idx, view_idx, frame_idx)``.
        Shape: (N, 3). Dtype: int64.
    frame_names : tuple[str, ...]
        Selected HDF5 frame keys aligned with local sample indices.
    sequence_names : tuple[str, ...]
        Global capture identity table.
    serial_names : tuple[str, ...]
        Global five-camera identity table.
    split : str | None
        External split name, or ``None`` for the all-frame view.
    """

    serial_names: tuple[str, ...]
    split: str | None

    _LABEL = "HO3Dv3-Mv"

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> Ho3dv3MvDatasetIndex:
        """Build the all-frame metadata view for one GroundTruth HDF5."""
        metadata = _read_global_metadata(Path(annotation_h5_path))
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=np.arange(len(metadata.frame_names), dtype=np.int64),
            frame_indexmap=metadata.frame_indexmap,
            frame_names=metadata.frame_names,
            sequence_names=metadata.sequence_names,
            serial_names=metadata.view_names,
            split=None,
        )

    @classmethod
    def from_split(
        cls, annotation_h5_path: str | Path, split_path: str | Path, *, split: str
    ) -> Ho3dv3MvDatasetIndex:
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
            sequence_names=metadata.sequence_names,
            serial_names=metadata.view_names,
            split=split,
        )

    @property
    def multiview_sample_indices(self) -> NDArray[np.int64]:
        """Return all local samples as a rectangular ``(F, 5)`` view matrix."""
        frame_groups = group_multiview_cells(self.frame_indexmap, self._LABEL)
        view_order = self._require_five_views(
            require_shared_view_order(frame_groups, self._LABEL)
        )
        rows = [
            [frame_groups[key][view_idx] for view_idx in view_order]
            for key in sorted(frame_groups)
        ]
        return freeze_int64(np.asarray(rows, dtype=np.int64))

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return one rectangular local ``(T, 5)`` matrix per capture."""
        frame_groups = group_multiview_cells(self.frame_indexmap, self._LABEL)
        sequence_groups: dict[int, dict[tuple[int, int], dict[int, int]]] = {}
        for key, cells in frame_groups.items():
            sequence_groups.setdefault(key[0], {})[key] = cells

        matrices = []
        for seq_idx in sorted(sequence_groups):
            frames = sequence_groups[seq_idx]
            view_order = self._require_five_views(
                require_shared_view_order(frames, self._LABEL)
            )
            rows = [
                [frames[key][view_idx] for view_idx in view_order]
                for key in sorted(frames)
            ]
            matrices.append(freeze_int64(np.asarray(rows, dtype=np.int64)))
        return tuple(matrices)

    @staticmethod
    def _require_five_views(view_order: tuple[int, ...]) -> tuple[int, ...]:
        if len(view_order) != 5:
            raise ValueError(
                f"HO3Dv3-Mv multiview grouping requires five views, got {view_order}"
            )
        return view_order


def _read_global_metadata(annotation_h5_path: Path) -> _IdentityMetadata:
    metadata = read_identity_metadata(
        annotation_h5_path, "serial_names", "HO3Dv3-Mv"
    )
    if len(metadata.view_names) != 5:
        raise ValueError(
            f"HO3Dv3-Mv metadata must define five serial names, got "
            f"{len(metadata.view_names)}"
        )
    return metadata
