"""Build split and sequence views over global DexYCB annotation rows.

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
    group_multiview_cells,
    read_identity_metadata,
    rectangular_multiview_matrix,
    rectangular_multiview_sequences,
    split_annotation_indices,
)

__all__ = ["DexycbDatasetIndex"]


@dataclass(frozen=True, eq=False)
class DexycbDatasetIndex(_DatasetIndexBase):
    """Describe one all-frame, split, or subset view of DexYCB metadata.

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
        Global sequence identity table.
    serial_names : tuple[str, ...]
        Global camera identity table.
    split : str | None
        External split name, or ``None`` for the all-frame view.
    """

    serial_names: tuple[str, ...]
    split: str | None

    _LABEL = "DexYCB"

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> DexycbDatasetIndex:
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
    ) -> DexycbDatasetIndex:
        """Build a split-local view using an external frame-name list.

        Parameters
        ----------
        annotation_h5_path : str or pathlib.Path
            Packed GroundTruth HDF5.
        split_path : str or pathlib.Path
            Text file containing one global frame name per line.
        split : str
            Non-empty semantic name recorded on the returned view.

        Returns
        -------
        DexycbDatasetIndex
            Split-local metadata and local-to-global row mapping.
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
            sequence_names=metadata.sequence_names,
            serial_names=metadata.view_names,
            split=split,
        )

    @property
    def multiview_sample_indices(self) -> NDArray[np.int64]:
        """Return all local samples as a rectangular ``(F, V)`` view matrix."""
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        return rectangular_multiview_matrix(cells, self._LABEL)

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return one rectangular local ``(T, V)`` matrix per sequence."""
        return rectangular_multiview_sequences(self.frame_indexmap, self._LABEL)


def _read_global_metadata(annotation_h5_path: Path) -> _IdentityMetadata:
    return read_identity_metadata(annotation_h5_path, "serial_names", "DexYCB")
