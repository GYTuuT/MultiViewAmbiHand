"""Build split and multiview views over global ReInterHand image rows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .._base.index import (
    _DatasetIndexBase,
    _IdentityMetadata,
    read_identity_metadata,
    split_annotation_indices,
)

__all__ = ["ReInterHandDatasetIndex"]


@dataclass(frozen=True, eq=False)
class ReInterHandDatasetIndex(_DatasetIndexBase):
    """Describe one all-frame, split, decimated, or subset metadata view.

    ``sample_idx`` addresses the local view and
    ``annotation_indices[sample_idx]`` identifies the stable global HDF5 row.
    ``frame_indexmap`` carries ``(sequence, view, source_frame)`` identity so
    physical moments group all twenty camera views without extra state.

    Parameters
    ----------
    annotation_h5_path : pathlib.Path
        GroundTruth HDF5 whose metadata defines the global identity.
    annotation_indices : numpy.ndarray
        Local-to-global row mapping. Shape: (N,). Dtype: int64.
    frame_indexmap : numpy.ndarray
        Selected ``(sequence, view, source_frame)`` rows. Shape: (N, 3).
    frame_names : tuple[str, ...]
        Dataset-root-relative image keys in local order.
    sequence_names, view_names : tuple[str, ...]
        Global identity tables referenced by ``frame_indexmap``. Sequence
        names combine capture and official action segment; view names are
        camera serial strings.
    split : str or None
        External ``train``, ``val``, or ``test`` membership, if selected.
    """

    view_names: tuple[str, ...]
    split: str | None

    _LABEL = "ReInterHand"

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> ReInterHandDatasetIndex:
        """Build the complete global metadata view."""
        metadata = _read_global_metadata(Path(annotation_h5_path))
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=np.arange(len(metadata.frame_names), dtype=np.int64),
            frame_indexmap=metadata.frame_indexmap,
            frame_names=metadata.frame_names,
            sequence_names=metadata.sequence_names,
            view_names=metadata.view_names,
            split=None,
        )

    @classmethod
    def from_split(
        cls, annotation_h5_path: str | Path, split_path: str | Path, *, split: str
    ) -> ReInterHandDatasetIndex:
        """Build one external split view in text-file order."""
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be train, val, or test, got {split!r}")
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
            view_names=metadata.view_names,
            split=split,
        )

    def decimate(self, stride: int) -> ReInterHandDatasetIndex:
        """Select physical times by stride while retaining all their views."""
        if stride <= 0:
            raise ValueError(f"stride must be positive, got {stride}")
        if stride == 1:
            return self
        physical_order: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for seq_idx, _view_idx, frame_idx in self.frame_indexmap:
            key = int(seq_idx), int(frame_idx)
            if key not in seen:
                seen.add(key)
                physical_order.append(key)
        selected_physical = set(physical_order[::stride])
        selected_samples = np.asarray(
            [
                sample_idx
                for sample_idx, (seq_idx, _view_idx, frame_idx) in enumerate(
                    self.frame_indexmap
                )
                if (int(seq_idx), int(frame_idx)) in selected_physical
            ],
            dtype=np.int64,
        )
        return self.select(selected_samples)


def _read_global_metadata(annotation_h5_path: Path) -> _IdentityMetadata:
    return read_identity_metadata(annotation_h5_path, "view_names", "ReInterHand")
