"""Build protocol split and multiview views over global ARCTIC rows."""

from __future__ import annotations

from collections.abc import Sequence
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

__all__ = ["ArcticDatasetIndex"]


@dataclass(frozen=True, eq=False)
class ArcticDatasetIndex(_DatasetIndexBase):
    """Describe one all-frame, protocol-split, protocol-union, or subset view.

    ``sample_idx`` addresses this view. ``annotation_indices[sample_idx]`` maps
    it to the stable global row consumed by a ground-truth reader.
    ``frame_indexmap`` carries ``(sequence, view, source_frame)`` identity.

    Parameters
    ----------
    annotation_h5_path : pathlib.Path
        GroundTruth HDF5 whose metadata defines this view.
    annotation_indices : numpy.ndarray
        Local-to-global row mapping. Shape: (N,). Dtype: int64.
    frame_indexmap : numpy.ndarray
        Selected ``(sequence, view, source_frame)`` rows. Shape: (N, 3).
    frame_names : tuple[str, ...]
        Selected global frame keys in local sample order.
    sequence_names, view_names : tuple[str, ...]
        Global identity tables referenced by ``frame_indexmap``.
    protocol : str | None
        ``p1``, ``p2``, or their ``all`` union for a protocol view, else
        ``None``.
    split : str | None
        ``train`` or ``val`` for a split view, else ``None``.
    """

    view_names: tuple[str, ...]
    protocol: str | None
    split: str | None

    _LABEL = "ARCTIC"

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> ArcticDatasetIndex:
        """Build the complete global metadata view."""
        metadata = _read_global_metadata(Path(annotation_h5_path))
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=np.arange(len(metadata.frame_names), dtype=np.int64),
            frame_indexmap=metadata.frame_indexmap,
            frame_names=metadata.frame_names,
            sequence_names=metadata.sequence_names,
            view_names=metadata.view_names,
            protocol=None,
            split=None,
        )

    @classmethod
    def from_split(
        cls,
        annotation_h5_path: str | Path,
        split_path: str | Path,
        *,
        protocol: str,
        split: str,
    ) -> ArcticDatasetIndex:
        """Build one external protocol/split view in text-file order."""
        if protocol not in {"p1", "p2"}:
            raise ValueError(f"protocol must be p1 or p2, got {protocol!r}")
        if split not in {"train", "val"}:
            raise ValueError(f"split must be train or val, got {split!r}")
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
            protocol=protocol,
            split=split,
        )

    @classmethod
    def concat(cls, views: Sequence[ArcticDatasetIndex]) -> ArcticDatasetIndex:
        """Concatenate same-artifact views in argument order.

        The union is a plain row selection over one GroundTruth artifact;
        duplicate rows across views are rejected by ``__post_init__``.
        """
        first = views[0]
        protocols = {view.protocol for view in views}
        return cls(
            annotation_h5_path=first.annotation_h5_path,
            annotation_indices=np.concatenate(
                [view.annotation_indices for view in views]
            ),
            frame_indexmap=np.concatenate([view.frame_indexmap for view in views]),
            frame_names=tuple(
                frame_name for view in views for frame_name in view.frame_names
            ),
            sequence_names=first.sequence_names,
            view_names=first.view_names,
            protocol=("all" if protocols == {"p1", "p2"} else None),
            split=first.split,
        )

    def decimate(self, stride: int) -> ArcticDatasetIndex:
        """Decimate physical times while retaining every selected view.

        The first occurrence of each ``(sequence, source_frame)`` defines
        physical-time order. Every ``stride``-th physical time is selected and
        all of its local views are returned in their original split order.
        """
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

    @property
    def multiview_sample_indices(self) -> NDArray[np.int64]:
        """Return all local samples as a rectangular ``(F, V)`` matrix."""
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        return rectangular_multiview_matrix(cells, self._LABEL)

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return one rectangular local ``(T, V)`` matrix per sequence."""
        return rectangular_multiview_sequences(self.frame_indexmap, self._LABEL)


def _read_global_metadata(annotation_h5_path: Path) -> _IdentityMetadata:
    return read_identity_metadata(annotation_h5_path, "view_names", "ARCTIC")
