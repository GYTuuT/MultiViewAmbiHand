"""Derive SynGraspXL row identities and temporal/multiview groups from JPEG keys."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from .._base.index import _DatasetIndexBase, freeze_int64, group_multiview_cells

__all__ = ["SynGraspXLDatasetIndex"]


@dataclass(frozen=True, eq=False)
class SynGraspXLDatasetIndex(_DatasetIndexBase):
    """Describe a frozen local selection over path-derived global H5 rows.

    Complete sequence prefixes keep shard, scale, object UID and source
    sequence distinct. Camera names preserve physical IDs even though each
    sequence selects a different subset of four cameras. All grouping results
    contain local sample indices; select preserves global annotation rows.

    Parameters
    ----------
    annotation_h5_path : pathlib.Path
        H5 whose reader defines the global frame ordering.
    annotation_indices : numpy.ndarray
        Local-to-global row mapping, int64 (N,).
    frame_indexmap : numpy.ndarray
        Int64 (N,3): sequence-table index, view-table index, native frame number.
    frame_names : tuple[str, ...]
        Complete JPEG keys aligned with local rows.
    sequence_names : tuple[str, ...]
        Global sequence prefixes through seq_<id>, including rendered/shard.
    view_names : tuple[str, ...]
        Global camera_XX names ordered by numeric camera ID. View indices
        address this table, not per-sequence camera slots.
    """

    view_names: tuple[str, ...]

    _LABEL: ClassVar[str] = "SynGraspXL"

    @classmethod
    def from_frame_names(
        cls, annotation_h5_path: str | Path, frame_names: tuple[str, ...]
    ) -> SynGraspXLDatasetIndex:
        """Build the complete view from the reader's existing ordered key table.

        Parameters
        ----------
        annotation_h5_path : str or pathlib.Path
            H5 associated with frame_names.
        frame_names : tuple[str, ...]
            Reader-owned global JPEG keys, in unchanged global row order.
            Each key ends in camera_XX/frame_NNN.jpg.

        Returns
        -------
        SynGraspXLDatasetIndex
            Identity view without reading H5 payloads, images or manifests.
            Native frame numbers remain 11--30 for the current production.
        """
        parsed = [name.rsplit("/", 2) for name in frame_names]
        sequences = tuple(sorted({sequence for sequence, _, _ in parsed}))
        views = tuple(
            sorted(
                {view for _, view, _ in parsed},
                key=lambda view: int(view.removeprefix("camera_")),
            )
        )
        sequence_indices = {name: i for i, name in enumerate(sequences)}
        view_indices = {name: i for i, name in enumerate(views)}
        rows = np.asarray(
            [
                (
                    sequence_indices[sequence],
                    view_indices[view],
                    int(frame.removeprefix("frame_").removesuffix(".jpg")),
                )
                for sequence, view, frame in parsed
            ],
            dtype=np.int64,
        ).reshape(-1, 3)
        return cls(
            annotation_h5_path=Path(annotation_h5_path),
            annotation_indices=np.arange(len(frame_names), dtype=np.int64),
            frame_indexmap=rows,
            frame_names=frame_names,
            sequence_names=sequences,
            view_names=views,
        )

    @property
    def sequence_view_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return local rows per continuous sequence/camera segment.

        Returns
        -------
        tuple of numpy.ndarray
            Read-only int64 vectors sorted by sequence, view and native time.
            Any native frame-number gap, including one from select, splits.
        """
        segments = []
        for track in super().sequence_view_sample_indices:
            frames = self.frame_indexmap[track, 2]
            breaks = np.flatnonzero(np.diff(frames) != 1) + 1
            segments.extend(freeze_int64(part) for part in np.split(track, breaks))
        return tuple(segments)

    @property
    def multiview_sample_groups(self) -> tuple[NDArray[np.int64], ...]:
        """Return actual selected views at each physical sequence/frame moment.

        Returns
        -------
        tuple of numpy.ndarray
            Read-only local int64 rows, ordered by sequence/frame then view.
            Missing views are neither padded nor dropped.
        """
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        return tuple(
            freeze_int64(np.asarray([row[v] for v in sorted(row)], np.int64))
            for _, row in sorted(cells.items())
        )

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return rectangular local matrices without changing view identity.

        Returns
        -------
        tuple of numpy.ndarray
            Read-only int64 (T,V) matrices. A new matrix starts at a sequence
            boundary, native frame gap or selected view-set change. Recover
            physical camera names through frame_indexmap and view_names;
            columns in different matrices need not mean the same cameras.
        """
        cells = sorted(
            group_multiview_cells(self.frame_indexmap, self._LABEL).items()
        )
        identities = [(key, tuple(sorted(row))) for key, row in cells]
        matrices = []
        start = 0
        for end in range(1, len(cells) + 1):
            boundary = end == len(cells) or (
                identities[end][0][0] != identities[end - 1][0][0]
                or identities[end][0][1] != identities[end - 1][0][1] + 1
                or identities[end][1] != identities[end - 1][1]
            )
            if boundary:
                matrices.append(
                    freeze_int64(
                        np.asarray(
                            [
                                [row[v] for v in sorted(row)]
                                for _, row in cells[start:end]
                            ],
                            dtype=np.int64,
                        )
                    )
                )
                start = end
        return tuple(matrices)
