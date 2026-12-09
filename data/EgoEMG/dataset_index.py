"""Select EgoEMG clip, session, subject and view identities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from common.utils.io.h5_store import open_h5_readonly

from .._base.index import (
    _DatasetIndexBase,
    freeze_bool,
    freeze_int64,
    group_multiview_cells,
    read_identity_metadata,
    read_string_table,
    require_shared_view_order,
)
from .dataset_reader_h5 import HAND_SIDES

__all__ = ["EgoEMGDatasetIndex"]


@dataclass(frozen=True, eq=False)
class EgoEMGDatasetIndex(_DatasetIndexBase):
    """Keep clip membership and local-to-global H5 addresses immutable.

    Attributes
    ----------
    sequence_subject_ids, sequence_session_indices : tuple, numpy.ndarray
        Full clip-to-subject and clip-to-session lookup tables.
    frame_hand_valid : numpy.ndarray
        Local (N,2) training eligibility in left, right column order.
    """

    _LABEL = "EgoEMG"
    view_names: tuple[str, ...]
    session_names: tuple[str, ...]
    sequence_subject_ids: tuple[str, ...]
    sequence_session_indices: NDArray[np.int64]
    frame_hand_valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self,
            "sequence_session_indices",
            freeze_int64(self.sequence_session_indices),
        )
        object.__setattr__(
            self, "frame_hand_valid", freeze_bool(self.frame_hand_valid)
        )

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> EgoEMGDatasetIndex:
        """Read the complete annotation identity table in global row order."""
        path = Path(annotation_h5_path)
        identity = read_identity_metadata(path, "view_names", cls._LABEL)
        with open_h5_readonly(path) as store:
            return cls(
                annotation_h5_path=path,
                annotation_indices=np.arange(
                    len(identity.frame_names), dtype=np.int64
                ),
                frame_indexmap=identity.frame_indexmap,
                frame_names=identity.frame_names,
                sequence_names=identity.sequence_names,
                view_names=identity.view_names,
                session_names=read_string_table(store, "metadata/session_names"),
                sequence_subject_ids=read_string_table(
                    store, "metadata/sequence_subject_ids"
                ),
                sequence_session_indices=store.read(
                    "metadata/sequence_session_indices"
                ),
                frame_hand_valid=store.read("metadata/frame_hand_valid"),
            )

    def _selected_fields(self, selected: NDArray[np.int64]) -> dict[str, Any]:
        return {
            **super()._selected_fields(selected),
            "frame_hand_valid": self.frame_hand_valid[selected],
        }

    def select_members(
        self,
        *,
        clip_id: str | None = None,
        session_id: str | None = None,
        subject_id: str | None = None,
        view_name: str | None = None,
    ) -> EgoEMGDatasetIndex:
        """Intersect the supplied named identities within this local view."""
        sequences = np.arange(len(self.sequence_names))
        keep = np.ones(len(sequences), dtype=bool)
        if clip_id is not None:
            keep &= sequences == self.sequence_names.index(clip_id)
        if session_id is not None:
            keep &= self.sequence_session_indices == self.session_names.index(
                session_id
            )
        if subject_id is not None:
            keep &= np.asarray(self.sequence_subject_ids) == subject_id
        keep_rows = keep[self.frame_indexmap[:, 0]]
        if view_name is not None:
            keep_rows &= self.frame_indexmap[:, 1] == self.view_names.index(
                view_name
            )
        return self.select(np.flatnonzero(keep_rows))

    def select_valid_hand(
        self, hand_type: Literal["left", "right"]
    ) -> EgoEMGDatasetIndex:
        """Select qualified observations for one named hand."""
        return self.select(
            np.flatnonzero(self.frame_hand_valid[:, HAND_SIDES[hand_type]])
        )

    def decimate(self, stride: int) -> EgoEMGDatasetIndex:
        """Retain every stride-th existing target instant and all its local views."""
        if stride < 1:
            raise ValueError(
                f"EgoEMG decimation stride must be positive, got {stride}"
            )
        keep = np.zeros(len(self), dtype=bool)
        sequence_ids, _, frame_ids = self.frame_indexmap.T
        for seq_idx in np.unique(sequence_ids):
            rows = np.flatnonzero(sequence_ids == seq_idx)
            keep[rows] = np.isin(
                frame_ids[rows], np.unique(frame_ids[rows])[::stride]
            )
        return self.select(np.flatnonzero(keep))

    def multiview_sample_groups(self) -> tuple[NDArray[np.int64], ...]:
        """Group local indices by clip and target instant in original view order."""
        groups = group_multiview_cells(self.frame_indexmap, self._LABEL)
        return tuple(
            freeze_int64(
                np.asarray([cell[view] for view in sorted(cell)], dtype=np.int64)
            )
            for _, cell in sorted(groups.items())
        )

    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return local (T,V) matrices for clips with consistent view membership."""
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        by_clip: dict[int, dict[tuple[int, int], dict[int, int]]] = {}
        for identity, cell in sorted(cells.items()):
            by_clip.setdefault(identity[0], {})[identity] = cell
        matrices = []
        for seq_idx, groups in by_clip.items():
            order = require_shared_view_order(groups, self.sequence_names[seq_idx])
            matrices.append(
                freeze_int64(
                    np.asarray(
                        [[cell[view] for view in order] for cell in groups.values()],
                        dtype=np.int64,
                    )
                )
            )
        return tuple(matrices)
