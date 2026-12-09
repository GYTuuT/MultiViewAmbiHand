"""Select and organize Contact4D observations without changing JPEG identities."""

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
)
from .dataset_reader_h5 import HAND_SIDES

__all__ = ["Contact4DDatasetIndex"]


@dataclass(frozen=True, eq=False)
class Contact4DDatasetIndex(_DatasetIndexBase):
    """Carry global sample identities and per-hand crop geometry eligibility.

    Attributes
    ----------
    sequence_view_indices : numpy.ndarray
        Shape (S,5). Global view indices in the selected order for each sequence.
    frame_hand_crop_valid : numpy.ndarray
        Shape (N,2), ordered left then right. Crop eligibility in installed JPEGs.
    """

    _LABEL = "Contact4D"
    view_names: tuple[str, ...]
    sequence_view_indices: NDArray[np.int64]
    frame_hand_crop_valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self, "sequence_view_indices", freeze_int64(self.sequence_view_indices)
        )
        object.__setattr__(
            self, "frame_hand_crop_valid", freeze_bool(self.frame_hand_crop_valid)
        )

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> Contact4DDatasetIndex:
        """Read the complete H5 index in global row order."""
        path = Path(annotation_h5_path)
        metadata = read_identity_metadata(path, "view_names", cls._LABEL)
        with open_h5_readonly(path) as store:
            return cls(
                annotation_h5_path=path,
                annotation_indices=np.arange(
                    len(metadata.frame_names), dtype=np.int64
                ),
                frame_indexmap=metadata.frame_indexmap,
                frame_names=metadata.frame_names,
                sequence_names=metadata.sequence_names,
                view_names=metadata.view_names,
                sequence_view_indices=store.read("metadata/sequence_view_indices"),
                frame_hand_crop_valid=store.read("metadata/frame_hand_crop_valid"),
            )

    def _selected_fields(self, selected: NDArray[np.int64]) -> dict[str, Any]:
        return {
            **super()._selected_fields(selected),
            "frame_hand_crop_valid": self.frame_hand_crop_valid[selected],
        }

    def select_valid_hand(
        self, hand_type: Literal["left", "right"]
    ) -> Contact4DDatasetIndex:
        """Select geometrically croppable fits for one named hand."""
        column = HAND_SIDES[hand_type]
        return self.select(np.flatnonzero(self.frame_hand_crop_valid[:, column]))

    def decimate(self, stride: int) -> Contact4DDatasetIndex:
        """Keep every stride-th physical instant of each sequence and all its views."""
        if stride < 1:
            raise ValueError(
                f"Contact4D decimation stride must be positive, got {stride}"
            )
        kept = np.zeros(len(self), dtype=np.bool_)
        sequence_ids = self.frame_indexmap[:, 0]
        frames = self.frame_indexmap[:, 2]
        for sequence_idx in np.unique(sequence_ids):
            rows = np.flatnonzero(sequence_ids == sequence_idx)
            frame_ids = np.unique(frames[rows])[::stride]
            kept[rows] = np.isin(frames[rows], frame_ids)
        return self.select(np.flatnonzero(kept))

    def multiview_sample_groups(self) -> tuple[NDArray[np.int64], ...]:
        """Return local rows in source-instant order, with per-sequence view order."""
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        return tuple(
            freeze_int64(
                np.asarray(
                    [
                        cell[view]
                        for view in self.sequence_view_indices[sequence_idx]
                        if view in cell
                    ],
                    dtype=np.int64,
                )
            )
            for (sequence_idx, _), cell in sorted(cells.items())
        )

    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return one (T,V) matrix for each present sequence with stable views."""
        groups: dict[int, list[NDArray[np.int64]]] = {}
        for cell in self.multiview_sample_groups():
            frame_rows = self.frame_indexmap[cell]
            groups.setdefault(int(frame_rows[0, 0]), []).append(cell)
        matrices = []
        for sequence_idx, cells in groups.items():
            view_order = self.frame_indexmap[cells[0], 1]
            if any(
                not np.array_equal(self.frame_indexmap[cell, 1], view_order)
                for cell in cells[1:]
            ):
                raise ValueError(
                    f"Contact4D sequence {self.sequence_names[sequence_idx]} has varying view sets"
                )
            matrices.append(freeze_int64(np.stack(cells)))
        return tuple(matrices)
