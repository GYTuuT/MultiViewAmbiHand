"""Select synchronized HRDexDB observations through metadata alone."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from common.utils.io import open_h5_readonly

from .._base.index import (
    _DatasetIndexBase,
    freeze_bool,
    freeze_int64,
    group_multiview_cells,
    read_identity_metadata,
    validated_selection,
)

__all__ = ["HRDexDBDatasetIndex"]


@dataclass(frozen=True, eq=False)
class HRDexDBDatasetIndex(_DatasetIndexBase):
    """Keep local row selection independent of native HRDexDB frame keys.

    Attributes
    ----------
    frame_indexmap : ndarray
        Local (N, 3) int64 table of sequence, view and original video ordinal.
    view_names : tuple[str, ...]
        Shared camera serial table.
    annotation_frame_ids : ndarray
        Local (N,) identifiers in the original annotation directories.
    frame_hand_valid : ndarray
        Local (N,) geometric support flags on the original JPEGs.
    """

    view_names: tuple[str, ...]
    annotation_frame_ids: NDArray[np.int64]
    frame_hand_valid: NDArray[np.bool_]

    _LABEL = "HRDexDB"

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self, "annotation_frame_ids", freeze_int64(self.annotation_frame_ids)
        )
        object.__setattr__(
            self, "frame_hand_valid", freeze_bool(self.frame_hand_valid)
        )

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> HRDexDBDatasetIndex:
        """Read the complete packed artifact's identity and support tables."""
        path = Path(annotation_h5_path)
        identity = read_identity_metadata(path, "view_names", cls._LABEL)
        with open_h5_readonly(path) as store:
            annotation_frame_ids = store.read("metadata/annotation_frame_id")
            frame_hand_valid = store.read("metadata/frame_hand_valid")
        return cls(
            path,
            np.arange(len(identity.frame_names), dtype=np.int64),
            identity.frame_indexmap,
            identity.frame_names,
            identity.sequence_names,
            identity.view_names,
            annotation_frame_ids,
            frame_hand_valid,
        )

    def select(
        self, sample_indices: Sequence[int] | NDArray[np.integer]
    ) -> HRDexDBDatasetIndex:
        """Select local rows and carry the aligned source IDs and support flags."""
        selected = validated_selection(sample_indices, len(self))
        return replace(
            self,
            **self._selected_fields(selected),
            annotation_frame_ids=self.annotation_frame_ids[selected],
            frame_hand_valid=self.frame_hand_valid[selected],
        )

    @property
    def multiview_sample_groups(self) -> tuple[NDArray[np.int64], ...]:
        """Return local rows by native moment and view order, with no padding."""
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        return tuple(
            freeze_int64(
                np.array([views[view] for view in sorted(views)], dtype=np.int64)
            )
            for _, views in sorted(cells.items())
        )
