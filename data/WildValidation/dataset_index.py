"""Index physical moments and camera rows in the installed validation set."""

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
    require_shared_view_order,
    validated_selection,
)

__all__ = ["WildValidationDatasetIndex"]


@dataclass(frozen=True, eq=False)
class WildValidationDatasetIndex(_DatasetIndexBase):
    """Keep selected view rows in the source clip, camera, and frame domains.

    Attributes
    ----------
    view_names : tuple of str
        Source-qualified physical camera names in installation order.
    frame_hand_valid : numpy.ndarray
        (N,2) image support per native hand in left/right order.
    frame_timestamps : numpy.ndarray
        (N,) float64 common source seconds shared by all views at a moment.
    sequence_fps : numpy.ndarray
        (C,) float64 nominal rates for the full clip table.
    """

    view_names: tuple[str, ...]
    frame_hand_valid: NDArray[np.bool_]
    frame_timestamps: NDArray[np.float64]
    sequence_fps: NDArray[np.float64]

    _LABEL = "WildValidation"

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self, "frame_hand_valid", freeze_bool(self.frame_hand_valid)
        )
        for name in ("frame_timestamps", "sequence_fps"):
            array = np.array(getattr(self, name), dtype=np.float64, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> WildValidationDatasetIndex:
        """Read the complete installed validation split's identity table."""
        path = Path(annotation_h5_path)
        identity = read_identity_metadata(path, "view_names", cls._LABEL)
        with open_h5_readonly(path) as store:
            return cls(
                path,
                np.arange(len(identity.frame_names), dtype=np.int64),
                identity.frame_indexmap,
                identity.frame_names,
                identity.sequence_names,
                identity.view_names,
                store.read("metadata/frame_hand_valid"),
                store.read("metadata/frame_timestamps"),
                store.read("clips/nominal_fps"),
            )

    def select(
        self, sample_indices: Sequence[int] | NDArray[np.integer]
    ) -> WildValidationDatasetIndex:
        """Subset local rows while preserving hand support and source time."""
        rows = validated_selection(sample_indices, len(self))
        return replace(
            self,
            **self._selected_fields(rows),
            frame_hand_valid=self.frame_hand_valid[rows],
            frame_timestamps=self.frame_timestamps[rows],
        )

    @property
    def multiview_sample_groups(self) -> tuple[NDArray[np.int64], ...]:
        """Return local view rows grouped by clip and physical moment."""
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        return tuple(
            freeze_int64(np.array([views[v] for v in sorted(views)]))
            for _, views in sorted(cells.items())
        )

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return a (T,V) local row matrix per selected rectangular clip."""
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        by_clip: dict[int, dict[tuple[int, int], dict[int, int]]] = {}
        for key, views in cells.items():
            by_clip.setdefault(key[0], {})[key] = views
        matrices = []
        for _, moments in sorted(by_clip.items()):
            views = require_shared_view_order(moments, self._LABEL)
            matrices.append(
                freeze_int64(
                    np.array(
                        [
                            [rows[v] for v in views]
                            for _, rows in sorted(moments.items())
                        ]
                    )
                )
            )
        return tuple(matrices)
