"""Select OakInk2 metadata rows without loading hand payloads or images."""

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

__all__ = ["OakInk2DatasetIndex"]


@dataclass(frozen=True, eq=False)
class OakInk2DatasetIndex(_DatasetIndexBase):
    """Keep local selections separate from global JPEG and mocap identities.

    Parameters
    ----------
    annotation_h5_path, annotation_indices, frame_indexmap, frame_names,
    sequence_names :
        Shared index fields. frame_indexmap is (N,3) int64, with original
        mocap fid in column 2; annotation_indices maps local rows to global H5.
    view_names : tuple[str, ...]
        Global physical camera serial table.
    view_roles : tuple[tuple[str, ...], ...]
        Global (sequence,view) role table from each source cam_def.
    frame_image_indices : numpy.ndarray
        Original RGB observation ordinal within its sequence, (N,) int64.
    frame_hand_valid : numpy.ndarray
        Original image-support eligibility, (N,2) bool ordered left/right.
        This does not express occlusion or fitted-pose confidence.
    """

    view_names: tuple[str, ...]
    view_roles: tuple[tuple[str, ...], ...]
    frame_image_indices: NDArray[np.int64]
    frame_hand_valid: NDArray[np.bool_]

    _LABEL = "OakInk2"

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self, "frame_image_indices", freeze_int64(self.frame_image_indices)
        )
        object.__setattr__(
            self, "frame_hand_valid", freeze_bool(self.frame_hand_valid)
        )

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> OakInk2DatasetIndex:
        """Read the complete global identity and geometry-eligibility view."""
        path = Path(annotation_h5_path)
        identity = read_identity_metadata(path, "view_names", cls._LABEL)
        with open_h5_readonly(path) as store:
            image_indices = np.asarray(
                store.read("metadata/frame_image_indices"), np.int64
            )
            valid = np.asarray(store.read("metadata/frame_hand_valid"), np.bool_)
            roles = tuple(
                tuple(row) for row in store.read("metadata/view_roles", asstr=True)
            )
        return cls(
            path,
            np.arange(len(identity.frame_names), dtype=np.int64),
            identity.frame_indexmap,
            identity.frame_names,
            identity.sequence_names,
            identity.view_names,
            roles,
            image_indices,
            valid,
        )

    def select(
        self, sample_indices: Sequence[int] | NDArray[np.integer]
    ) -> OakInk2DatasetIndex:
        """Subset local rows while carrying RGB ordinal and hand eligibility."""
        selected = validated_selection(sample_indices, len(self))
        return replace(
            self,
            **self._selected_fields(selected),
            frame_image_indices=self.frame_image_indices[selected],
            frame_hand_valid=self.frame_hand_valid[selected],
        )

    def decimate(self, stride: int) -> OakInk2DatasetIndex:
        """Keep every stride-th physical moment and all its selected views.

        Physical moments follow their first appearance in the current view.
        The operation does not compress source fid or RGB ordinal identities.
        """
        if stride <= 0:
            raise ValueError(f"stride must be positive, got {stride}")
        moments = list(
            dict.fromkeys((int(s), int(f)) for s, _, f in self.frame_indexmap)
        )
        chosen = set(moments[::stride])
        return self.select(
            np.asarray(
                [
                    i
                    for i, (s, _, f) in enumerate(self.frame_indexmap)
                    if (int(s), int(f)) in chosen
                ],
                dtype=np.int64,
            )
        )

    @property
    def multiview_sample_groups(self) -> tuple[NDArray[np.int64], ...]:
        """Return view-sorted local rows per actual (sequence,fid), without padding."""
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        return tuple(
            freeze_int64(
                np.asarray(
                    [cells[key][v] for v in sorted(cells[key])], dtype=np.int64
                )
            )
            for key in sorted(cells)
        )

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return (T,V) local matrices when each sequence's view set is constant.

        T orders source fid and does not imply uniform time. Inconsistent
        view sets raise rather than discard observations; use variable groups
        in that case. A selected single-view timeline is a valid V=1 matrix.
        """
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        sequences: dict[int, dict[tuple[int, int], dict[int, int]]] = {}
        for key, row in cells.items():
            sequences.setdefault(key[0], {})[key] = row
        matrices = []
        for seq in sorted(sequences):
            rows = sequences[seq]
            views = require_shared_view_order(rows, self._LABEL)
            matrices.append(
                freeze_int64(
                    np.asarray(
                        [[rows[key][v] for v in views] for key in sorted(rows)],
                        dtype=np.int64,
                    )
                )
            )
        return tuple(matrices)
