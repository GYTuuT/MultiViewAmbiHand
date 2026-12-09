"""Select SHOW3D training image rows without loading pixels or fit payloads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from common.utils.io import open_h5_readonly

from .._base.index import (
    _DatasetIndexBase,
    freeze_int64,
    group_multiview_cells,
    read_identity_metadata,
    require_shared_view_order,
    validated_selection,
)

__all__ = ["SHOW3DDatasetIndex"]

_ROW_FIELDS = (
    "frame_timestamps_s",
    "frame_agt_ids",
    "frame_image_valid",
    "frame_camera_pose_valid",
    "frame_hand_valid",
    "frame_object_valid",
)
_GLOBAL_ARRAYS = (
    "object_mesh_available",
    "sequence_object_indices",
    "sequence_sampling_phases",
)


@dataclass(frozen=True, eq=False)
class SHOW3DDatasetIndex(_DatasetIndexBase):
    """Keep local selection separate from global JPEG/video/time identities.

    Parameters
    ----------
    annotation_h5_path, annotation_indices, frame_indexmap, frame_names,
    sequence_names :
        Shared frozen index fields; frame_indexmap is int64 (N,3), with source
        video index in column 2. annotation_indices maps local to global rows.
    view_names : tuple of str
        Global camera table, headset0/1 followed by rig0..7.
    frame_timestamps_s : numpy.ndarray
        Float64 (N,) real source seconds in the local row order.
    frame_agt_ids : numpy.ndarray
        Int64 (N,) source acquisition identities.
    frame_image_valid, frame_camera_pose_valid, frame_object_valid : numpy.ndarray
        Bool (N,) source qualification; object status is independent of camera.
    frame_hand_valid : numpy.ndarray
        Bool (N,2), left/right model eligibility including source acceptance,
        camera/image validity and at least one supported original-image joint.
    object_names : tuple of str
        Global canonical aliases; none scenes have sequence object index -1.
    object_mesh_available : numpy.ndarray
        Global bool (M,) embedded mesh availability, independent of frame pose.
    sequence_object_indices, sequence_sampling_phases : numpy.ndarray
        Global int64 (S,) object identity and fixed video-index remainder mod 4.
        These tables are retained in full by selection and decimation.
    """

    view_names: tuple[str, ...]
    frame_timestamps_s: NDArray[np.float64]
    frame_agt_ids: NDArray[np.int64]
    frame_image_valid: NDArray[np.bool_]
    frame_camera_pose_valid: NDArray[np.bool_]
    frame_hand_valid: NDArray[np.bool_]
    frame_object_valid: NDArray[np.bool_]
    object_names: tuple[str, ...]
    object_mesh_available: NDArray[np.bool_]
    sequence_object_indices: NDArray[np.int64]
    sequence_sampling_phases: NDArray[np.int64]

    _LABEL = "SHOW3D"

    def __post_init__(self) -> None:
        super().__post_init__()
        for key in (*_ROW_FIELDS, *_GLOBAL_ARRAYS):
            values = np.asarray(getattr(self, key)).copy()
            values.setflags(write=False)
            object.__setattr__(self, key, values)

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> SHOW3DDatasetIndex:
        """Read every image row; no split tables or source split fields are used."""
        path = Path(annotation_h5_path)
        identity = read_identity_metadata(path, "view_names", cls._LABEL)
        with open_h5_readonly(path) as store:
            fields = {key: store.read(f"metadata/{key}") for key in _ROW_FIELDS}
            fields.update(
                {key: store.read(f"metadata/{key}") for key in _GLOBAL_ARRAYS}
            )
            fields["object_names"] = tuple(
                store.read("metadata/object_names", asstr=True)
            )
        return cls(
            path,
            np.arange(len(identity.frame_names), dtype=np.int64),
            identity.frame_indexmap,
            identity.frame_names,
            identity.sequence_names,
            identity.view_names,
            **fields,
        )

    def select(
        self, sample_indices: Sequence[int] | NDArray[np.integer]
    ) -> SHOW3DDatasetIndex:
        """Select local rows, carrying source flags and time without renumbering."""
        selected = validated_selection(sample_indices, len(self))
        return replace(
            self,
            **self._selected_fields(selected),
            **{key: getattr(self, key)[selected] for key in _ROW_FIELDS},
        )

    def select_valid_hand(
        self, hand_type: Literal["left", "right"]
    ) -> SHOW3DDatasetIndex:
        """Select model-eligible rows for one native named hand."""
        column = {"left": 0, "right": 1}[hand_type]
        return self.select(np.flatnonzero(self.frame_hand_valid[:, column]))

    def decimate(self, stride: int) -> SHOW3DDatasetIndex:
        """Keep every stride-th physical moment and all its currently selected views."""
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
                np.int64,
            )
        )

    @property
    def multiview_sample_groups(self) -> tuple[NDArray[np.int64], ...]:
        """Return view-ordered local rows per moment, with no missing-view padding."""
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        return tuple(
            freeze_int64(np.asarray([row[v] for v in sorted(row)], np.int64))
            for _, row in sorted(cells.items())
        )

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return (T,V) per sequence only when its selected view set is constant.

        T preserves video-index order, not uniform elapsed time. V need not
        equal ten after selection. Inconsistent view sets raise; variable
        multiview_sample_groups remain available without dropping any row.
        """
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        sequences = {}
        for key, row in cells.items():
            sequences.setdefault(key[0], {})[key] = row
        matrices = []
        for _, rows in sorted(sequences.items()):
            views = require_shared_view_order(rows, self._LABEL)
            matrices.append(
                freeze_int64(
                    np.asarray(
                        [[rows[key][v] for v in views] for key in sorted(rows)],
                        np.int64,
                    )
                )
            )
        return tuple(matrices)
