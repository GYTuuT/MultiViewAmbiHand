"""Build background and continuous-clip views over global HanCo rows.

The index owns local sample membership and maps it to stable annotation rows.
Continuity is derived from original source frame indices, so excluding no-fit
frames never turns a real temporal gap into an adjacent trajectory step.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from common.utils.io import open_h5_readonly

from .._base.index import (
    _DatasetIndexBase,
    _IdentityMetadata,
    freeze_bool,
    freeze_int32,
    freeze_int64,
    group_multiview_cells,
    read_identity_metadata,
    validated_selection,
)
from .dataset_reader_h5 import ImageBackground

NUM_VIEWS = 8

__all__ = ["HancoDatasetIndex"]


@dataclass(frozen=True, eq=False)
class HancoDatasetIndex(_DatasetIndexBase):
    """Describe one background, validation, or subset view of HanCo metadata.

    ``sample_idx`` addresses this local view. The value at
    ``annotation_indices[sample_idx]`` is the global row consumed by a reader.

    Parameters
    ----------
    annotation_h5_path : pathlib.Path
        GroundTruth HDF5 whose metadata defines the global identity.
    annotation_indices : numpy.ndarray
        Local-to-global row mapping. Shape: (N,). Dtype: int64.
    frame_indexmap : numpy.ndarray
        Selected ``(seq_idx, view_idx, source_frame_idx)`` rows. Shape: (N, 3).
    frame_names : tuple[str, ...]
        Semantic frame keys aligned with local sample indices.
    sequence_names : tuple[str, ...]
        Global source sequence table.
    view_names : tuple[str, ...]
        Global eight-camera identity table.
    subject_ids : numpy.ndarray
        Row-aligned source subject identities. Shape: (N,). Dtype: int32.
    object_ids : numpy.ndarray
        Row-aligned source object identities; ``-1`` means absent.
    is_validated : numpy.ndarray
        Row-aligned manual MANO-fit validation status. Dtype: bool.
    img_background : {"green", "homo"}
        Image family selected independently from annotation identity.
    validated_only : bool
        Whether the view was created with the manual-validation filter.
    """

    view_names: tuple[str, ...]
    subject_ids: NDArray[np.int32]
    object_ids: NDArray[np.int32]
    is_validated: NDArray[np.bool_]
    img_background: ImageBackground
    validated_only: bool

    _LABEL = "HanCo"

    def __post_init__(self) -> None:
        super().__post_init__()
        subject_ids = freeze_int32(self.subject_ids, shape=(-1,))
        object_ids = freeze_int32(self.object_ids, shape=(-1,))
        is_validated = freeze_bool(self.is_validated, shape=(-1,))
        row_count = len(self.annotation_indices)
        if not all(
            len(values) == row_count
            for values in (subject_ids, object_ids, is_validated)
        ):
            raise ValueError("HanCo index fields must align with annotation_indices")
        if self.img_background not in {"green", "homo"}:
            raise ValueError(
                f"Unsupported HanCo img_background: {self.img_background!r}"
            )
        object.__setattr__(self, "subject_ids", subject_ids)
        object.__setattr__(self, "object_ids", object_ids)
        object.__setattr__(self, "is_validated", is_validated)

    @classmethod
    def from_background(
        cls,
        annotation_h5_path: str | Path,
        *,
        img_background: ImageBackground,
        validated_only: bool = False,
    ) -> HancoDatasetIndex:
        """Build a complete background view with an optional validation filter.

        Green and homo views intentionally select the same global annotation
        rows. The background value is retained so a frame dataset can create a
        matching reader without interpreting it as a train/test split.

        Parameters
        ----------
        annotation_h5_path : str or pathlib.Path
            Packed HanCo GroundTruth HDF5.
        img_background : {"green", "homo"}
            Source image family associated with the view.
        validated_only : bool, default=False
            Keep only rows whose source MANO fit was manually validated.

        Returns
        -------
        HancoDatasetIndex
            Local metadata view preserving global annotation identities.
        """
        metadata = _read_global_metadata(Path(annotation_h5_path))
        annotation_indices = np.arange(len(metadata.frame_names), dtype=np.int64)
        if validated_only:
            annotation_indices = annotation_indices[metadata.is_validated]
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=annotation_indices,
            frame_indexmap=metadata.frame_indexmap[annotation_indices],
            frame_names=tuple(
                metadata.frame_names[int(idx)] for idx in annotation_indices
            ),
            sequence_names=metadata.sequence_names,
            view_names=metadata.view_names,
            subject_ids=metadata.subject_ids[annotation_indices],
            object_ids=metadata.object_ids[annotation_indices],
            is_validated=metadata.is_validated[annotation_indices],
            img_background=img_background,
            validated_only=validated_only,
        )

    def __len__(self) -> int:
        """Return the number of local samples in this view."""
        return len(self.annotation_indices)

    def annotation_index(self, sample_idx: int) -> int:
        """Map one local sample index to its global HDF5 row."""
        if sample_idx < 0 or sample_idx >= len(self):
            raise IndexError(
                f"sample_idx {sample_idx} out of range [0, {len(self)})"
            )
        return int(self.annotation_indices[sample_idx])

    def select(
        self, sample_indices: Sequence[int] | NDArray[np.integer]
    ) -> HancoDatasetIndex:
        """Create a local subset while preserving global row identities.

        Parameters
        ----------
        sample_indices : sequence of int or numpy.ndarray
            Unique local indices in the requested result order.

        Returns
        -------
        HancoDatasetIndex
            Subset in the same background and validation view.
        """
        selected = validated_selection(sample_indices, len(self))
        return replace(
            self,
            **self._selected_fields(selected),
            subject_ids=self.subject_ids[selected],
            object_ids=self.object_ids[selected],
            is_validated=self.is_validated[selected],
        )

    @property
    def sequence_view_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return one local index vector per continuous sequence/view clip.

        A new clip begins whenever the next selected source frame is not exactly
        one greater than the previous frame. Single-frame clips are retained.
        """
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for sample_idx, (seq_idx, view_idx, frame_idx) in enumerate(
            self.frame_indexmap
        ):
            groups.setdefault((int(seq_idx), int(view_idx)), []).append(
                (int(frame_idx), sample_idx)
            )
        clips: list[NDArray[np.int64]] = []
        for key in sorted(groups):
            clips.extend(_split_sample_pairs(groups[key]))
        return tuple(clips)

    @property
    def multiview_sample_indices(self) -> NDArray[np.int64]:
        """Return all selected synchronous frames as a local ``(F, 8)`` matrix.

        Temporal gaps may occur between rows because this property describes
        synchronization, not a continuous trajectory.
        """
        frame_groups = group_multiview_cells(self.frame_indexmap, self._LABEL)
        rows = [
            [frame_groups[key][view_idx] for view_idx in _require_eight_views(cells)]
            for key, cells in sorted(frame_groups.items())
        ]
        return freeze_int64(np.asarray(rows, dtype=np.int64), shape=(-1, NUM_VIEWS))

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return one local ``(T, 8)`` matrix per continuous sequence clip."""
        frame_groups = group_multiview_cells(self.frame_indexmap, self._LABEL)
        sequence_rows: dict[int, list[tuple[int, NDArray[np.int64]]]] = {}
        for (seq_idx, frame_idx), cells in frame_groups.items():
            view_order = _require_eight_views(cells)
            row = np.asarray(
                [cells[view_idx] for view_idx in view_order], dtype=np.int64
            )
            sequence_rows.setdefault(seq_idx, []).append((frame_idx, row))

        matrices: list[NDArray[np.int64]] = []
        for seq_idx in sorted(sequence_rows):
            rows = sorted(sequence_rows[seq_idx], key=lambda item: item[0])
            start = 0
            for position in range(1, len(rows) + 1):
                is_break = position == len(rows) or (
                    rows[position][0] != rows[position - 1][0] + 1
                )
                if is_break:
                    matrices.append(
                        freeze_int64(
                            np.stack([row for _, row in rows[start:position]]),
                            shape=(-1, NUM_VIEWS),
                        )
                    )
                    start = position
        return tuple(matrices)


@dataclass(frozen=True)
class _GlobalMetadata(_IdentityMetadata):
    subject_ids: NDArray[np.int32]
    object_ids: NDArray[np.int32]
    is_validated: NDArray[np.bool_]


def _read_global_metadata(annotation_h5_path: Path) -> _GlobalMetadata:
    identity = read_identity_metadata(annotation_h5_path, "view_names", "HanCo")
    with open_h5_readonly(annotation_h5_path) as store:
        subject_ids = np.asarray(store.read("metadata/subject_ids"), dtype=np.int32)
        object_ids = np.asarray(store.read("metadata/object_ids"), dtype=np.int32)
        is_validated = np.asarray(
            store.read("metadata/is_validated"), dtype=np.bool_
        )
    if len(identity.view_names) != NUM_VIEWS:
        raise ValueError(
            f"HanCo metadata must define eight views, got {identity.view_names}"
        )
    row_count = len(identity.frame_names)
    if not all(
        len(values) == row_count
        for values in (subject_ids, object_ids, is_validated)
    ):
        raise ValueError("HanCo metadata fields must align with frame_names")
    return _GlobalMetadata(
        annotation_h5_path=identity.annotation_h5_path,
        frame_indexmap=identity.frame_indexmap,
        frame_names=identity.frame_names,
        sequence_names=identity.sequence_names,
        view_names=identity.view_names,
        subject_ids=freeze_int32(subject_ids, shape=(-1,)),
        object_ids=freeze_int32(object_ids, shape=(-1,)),
        is_validated=freeze_bool(is_validated, shape=(-1,)),
    )


def _split_sample_pairs(
    frame_sample_pairs: list[tuple[int, int]],
) -> list[NDArray[np.int64]]:
    pairs = sorted(frame_sample_pairs)
    clips: list[NDArray[np.int64]] = []
    start = 0
    for position in range(1, len(pairs) + 1):
        is_break = position == len(pairs) or (
            pairs[position][0] != pairs[position - 1][0] + 1
        )
        if is_break:
            clips.append(
                freeze_int64(
                    np.asarray(
                        [sample_idx for _, sample_idx in pairs[start:position]],
                        dtype=np.int64,
                    ),
                    shape=(-1,),
                )
            )
            start = position
    return clips


def _require_eight_views(view_cells: dict[int, int]) -> tuple[int, ...]:
    view_order = tuple(sorted(view_cells))
    if view_order != tuple(range(NUM_VIEWS)):
        raise ValueError(
            f"HanCo multiview grouping requires cam0-cam7, got {view_order}"
        )
    return view_order
