"""Build split and multiview views over global InterHand image rows."""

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
    freeze_int32,
    freeze_int64,
    group_multiview_cells,
    read_identity_metadata,
    split_annotation_indices,
    validated_selection,
)

SOURCE_FRAME_STEP = 6

__all__ = ["InterHandDatasetIndex"]


@dataclass(frozen=True, eq=False)
class InterHandDatasetIndex(_DatasetIndexBase):
    """Describe one all-frame, split, decimated, or subset metadata view.

    ``sample_idx`` addresses the local view and
    ``annotation_indices[sample_idx]`` identifies the stable global HDF5 row.
    Variable-length groups preserve every physical camera observation; only
    continuous runs with a fixed view set become rectangular matrices.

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
        Global identity tables referenced by ``frame_indexmap``.
    source_annotation_ids : numpy.ndarray
        Source COCO annotation identities. Shape: (N,). Dtype: int64.
    subject_ids, capture_ids : numpy.ndarray
        Source identities aligned with local rows. Dtype: int32.
    split : str or None
        External ``train``, ``val``, or ``test`` membership, if selected.
    """

    view_names: tuple[str, ...]
    source_annotation_ids: NDArray[np.int64]
    subject_ids: NDArray[np.int32]
    capture_ids: NDArray[np.int32]
    split: str | None

    _LABEL = "InterHand"

    def __post_init__(self) -> None:
        super().__post_init__()
        row_count = len(self.annotation_indices)
        source_annotation_ids = freeze_int64(self.source_annotation_ids, shape=(-1,))
        subject_ids = freeze_int32(self.subject_ids, shape=(-1,))
        capture_ids = freeze_int32(self.capture_ids, shape=(-1,))
        if not all(
            len(values) == row_count
            for values in (source_annotation_ids, subject_ids, capture_ids)
        ):
            raise ValueError("InterHand index fields must align with global rows")
        object.__setattr__(self, "source_annotation_ids", source_annotation_ids)
        object.__setattr__(self, "subject_ids", subject_ids)
        object.__setattr__(self, "capture_ids", capture_ids)

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> InterHandDatasetIndex:
        """Build the complete global metadata view."""
        metadata = _read_global_metadata(Path(annotation_h5_path))
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=np.arange(len(metadata.frame_names), dtype=np.int64),
            frame_indexmap=metadata.frame_indexmap,
            frame_names=metadata.frame_names,
            sequence_names=metadata.sequence_names,
            view_names=metadata.view_names,
            source_annotation_ids=metadata.source_annotation_ids,
            subject_ids=metadata.subject_ids,
            capture_ids=metadata.capture_ids,
            split=None,
        )

    @classmethod
    def from_split(
        cls, annotation_h5_path: str | Path, split_path: str | Path, *, split: str
    ) -> InterHandDatasetIndex:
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
            source_annotation_ids=metadata.source_annotation_ids[annotation_indices],
            subject_ids=metadata.subject_ids[annotation_indices],
            capture_ids=metadata.capture_ids[annotation_indices],
            split=split,
        )

    def select(
        self, sample_indices: Sequence[int] | NDArray[np.integer]
    ) -> InterHandDatasetIndex:
        """Create a local subset while preserving global row identities."""
        selected = validated_selection(sample_indices, len(self))
        return replace(
            self,
            **self._selected_fields(selected),
            source_annotation_ids=self.source_annotation_ids[selected],
            subject_ids=self.subject_ids[selected],
            capture_ids=self.capture_ids[selected],
        )

    def decimate(self, stride: int) -> InterHandDatasetIndex:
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

    @property
    def multiview_sample_groups(self) -> tuple[NDArray[np.int64], ...]:
        """Return one view-sorted local index vector per physical moment."""
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        return tuple(
            freeze_int64(
                np.asarray(
                    [cells[key][view] for view in sorted(cells[key])], dtype=np.int64
                ),
                shape=(-1,),
            )
            for key in sorted(cells)
        )

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return continuous fixed-view-set ``(T, V)`` segments.

        A segment breaks when consecutive 5-fps source frames do not differ by
        six or when the physical view set changes. Every local row remains in
        exactly one matrix position.
        """
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        sequence_cells: dict[int, dict[int, dict[int, int]]] = {}
        for (seq_idx, frame_idx), views in cells.items():
            sequence_cells.setdefault(seq_idx, {})[frame_idx] = views

        matrices: list[NDArray[np.int64]] = []
        for seq_idx in sorted(sequence_cells):
            times = sequence_cells[seq_idx]
            segments: list[list[tuple[int, tuple[int, ...]]]] = []
            previous_time: int | None = None
            previous_views: tuple[int, ...] | None = None
            for frame_idx in sorted(times):
                views = tuple(sorted(times[frame_idx]))
                if (
                    previous_time is None
                    or frame_idx != previous_time + SOURCE_FRAME_STEP
                    or views != previous_views
                ):
                    segments.append([])
                segments[-1].append((frame_idx, views))
                previous_time = frame_idx
                previous_views = views
            for segment in segments:
                view_order = segment[0][1]
                matrices.append(
                    freeze_int64(
                        np.asarray(
                            [
                                [times[frame_idx][view] for view in view_order]
                                for frame_idx, _views in segment
                            ],
                            dtype=np.int64,
                        ),
                        shape=(-1, len(view_order)),
                    )
                )
        return tuple(matrices)


@dataclass(frozen=True)
class _GlobalMetadata(_IdentityMetadata):
    source_annotation_ids: NDArray[np.int64]
    subject_ids: NDArray[np.int32]
    capture_ids: NDArray[np.int32]


def _read_global_metadata(annotation_h5_path: Path) -> _GlobalMetadata:
    identity = read_identity_metadata(annotation_h5_path, "view_names", "InterHand")
    with open_h5_readonly(annotation_h5_path) as store:
        source_annotation_ids = np.asarray(
            store.read("metadata/source_annotation_ids"), dtype=np.int64
        )
        subject_ids = np.asarray(store.read("metadata/subject_ids"), dtype=np.int32)
        capture_ids = np.asarray(store.read("metadata/capture_ids"), dtype=np.int32)
    row_count = len(identity.frame_names)
    for path, values in (
        ("source_annotation_ids", source_annotation_ids),
        ("subject_ids", subject_ids),
        ("capture_ids", capture_ids),
    ):
        if values.shape != (row_count,):
            raise ValueError(f"metadata/{path} must align with frame_names")
    return _GlobalMetadata(
        annotation_h5_path=identity.annotation_h5_path,
        frame_indexmap=identity.frame_indexmap,
        frame_names=identity.frame_names,
        sequence_names=identity.sequence_names,
        view_names=identity.view_names,
        source_annotation_ids=freeze_int64(source_annotation_ids, shape=(-1,)),
        subject_ids=freeze_int32(subject_ids, shape=(-1,)),
        capture_ids=freeze_int32(capture_ids, shape=(-1,)),
    )
