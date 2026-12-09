"""Build split and per-hand views over global HOT3D stream image rows."""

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
    _IdentityMetadata,
    freeze_bool,
    read_identity_metadata,
    split_annotation_indices,
    validated_selection,
)

__all__ = ["HOT3DDatasetIndex"]

HandType = Literal["left", "right"]


@dataclass(frozen=True, eq=False)
class HOT3DDatasetIndex(_DatasetIndexBase):
    """Describe one all-frame, split, decimated, or per-hand metadata view.

    ``sample_idx`` addresses the local view and
    ``annotation_indices[sample_idx]`` identifies the stable global HDF5 row.
    ``frame_indexmap`` carries ``(clip, stream, frame)`` identity so physical
    moments group all three Aria streams without extra state.
    ``hand_availability`` mirrors the global per-row crop-camera presence of
    each named hand; :meth:`select_valid_hand` uses it because hands only
    form samples on streams where the official export emitted a crop camera.

    Parameters
    ----------
    annotation_h5_path : pathlib.Path
        GroundTruth HDF5 whose metadata defines the global identity.
    annotation_indices : numpy.ndarray
        Local-to-global row mapping. Shape: (N,). Dtype: int64.
    frame_indexmap : numpy.ndarray
        Selected ``(clip, stream, frame)`` rows. Shape: (N, 3).
    frame_names : tuple[str, ...]
        Dataset-root-relative image keys in local order.
    sequence_names, view_names : tuple[str, ...]
        Global identity tables referenced by ``frame_indexmap``. Sequence
        names are clip names; view names are Aria stream labels.
    hand_availability : numpy.ndarray
        Selected per-row ``[left, right]`` crop availability. Shape: (N, 2).
        Dtype: bool.
    split : str or None
        External ``train`` membership, if selected.
    """

    view_names: tuple[str, ...]
    hand_availability: NDArray[np.bool_]
    split: str | None

    _LABEL = "HOT3D"

    def __post_init__(self) -> None:
        super().__post_init__()
        hand_availability = freeze_bool(self.hand_availability, shape=(-1, 2))
        if hand_availability.shape != (len(self.annotation_indices), 2):
            raise ValueError(
                "hand_availability must align as shape (N, 2), got "
                f"{hand_availability.shape}"
            )
        object.__setattr__(self, "hand_availability", hand_availability)

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> HOT3DDatasetIndex:
        """Build the complete global metadata view."""
        metadata = _read_global_metadata(Path(annotation_h5_path))
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=np.arange(len(metadata.frame_names), dtype=np.int64),
            frame_indexmap=metadata.frame_indexmap,
            frame_names=metadata.frame_names,
            sequence_names=metadata.sequence_names,
            view_names=metadata.view_names,
            hand_availability=metadata.hand_availability,
            split=None,
        )

    @classmethod
    def from_split(
        cls, annotation_h5_path: str | Path, split_path: str | Path, *, split: str
    ) -> HOT3DDatasetIndex:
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
            hand_availability=metadata.hand_availability[annotation_indices],
            split=split,
        )

    def select(
        self, sample_indices: Sequence[int] | NDArray[np.integer]
    ) -> HOT3DDatasetIndex:
        """Create a local subset while preserving global row identities."""
        selected = validated_selection(sample_indices, len(self))
        return replace(
            self,
            **self._selected_fields(selected),
            hand_availability=self.hand_availability[selected],
        )

    def select_valid_hand(self, hand_type: HandType) -> HOT3DDatasetIndex:
        """Keep only rows where the named hand has a virtual crop camera.

        Rows whose selected hand lacks a crop camera cannot form honest
        single-hand samples, so this filter defines hand-scoped membership
        instead of padding unavailable streams.
        """
        if hand_type not in {"left", "right"}:
            raise ValueError(f"hand_type must be left or right, got {hand_type!r}")
        column = 0 if hand_type == "left" else 1
        selected = np.flatnonzero(self.hand_availability[:, column])
        if len(selected) == 0:
            raise ValueError(f"No HOT3D rows expose a {hand_type}-hand crop camera")
        return self.select(selected)

    def decimate(self, stride: int) -> HOT3DDatasetIndex:
        """Select physical times by stride while retaining all their streams."""
        if stride <= 0:
            raise ValueError(f"stride must be positive, got {stride}")
        if stride == 1:
            return self
        physical_order: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for clip_idx, _stream_idx, frame_idx in self.frame_indexmap:
            key = int(clip_idx), int(frame_idx)
            if key not in seen:
                seen.add(key)
                physical_order.append(key)
        selected_physical = set(physical_order[::stride])
        selected_samples = np.asarray(
            [
                sample_idx
                for sample_idx, (clip_idx, _stream_idx, frame_idx) in enumerate(
                    self.frame_indexmap
                )
                if (int(clip_idx), int(frame_idx)) in selected_physical
            ],
            dtype=np.int64,
        )
        return self.select(selected_samples)


@dataclass(frozen=True)
class _GlobalMetadata(_IdentityMetadata):
    hand_availability: NDArray[np.bool_]


def _read_global_metadata(annotation_h5_path: Path) -> _GlobalMetadata:
    identity = read_identity_metadata(annotation_h5_path, "view_names", "HOT3D")
    with open_h5_readonly(annotation_h5_path) as store:
        hand_availability = np.asarray(
            store.read("metadata/hand_availability"), dtype=np.bool_
        )
    if hand_availability.shape != (len(identity.frame_names), 2):
        raise ValueError("metadata/hand_availability must align as shape (N, 2)")
    return _GlobalMetadata(
        annotation_h5_path=identity.annotation_h5_path,
        frame_indexmap=identity.frame_indexmap,
        frame_names=identity.frame_names,
        sequence_names=identity.sequence_names,
        view_names=identity.view_names,
        hand_availability=hand_availability,
    )
