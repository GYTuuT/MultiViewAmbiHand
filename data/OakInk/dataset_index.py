"""Build protocol-split and multiview views over global OakInk rows."""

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
    group_multiview_cells,
    read_identity_metadata,
    rectangular_multiview_matrix,
    rectangular_multiview_sequences,
    split_annotation_indices,
    validated_selection,
)

__all__ = ["OakInkDatasetIndex"]


@dataclass(frozen=True, eq=False)
class OakInkDatasetIndex(_DatasetIndexBase):
    """Describe one all-frame, protocol-split, or subset metadata view.

    ``sample_idx`` addresses OakInk leaf frames in this view. The stable global
    reader row is ``annotation_indices[sample_idx]``. A neural-network frame
    wrapper may define a separate pseudo-frame domain for individual hand slots.

    Parameters
    ----------
    annotation_h5_path : pathlib.Path
        GroundTruth HDF5 whose metadata defines this view.
    annotation_indices : numpy.ndarray
        Local-to-global row mapping. Shape: (N,). Dtype: int64.
    frame_indexmap : numpy.ndarray
        Selected global ``(seq_idx, view_idx, frame_idx)`` rows. Shape: (N, 3).
    frame_hand_mask : numpy.ndarray
        Present independent hand slots. Shape: (N, 2). Dtype: bool.
    split_protocol : str | None
        Normalized ``sp1`` or ``sp2`` protocol, or ``None`` for all frames.
    split : str | None
        Split name, or ``None`` for all frames.
    """

    frame_hand_mask: NDArray[np.bool_]
    view_names: tuple[str, ...]
    split_protocol: str | None
    split: str | None

    _LABEL = "OakInk"

    def __post_init__(self) -> None:
        super().__post_init__()
        raw_mask = np.asarray(self.frame_hand_mask)
        if raw_mask.dtype != np.dtype(np.bool_):
            raise ValueError(
                f"Boolean index data must use bool dtype, got {raw_mask.dtype}"
            )
        frame_hand_mask = freeze_bool(raw_mask, shape=(-1, 2))
        if len(frame_hand_mask) != len(self.annotation_indices):
            raise ValueError("OakInk index identity arrays must have equal length")
        if not frame_hand_mask.any(axis=1).all():
            raise ValueError("Every OakInk leaf frame must contain a hand slot")
        object.__setattr__(self, "frame_hand_mask", frame_hand_mask)

    @classmethod
    def all(cls, annotation_h5_path: str | Path) -> OakInkDatasetIndex:
        """Build the all-frame metadata view for one GroundTruth HDF5."""
        metadata = _read_global_metadata(Path(annotation_h5_path))
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=np.arange(len(metadata.frame_names), dtype=np.int64),
            frame_indexmap=metadata.frame_indexmap,
            frame_names=metadata.frame_names,
            frame_hand_mask=metadata.frame_hand_mask,
            sequence_names=metadata.sequence_names,
            view_names=metadata.view_names,
            split_protocol=None,
            split=None,
        )

    @classmethod
    def from_split(
        cls,
        annotation_h5_path: str | Path,
        split_path: str | Path,
        *,
        split_protocol: str,
        split: str,
    ) -> OakInkDatasetIndex:
        """Build a protocol split view from an external frame-name list.

        Parameters
        ----------
        annotation_h5_path : str or pathlib.Path
            Packed OakInk GroundTruth HDF5.
        split_path : str or pathlib.Path
            Text file containing one global frame name per line.
        split_protocol : str
            ``sp1``/``sp2`` or official ``split1``/``split2`` alias.
        split : str
            Non-empty semantic split name.
        """
        if not split:
            raise ValueError("split must be non-empty")
        protocol = normalize_split_protocol(split_protocol)
        metadata = _read_global_metadata(Path(annotation_h5_path))
        annotation_indices, frame_names = split_annotation_indices(
            metadata.frame_names, split_path, cls._LABEL, metadata.annotation_h5_path
        )
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=annotation_indices,
            frame_indexmap=metadata.frame_indexmap[annotation_indices],
            frame_names=frame_names,
            frame_hand_mask=metadata.frame_hand_mask[annotation_indices],
            sequence_names=metadata.sequence_names,
            view_names=metadata.view_names,
            split_protocol=protocol,
            split=split,
        )

    def select(
        self, sample_indices: Sequence[int] | NDArray[np.integer]
    ) -> OakInkDatasetIndex:
        """Create a leaf-local subset while preserving global row identities."""
        selected = validated_selection(sample_indices, len(self))
        return replace(
            self,
            **self._selected_fields(selected),
            frame_hand_mask=self.frame_hand_mask[selected],
        )

    @property
    def multiview_sample_indices(self) -> NDArray[np.int64]:
        """Return all leaf samples as a rectangular ``(F, V)`` matrix."""
        cells = group_multiview_cells(self.frame_indexmap, self._LABEL)
        return rectangular_multiview_matrix(cells, self._LABEL)

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return one leaf-local ``(T, V)`` matrix per sequence."""
        return rectangular_multiview_sequences(self.frame_indexmap, self._LABEL)


@dataclass(frozen=True)
class _GlobalMetadata(_IdentityMetadata):
    frame_hand_mask: NDArray[np.bool_]


def normalize_split_protocol(split_protocol: str) -> str:
    """Normalize official OakInk split protocol aliases."""
    aliases = {"split1": "sp1", "split2": "sp2"}
    protocol = aliases.get(split_protocol, split_protocol)
    if protocol not in {"sp1", "sp2"}:
        raise ValueError(
            "split_protocol must be sp1, sp2, split1, or split2, got "
            f"{split_protocol!r}"
        )
    return protocol


def _read_global_metadata(annotation_h5_path: Path) -> _GlobalMetadata:
    identity = read_identity_metadata(annotation_h5_path, "view_names", "OakInk")
    with open_h5_readonly(annotation_h5_path) as store:
        raw_frame_hand_mask = np.asarray(store.read("metadata/frame_hand_mask"))
    if raw_frame_hand_mask.shape != (len(identity.frame_names), 2):
        raise ValueError(
            "metadata/frame_hand_mask must have shape (N, 2), got "
            f"{raw_frame_hand_mask.shape}"
        )
    if raw_frame_hand_mask.dtype != np.dtype(np.bool_):
        raise ValueError(
            "metadata/frame_hand_mask must use bool dtype, got "
            f"{raw_frame_hand_mask.dtype}"
        )
    return _GlobalMetadata(
        annotation_h5_path=identity.annotation_h5_path,
        frame_indexmap=identity.frame_indexmap,
        frame_names=identity.frame_names,
        sequence_names=identity.sequence_names,
        view_names=identity.view_names,
        frame_hand_mask=freeze_bool(raw_frame_hand_mask, shape=(-1, 2)),
    )
