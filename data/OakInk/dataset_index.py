"""Build protocol split and multiview views over global OakInk rows.

This module reads only HDF5 metadata and external SP1/SP2 split lists. It does
not open per-frame annotation groups or source images.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from common.utils.io import H5ReadOnlyStore, open_h5_readonly

__all__ = ["OakInkDatasetIndex", "normalize_split_protocol"]


@dataclass(frozen=True, eq=False)
class OakInkDatasetIndex:
    """Describe one all-frame, protocol-split, or subset metadata view.

    ``sample_idx`` addresses OakInk leaf frames in this view. The stable global
    reader row is ``annotation_indices[sample_idx]``. A neural-network frame
    wrapper may define a separate pseudo-frame domain for individual hand slots.

    Attributes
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

    annotation_h5_path: Path
    annotation_indices: NDArray[np.int64]
    frame_indexmap: NDArray[np.int64]
    frame_names: tuple[str, ...]
    frame_hand_mask: NDArray[np.bool_]
    sequence_names: tuple[str, ...]
    view_names: tuple[str, ...]
    split_protocol: str | None
    split: str | None

    def __post_init__(self) -> None:
        annotation_indices = _freeze_int64(self.annotation_indices, shape=(-1,))
        frame_indexmap = _freeze_int64(self.frame_indexmap, shape=(-1, 3))
        frame_hand_mask = _freeze_bool(self.frame_hand_mask, shape=(-1, 2))
        row_count = len(annotation_indices)
        if len(frame_indexmap) != row_count or len(frame_hand_mask) != row_count:
            raise ValueError("OakInk index identity arrays must have equal length")
        if len(self.frame_names) != row_count:
            raise ValueError("frame_names must align with annotation_indices")
        if row_count == 0:
            raise ValueError("OakInk index views must contain at least one frame")
        if len(np.unique(annotation_indices)) != row_count:
            raise ValueError("OakInk index views must not repeat annotation rows")
        if not frame_hand_mask.any(axis=1).all():
            raise ValueError("Every OakInk leaf frame must contain a hand slot")

        object.__setattr__(self, "annotation_h5_path", Path(self.annotation_h5_path))
        object.__setattr__(self, "annotation_indices", annotation_indices)
        object.__setattr__(self, "frame_indexmap", frame_indexmap)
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
            Compact or packed OakInk GroundTruth HDF5.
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
        split_file = Path(split_path)
        split_frame_names = _read_split_frame_names(split_file)
        if len(set(split_frame_names)) != len(split_frame_names):
            raise ValueError(
                f"Split file contains duplicate frame names: {split_file}"
            )

        frame_name_to_index = {
            frame_name: annotation_idx
            for annotation_idx, frame_name in enumerate(metadata.frame_names)
        }
        missing_names = [
            frame_name
            for frame_name in split_frame_names
            if frame_name not in frame_name_to_index
        ]
        if missing_names:
            raise ValueError(
                f"Split frame {missing_names[0]!r} is absent from "
                f"{metadata.annotation_h5_path}"
            )
        annotation_indices = np.asarray(
            [frame_name_to_index[name] for name in split_frame_names], dtype=np.int64
        )
        return cls(
            annotation_h5_path=metadata.annotation_h5_path,
            annotation_indices=annotation_indices,
            frame_indexmap=metadata.frame_indexmap[annotation_indices],
            frame_names=tuple(split_frame_names),
            frame_hand_mask=metadata.frame_hand_mask[annotation_indices],
            sequence_names=metadata.sequence_names,
            view_names=metadata.view_names,
            split_protocol=protocol,
            split=split,
        )

    def __len__(self) -> int:
        """Return the number of leaf-frame samples in this view."""
        return len(self.annotation_indices)

    def annotation_index(self, sample_idx: int) -> int:
        """Map one leaf-local sample index to its global HDF5 row."""
        if sample_idx < 0 or sample_idx >= len(self):
            raise IndexError(
                f"sample_idx {sample_idx} out of range [0, {len(self)})"
            )
        return int(self.annotation_indices[sample_idx])

    def select(
        self, sample_indices: Sequence[int] | NDArray[np.integer]
    ) -> OakInkDatasetIndex:
        """Create a leaf-local subset while preserving global row identities."""
        selected = np.asarray(sample_indices, dtype=np.int64)
        if selected.ndim != 1:
            raise ValueError(
                f"sample_indices must be one-dimensional, got {selected.shape}"
            )
        if len(selected) == 0:
            raise ValueError("sample_indices must not be empty")
        if selected.min() < 0 or selected.max() >= len(self):
            raise IndexError(
                f"sample_indices must be in [0, {len(self)}), got range "
                f"[{int(selected.min())}, {int(selected.max())}]"
            )
        if len(np.unique(selected)) != len(selected):
            raise ValueError("sample_indices must not contain duplicates")
        return OakInkDatasetIndex(
            annotation_h5_path=self.annotation_h5_path,
            annotation_indices=self.annotation_indices[selected],
            frame_indexmap=self.frame_indexmap[selected],
            frame_names=tuple(self.frame_names[int(idx)] for idx in selected),
            frame_hand_mask=self.frame_hand_mask[selected],
            sequence_names=self.sequence_names,
            view_names=self.view_names,
            split_protocol=self.split_protocol,
            split=self.split,
        )

    @property
    def sequence_view_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Group leaf-local samples by sequence and view in temporal order."""
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for sample_idx, (seq_idx, view_idx, frame_idx) in enumerate(
            self.frame_indexmap
        ):
            groups.setdefault((int(seq_idx), int(view_idx)), []).append(
                (int(frame_idx), sample_idx)
            )
        return tuple(
            _freeze_int64(
                np.asarray(
                    [sample_idx for _frame_idx, sample_idx in sorted(groups[key])],
                    dtype=np.int64,
                )
            )
            for key in sorted(groups)
        )

    @property
    def multiview_sample_indices(self) -> NDArray[np.int64]:
        """Return all leaf samples as a rectangular ``(F, V)`` matrix."""
        frame_groups = _group_multiview_cells(self.frame_indexmap)
        view_order = _require_shared_view_order(frame_groups)
        rows = [
            [frame_groups[key][view_idx] for view_idx in view_order]
            for key in sorted(frame_groups)
        ]
        return _freeze_int64(np.asarray(rows, dtype=np.int64))

    @property
    def multiview_sequence_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return one leaf-local ``(T, V)`` matrix per sequence."""
        frame_groups = _group_multiview_cells(self.frame_indexmap)
        sequence_groups: dict[int, dict[tuple[int, int], dict[int, int]]] = {}
        for key, cells in frame_groups.items():
            sequence_groups.setdefault(key[0], {})[key] = cells

        sequence_matrices = []
        for seq_idx in sorted(sequence_groups):
            frames = sequence_groups[seq_idx]
            view_order = _require_shared_view_order(frames)
            rows = [
                [frames[key][view_idx] for view_idx in view_order]
                for key in sorted(frames)
            ]
            sequence_matrices.append(_freeze_int64(np.asarray(rows, dtype=np.int64)))
        return tuple(sequence_matrices)


@dataclass(frozen=True)
class _GlobalMetadata:
    annotation_h5_path: Path
    frame_indexmap: NDArray[np.int64]
    frame_names: tuple[str, ...]
    frame_hand_mask: NDArray[np.bool_]
    sequence_names: tuple[str, ...]
    view_names: tuple[str, ...]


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
    if not annotation_h5_path.is_file():
        raise FileNotFoundError(
            f"Missing OakInk GroundTruth HDF5: {annotation_h5_path}"
        )
    with open_h5_readonly(annotation_h5_path) as store:
        raw_frame_indexmap = np.asarray(store.read("metadata/frame_indexmap"))
        raw_frame_hand_mask = np.asarray(store.read("metadata/frame_hand_mask"))
        frame_names = _read_string_table(store, "metadata/frame_names")
        sequence_names = _read_string_table(store, "metadata/sequence_names")
        view_names = _read_string_table(store, "metadata/view_names")

    if raw_frame_indexmap.shape != (len(frame_names), 3):
        raise ValueError(
            "metadata/frame_indexmap must have shape (N, 3), got "
            f"{raw_frame_indexmap.shape}"
        )
    if not np.issubdtype(raw_frame_indexmap.dtype, np.integer):
        raise ValueError("metadata/frame_indexmap must use an integer dtype")
    if raw_frame_hand_mask.shape != (len(frame_names), 2):
        raise ValueError(
            "metadata/frame_hand_mask must have shape (N, 2), got "
            f"{raw_frame_hand_mask.shape}"
        )
    if raw_frame_hand_mask.dtype != np.dtype(np.bool_):
        raise ValueError(
            "metadata/frame_hand_mask must use bool dtype, got "
            f"{raw_frame_hand_mask.dtype}"
        )
    if len(set(frame_names)) != len(frame_names):
        raise ValueError("metadata/frame_names must be unique")

    frame_indexmap = np.asarray(raw_frame_indexmap, dtype=np.int64)
    if np.any(frame_indexmap < 0):
        raise ValueError("metadata/frame_indexmap must contain non-negative indices")
    if int(frame_indexmap[:, 0].max()) >= len(sequence_names):
        raise ValueError("frame_indexmap seq_idx exceeds sequence_names")
    if int(frame_indexmap[:, 1].max()) >= len(view_names):
        raise ValueError("frame_indexmap view_idx exceeds view_names")

    return _GlobalMetadata(
        annotation_h5_path=annotation_h5_path,
        frame_indexmap=_freeze_int64(frame_indexmap, shape=(-1, 3)),
        frame_names=frame_names,
        frame_hand_mask=_freeze_bool(raw_frame_hand_mask, shape=(-1, 2)),
        sequence_names=sequence_names,
        view_names=view_names,
    )


def _read_split_frame_names(split_path: Path) -> list[str]:
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing OakInk split frame list: {split_path}")
    frame_names = [
        line.strip()
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not frame_names:
        raise ValueError(f"OakInk split frame list is empty: {split_path}")
    return frame_names


def _read_string_table(store: H5ReadOnlyStore, path: str) -> tuple[str, ...]:
    values = np.asarray(store.read(path, asstr=True))
    if values.ndim != 1 or values.shape[0] == 0:
        raise ValueError(f"{path} must be a non-empty one-dimensional string table")
    result = tuple(_as_str(value) for value in values.tolist())
    if any(not value for value in result):
        raise ValueError(f"{path} must not contain empty strings")
    return result


def _group_multiview_cells(
    frame_indexmap: NDArray[np.int64],
) -> dict[tuple[int, int], dict[int, int]]:
    frame_groups: dict[tuple[int, int], dict[int, int]] = {}
    for sample_idx, (seq_idx, view_idx, frame_idx) in enumerate(frame_indexmap):
        key = (int(seq_idx), int(frame_idx))
        view_cells = frame_groups.setdefault(key, {})
        view_idx_int = int(view_idx)
        if view_idx_int in view_cells:
            raise ValueError(
                "Duplicate OakInk multiview cell for "
                f"seq_idx={key[0]}, frame_idx={key[1]}, view_idx={view_idx_int}"
            )
        view_cells[view_idx_int] = sample_idx
    return frame_groups


def _require_shared_view_order(
    frame_groups: dict[tuple[int, int], dict[int, int]],
) -> tuple[int, ...]:
    view_orders = {tuple(sorted(cells)) for cells in frame_groups.values()}
    if len(view_orders) != 1:
        raise ValueError(
            "OakInk multiview grouping requires a rectangular view set, got "
            f"{sorted(view_orders)}"
        )
    return next(iter(view_orders))


def _freeze_int64(
    value: NDArray[np.integer], *, shape: tuple[int, ...] | None = None
) -> NDArray[np.int64]:
    array = np.asarray(value, dtype=np.int64)
    if shape is not None:
        array = array.reshape(shape)
    array = array.copy()
    array.setflags(write=False)
    return array


def _freeze_bool(
    value: NDArray[np.generic], *, shape: tuple[int, ...]
) -> NDArray[np.bool_]:
    raw = np.asarray(value)
    if raw.dtype != np.dtype(np.bool_):
        raise ValueError(f"Boolean index data must use bool dtype, got {raw.dtype}")
    array = np.asarray(raw, dtype=np.bool_).reshape(shape).copy()
    array.setflags(write=False)
    return array


def _as_str(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)
