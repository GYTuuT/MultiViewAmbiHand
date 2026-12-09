"""Share the per-dataset index-view contract over global annotation rows.

Dataset index dataclasses own one local view (all-frame, split, or subset)
over the packed GroundTruth HDF5 metadata. This module holds the parts every
dataset shares: the frozen core fields, their freezing and validation, the
local-to-global addressing, subset selection, sequence/view grouping, and the
metadata and split-list reading algorithms. Subclasses keep their view-table
field (``view_names`` or ``serial_names``), split semantics, extra per-row
arrays, and any dataset-specific constructors and groupings.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, Self, cast

import numpy as np
from numpy.typing import NDArray

from common.utils.io import H5ReadOnlyStore, open_h5_readonly

__all__: list[str] = []


@dataclass(frozen=True)
class _IdentityMetadata:
    """Global frame-identity tables shared by every dataset's metadata view."""

    annotation_h5_path: Path
    frame_indexmap: NDArray[np.int64]
    frame_names: tuple[str, ...]
    sequence_names: tuple[str, ...]
    view_names: tuple[str, ...]


def read_identity_metadata(
    annotation_h5_path: Path, view_table_name: str, label: str
) -> _IdentityMetadata:
    """Read and validate the shared frame-identity tables of one HDF5.

    ``view_table_name`` selects the dataset's camera identity table key
    (``serial_names`` or ``view_names``) inside ``metadata/``.
    """
    if not annotation_h5_path.is_file():
        raise FileNotFoundError(
            f"Missing {label} GroundTruth HDF5: {annotation_h5_path}"
        )
    with open_h5_readonly(annotation_h5_path) as store:
        raw_frame_indexmap = np.asarray(store.read("metadata/frame_indexmap"))
        frame_names = read_string_table(store, "metadata/frame_names")
        sequence_names = read_string_table(store, "metadata/sequence_names")
        view_names = read_string_table(store, f"metadata/{view_table_name}")

    if (
        raw_frame_indexmap.ndim != 2
        or raw_frame_indexmap.shape[0] == 0
        or raw_frame_indexmap.shape[1] != 3
    ):
        raise ValueError(
            "metadata/frame_indexmap must have shape (N, 3), got "
            f"{raw_frame_indexmap.shape}"
        )
    if not np.issubdtype(raw_frame_indexmap.dtype, np.integer):
        raise ValueError("metadata/frame_indexmap must use an integer dtype")
    frame_indexmap = np.asarray(raw_frame_indexmap, dtype=np.int64)
    if len(frame_indexmap) != len(frame_names):
        raise ValueError(
            "metadata/frame_indexmap and metadata/frame_names must align"
        )
    if len(set(frame_names)) != len(frame_names):
        raise ValueError("metadata/frame_names must be unique")
    if np.any(frame_indexmap < 0):
        raise ValueError("metadata/frame_indexmap must contain non-negative indices")
    if int(frame_indexmap[:, 0].max()) >= len(sequence_names):
        raise ValueError("frame_indexmap seq_idx exceeds sequence_names")
    if int(frame_indexmap[:, 1].max()) >= len(view_names):
        raise ValueError(f"frame_indexmap view_idx exceeds {view_table_name}")

    return _IdentityMetadata(
        annotation_h5_path=annotation_h5_path,
        frame_indexmap=freeze_int64(frame_indexmap, shape=(-1, 3)),
        frame_names=frame_names,
        sequence_names=sequence_names,
        view_names=view_names,
    )


def split_annotation_indices(
    frame_names: tuple[str, ...],
    split_path: str | Path,
    label: str,
    annotation_h5_path: Path,
) -> tuple[NDArray[np.int64], tuple[str, ...]]:
    """Map an external split frame-name list to global annotation rows.

    Returns the split's annotation-row indices in text-file order together
    with its frame names. Raises on a missing or empty list, duplicate names,
    or names absent from the global table.
    """
    split_file = Path(split_path)
    split_frame_names = read_split_frame_names(split_file, label)
    if len(set(split_frame_names)) != len(split_frame_names):
        raise ValueError(f"Split file contains duplicate frame names: {split_file}")
    frame_name_to_index = {
        frame_name: annotation_idx
        for annotation_idx, frame_name in enumerate(frame_names)
    }
    missing_names = [
        frame_name
        for frame_name in split_frame_names
        if frame_name not in frame_name_to_index
    ]
    if missing_names:
        raise ValueError(
            f"Split frame {missing_names[0]!r} is absent from {annotation_h5_path}"
        )
    annotation_indices = np.asarray(
        [frame_name_to_index[frame_name] for frame_name in split_frame_names],
        dtype=np.int64,
    )
    return annotation_indices, tuple(split_frame_names)


def read_split_frame_names(split_path: Path, label: str) -> list[str]:
    """Read one non-empty external split frame-name list."""
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing {label} split frame list: {split_path}")
    frame_names = [
        line.strip()
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not frame_names:
        raise ValueError(f"{label} split frame list is empty: {split_path}")
    return frame_names


def read_string_table(store: H5ReadOnlyStore, path: str) -> tuple[str, ...]:
    """Read one non-empty one-dimensional HDF5 string table."""
    values = np.asarray(store.read(path, asstr=True))
    if values.ndim != 1 or values.shape[0] == 0:
        raise ValueError(f"{path} must be a non-empty one-dimensional string table")
    result = tuple(as_str(value) for value in values.tolist())
    if any(not value for value in result):
        raise ValueError(f"{path} must not contain empty strings")
    return result


@dataclass(frozen=True, eq=False)
class _DatasetIndexBase:
    """Describe one local view over a dataset's global annotation rows.

    ``sample_idx`` addresses this view. ``annotation_indices[sample_idx]`` maps
    it to the stable global row consumed by a ground-truth reader;
    ``frame_indexmap`` carries each row's ``(seq_idx, view_idx, frame_idx)``
    identity. Subclasses declare their own view-table field (``view_names`` or
    ``serial_names``), split fields, and any per-row arrays. ``select`` uses
    :func:`dataclasses.replace`, so subclass fields travel automatically;
    subclasses whose per-row arrays must follow a subset override ``select``
    and add those arrays to the replacement.
    """

    annotation_h5_path: Path
    annotation_indices: NDArray[np.int64]
    frame_indexmap: NDArray[np.int64]
    frame_names: tuple[str, ...]
    sequence_names: tuple[str, ...]

    _LABEL: ClassVar[str]

    def __post_init__(self) -> None:
        annotation_indices = freeze_int64(self.annotation_indices, shape=(-1,))
        frame_indexmap = freeze_int64(self.frame_indexmap, shape=(-1, 3))
        if len(annotation_indices) != len(frame_indexmap):
            raise ValueError(
                "annotation_indices and frame_indexmap must have equal length"
            )
        if len(self.frame_names) != len(annotation_indices):
            raise ValueError("frame_names must align with annotation_indices")
        if len(annotation_indices) == 0:
            raise ValueError(
                f"{self._LABEL} index views must contain at least one frame"
            )
        if len(np.unique(annotation_indices)) != len(annotation_indices):
            raise ValueError(
                f"{self._LABEL} index views must not repeat annotation rows"
            )
        object.__setattr__(self, "annotation_h5_path", Path(self.annotation_h5_path))
        object.__setattr__(self, "annotation_indices", annotation_indices)
        object.__setattr__(self, "frame_indexmap", frame_indexmap)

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

    def _selected_fields(self, selected: NDArray[np.int64]) -> dict[str, Any]:
        return {
            "annotation_indices": self.annotation_indices[selected],
            "frame_indexmap": self.frame_indexmap[selected],
            "frame_names": tuple(self.frame_names[int(idx)] for idx in selected),
        }

    def select(self, sample_indices: Sequence[int] | NDArray[np.integer]) -> Self:
        """Create a local subset while preserving global annotation identities."""
        selected = validated_selection(sample_indices, len(self))
        return replace(self, **self._selected_fields(selected))

    @property
    def sequence_view_sample_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Group local samples by sequence and camera view in temporal order."""
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for sample_idx, (seq_idx, view_idx, frame_idx) in enumerate(
            self.frame_indexmap
        ):
            groups.setdefault((int(seq_idx), int(view_idx)), []).append(
                (int(frame_idx), sample_idx)
            )
        return tuple(
            freeze_int64(
                np.asarray(
                    [sample_idx for _frame_idx, sample_idx in sorted(groups[key])],
                    dtype=np.int64,
                ),
                shape=(-1,),
            )
            for key in sorted(groups)
        )


def validated_selection(
    sample_indices: Sequence[int] | NDArray[np.integer], length: int
) -> NDArray[np.int64]:
    """Validate and normalize one non-empty, duplicate-free selection."""
    selected = np.asarray(sample_indices, dtype=np.int64)
    if selected.ndim != 1:
        raise ValueError(
            f"sample_indices must be one-dimensional, got {selected.shape}"
        )
    if len(selected) == 0:
        raise ValueError("sample_indices must not be empty")
    if selected.min() < 0 or selected.max() >= length:
        raise IndexError(
            f"sample_indices must be in [0, {length}), got range "
            f"[{int(selected.min())}, {int(selected.max())}]"
        )
    if len(np.unique(selected)) != len(selected):
        raise ValueError("sample_indices must not contain duplicates")
    return selected


def group_multiview_cells(
    frame_indexmap: NDArray[np.int64], label: str
) -> dict[tuple[int, int], dict[int, int]]:
    """Group local samples by ``(seq_idx, frame_idx)`` cell and view slot."""
    frame_groups: dict[tuple[int, int], dict[int, int]] = {}
    for sample_idx, (seq_idx, view_idx, frame_idx) in enumerate(frame_indexmap):
        key = (int(seq_idx), int(frame_idx))
        view_cells = frame_groups.setdefault(key, {})
        view_idx_int = int(view_idx)
        if view_idx_int in view_cells:
            raise ValueError(
                f"Duplicate {label} multiview cell for "
                f"seq_idx={key[0]}, frame_idx={key[1]}, view_idx={view_idx_int}"
            )
        view_cells[view_idx_int] = sample_idx
    return frame_groups


def require_shared_view_order(
    frame_groups: dict[tuple[int, int], dict[int, int]], label: str
) -> tuple[int, ...]:
    """Return the single view order shared by every multiview cell."""
    view_orders = {tuple(sorted(view_cells)) for view_cells in frame_groups.values()}
    if len(view_orders) != 1:
        raise ValueError(
            f"{label} multiview grouping requires a rectangular view set, got "
            f"{sorted(view_orders)}"
        )
    return next(iter(view_orders))


def rectangular_multiview_matrix(
    cells: dict[tuple[int, int], dict[int, int]], label: str
) -> NDArray[np.int64]:
    """Stack synchronized local rows in frame order and ascending physical view order."""
    views = require_shared_view_order(cells, label)
    rows = [[cells[key][view] for view in views] for key in sorted(cells)]
    return freeze_int64(np.asarray(rows, dtype=np.int64))


def rectangular_multiview_sequences(
    frame_indexmap: NDArray[np.int64], label: str
) -> tuple[NDArray[np.int64], ...]:
    """Build one rectangular local matrix per sequence, each with its own view membership."""
    cells = group_multiview_cells(frame_indexmap, label)
    sequences: dict[int, dict[tuple[int, int], dict[int, int]]] = {}
    for key, views in cells.items():
        sequences.setdefault(key[0], {})[key] = views
    return tuple(
        rectangular_multiview_matrix(sequences[seq], label)
        for seq in sorted(sequences)
    )


def freeze_int64(
    value: NDArray[np.integer], *, shape: tuple[int, ...] | None = None
) -> NDArray[np.int64]:
    """Return one read-only int64 copy of ``value``."""
    return cast(NDArray[np.int64], _freeze(value, np.int64, shape))


def freeze_int32(
    value: NDArray[np.integer], *, shape: tuple[int, ...] | None = None
) -> NDArray[np.int32]:
    """Return one read-only int32 copy of ``value``."""
    return cast(NDArray[np.int32], _freeze(value, np.int32, shape))


def freeze_bool(
    value: NDArray[np.bool_], *, shape: tuple[int, ...] | None = None
) -> NDArray[np.bool_]:
    """Return one read-only bool copy of ``value``."""
    return cast(NDArray[np.bool_], _freeze(value, np.bool_, shape))


def _freeze(
    value: NDArray[np.generic],
    dtype: type[np.generic],
    shape: tuple[int, ...] | None,
) -> NDArray[np.generic]:
    array = np.asarray(value, dtype=dtype)
    if shape is not None:
        array = array.reshape(shape)
    array = array.copy()
    array.setflags(write=False)
    return array


def as_str(value: object) -> str:
    """Decode one HDF5 string-table cell."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)
