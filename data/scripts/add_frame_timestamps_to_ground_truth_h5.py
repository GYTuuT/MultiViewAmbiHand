"""Add sequence-relative timestamps to GroundTruth and timestamp HDF5 files.

Run this script from the repository root:

```
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python \
    data/scripts/add_frame_timestamps_to_ground_truth_h5.py
```

Each GroundTruth target is updated in place. Existing timestamp data is
overwritten, while missing timestamp data is added. The script also atomically
replaces one ``<dataset>_Timestamp.h5`` file per dataset. Each full frame name is
the path of a scalar timestamp dataset, so callers can read it with the same HDF5
store used for GroundTruth data::

    with open_h5_readonly(timestamp_h5_path) as store:
        timestamp = store.read(frame_name, asstr=True)

Timestamps are derived from ``metadata/frame_indexmap`` at a nominal 30 fps.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from common.utils.io import atomic_replace_h5, open_h5_readwrite, write_h5_tree
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

NOMINAL_FPS = 30
TIMESTAMP_SEMANTICS_ATTR = "frame_timestamp_semantics"
TIMESTAMP_SEMANTICS = (
    "sequence_relative;origin=min_frame_index_per_sequence;nominal_fps=30;"
    "unit=ms;rounding=nearest;format=SSS_mmm"
)

TIMESTAMP_H5_PATH_TO_GROUND_TRUTH_H5_PATH: dict[Path, Path] = {
    PATH_MNG.dexycb.annotation_dir / "DexYCB_Timestamp.h5": (
        PATH_MNG.dexycb.annotation_dir / "DexYCB_GroundTruth_packed.h5"
    ),
    PATH_MNG.ho3dv3.annotation_dir / "HO3Dv3-Mv_Timestamp.h5": (
        PATH_MNG.ho3dv3.annotation_dir / "HO3Dv3-Mv_GroundTruth_packed.h5"
    ),
    PATH_MNG.arctic.annotation_dir / "Arctic_Timestamp.h5": (
        PATH_MNG.arctic.annotation_dir / "Arctic_GroundTruth_packed.h5"
    ),
    PATH_MNG.oakink.annotation_dir / "OakInk_Timestamp.h5": (
        PATH_MNG.oakink.annotation_dir / "OakInk_GroundTruth_packed.h5"
    ),
}


def main() -> None:
    """Update GroundTruth timestamps and replace dataset timestamp stores.

    The packed GroundTruth supplies each dataset timestamp store
    and receives its row-aligned timestamp array.

    Side Effects
    ------------
    Updates each configured GroundTruth HDF5 file in place, atomically replaces
    each configured timestamp HDF5 file, and displays file and frame progress
    bars.
    """
    file_count = 2 * len(TIMESTAMP_H5_PATH_TO_GROUND_TRUTH_H5_PATH)
    with tqdm(
        total=file_count, desc="Timestamp H5 files", ascii=True, unit="file"
    ) as file_progress:
        for (
            timestamp_h5_path,
            ground_truth_h5_path,
        ) in TIMESTAMP_H5_PATH_TO_GROUND_TRUTH_H5_PATH.items():
            file_progress.set_postfix_str(ground_truth_h5_path.name)
            frame_names, frame_timestamps = _add_frame_timestamps(
                ground_truth_h5_path
            )
            file_progress.update()

            file_progress.set_postfix_str(timestamp_h5_path.name)
            _write_timestamp_h5(timestamp_h5_path, frame_names, frame_timestamps)
            file_progress.update()


def _add_frame_timestamps(
    h5_path: Path,
) -> tuple[NDArray[np.object_], NDArray[np.str_]]:
    """Add timestamps to one GroundTruth file and return its frame mapping.

    Parameters
    ----------
    h5_path : pathlib.Path
        GroundTruth HDF5 file whose metadata rows define frame identity and
        sequence-relative time.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Row-aligned frame names and ``SSS_mmm`` timestamp strings. Both arrays
        have shape ``(N,)``.

    Side Effects
    ------------
    Adds or overwrites ``metadata/frame_timestamps`` and the root timestamp
    semantics attribute in ``h5_path``.
    """
    with open_h5_readwrite(h5_path) as store:
        frame_names: NDArray[np.object_] = np.asarray(
            store.read("metadata/frame_names", asstr=True), dtype=object
        )
        frame_indexmap = np.asarray(
            store.read("metadata/frame_indexmap"), dtype=np.int64
        )
        frame_timestamps = _format_frame_timestamps(
            frame_indexmap, description=h5_path.stem
        )
        write_h5_tree(store, "metadata", {"frame_timestamps": frame_timestamps})
        store.set_attrs("/", {TIMESTAMP_SEMANTICS_ATTR: TIMESTAMP_SEMANTICS})
    return frame_names, frame_timestamps


def _write_timestamp_h5(
    h5_path: Path,
    frame_names: NDArray[np.object_],
    frame_timestamps: NDArray[np.str_],
) -> None:
    """Atomically write a frame-path-to-timestamp HDF5 mapping.

    Full frame names remain HDF5 paths rather than encoded flat keys. This
    preserves direct lookup by the same semantic key used for GroundTruth frame
    groups.

    Parameters
    ----------
    h5_path : pathlib.Path
        Dataset-level ``<dataset>_Timestamp.h5`` output path.
    frame_names : numpy.ndarray
        GroundTruth frame paths. Shape: ``(N,)``.
    frame_timestamps : numpy.ndarray
        Corresponding ``SSS_mmm`` timestamp strings. Shape: ``(N,)``.

    Side Effects
    ------------
    Atomically creates or replaces ``h5_path`` and displays frame progress.
    """
    with atomic_replace_h5(h5_path) as store:
        store.set_attrs("/", {TIMESTAMP_SEMANTICS_ATTR: TIMESTAMP_SEMANTICS})
        timestamp_progress = tqdm(
            zip(frame_names, frame_timestamps),
            total=len(frame_names),
            desc=f"{h5_path.stem}: write",
            ascii=True,
            leave=False,
            unit="frame",
        )
        for frame_name, frame_timestamp in timestamp_progress:
            parent_path, separator, dataset_name = str(frame_name).rpartition("/")
            write_h5_tree(
                store,
                parent_path if separator else "/",
                {dataset_name: str(frame_timestamp)},
            )


def _format_frame_timestamps(
    frame_indexmap: NDArray[np.int64], *, description: str
) -> NDArray[np.str_]:
    """Format sequence-relative 30 fps timestamps to the nearest millisecond."""
    sequence_indices = frame_indexmap[:, 0]
    frame_indices = frame_indexmap[:, 2]

    sequence_origins = np.full(
        int(sequence_indices.max()) + 1, np.iinfo(np.int64).max, dtype=np.int64
    )
    np.minimum.at(sequence_origins, sequence_indices, frame_indices)
    relative_frame_indices = frame_indices - sequence_origins[sequence_indices]
    timestamp_values_ms = (
        relative_frame_indices * 1000 + NOMINAL_FPS // 2
    ) // NOMINAL_FPS

    timestamp_progress = tqdm(
        timestamp_values_ms,
        desc=f"{description}: format",
        ascii=True,
        leave=False,
        unit="frame",
    )
    return np.asarray(
        [
            f"{int(value_ms) // 1000:03d}_{int(value_ms) % 1000:03d}"
            for value_ms in timestamp_progress
        ],
        dtype=str,
    )


if __name__ == "__main__":
    main()
