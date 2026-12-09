"""Access causal named-hand chunks and synchronized three-view clips."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import WildValidationFrameDataset
from .dataset_reader_h5 import HandName

__all__ = ["WildValidationTemporalChunkDataset"]


class WildValidationTemporalChunkDataset(_TemporalChunkDataset):
    """Reuse standard model chunks while preserving source time in metadata.

    Each track is one clip, view, and native hand. Images and native hand
    support bound history at clip ends or unsupported frames. Rectangular
    physical-camera playback uses the same index without duplicating RGB.

    Parameters
    ----------
    data_dir : str or pathlib.Path or None
        Installed dataset root. None uses the project path manager.
    chunk_size, memory_capacity : int
        Counts of current and strictly earlier observations.
    hand_type, mode, resolution, bbox_expansion, flip_left_hand,
    num_hypotheses, annotation_h5_path :
        See WildValidationFrameDataset.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        chunk_size: int = 8,
        memory_capacity: int = 7,
        hand_type: HandName = "right",
        mode: Literal["test"] = "test",
        resolution: int = 256,
        bbox_expansion: float = 1.5,
        flip_left_hand: bool = False,
        num_hypotheses: int = 1,
        annotation_h5_path: str | Path | None = None,
    ) -> None:
        source = WildValidationFrameDataset(
            data_dir,
            hand_type,
            mode,
            resolution,
            bbox_expansion,
            flip_left_hand,
            num_hypotheses,
            annotation_h5_path,
        )
        index = source.index
        self._wild_index = index
        self._wild_reader = source.reader
        frames = index.frame_indexmap
        super().__init__(
            source,
            frame_indexmap=frames,
            frame_numbers=frames[:, 2],
            continuity_axis=frames[:, 2],
            annotation_indices=index.annotation_indices,
            hand_names=np.broadcast_to(np.asarray(hand_type), (len(source),)),
            view_names=index.view_names,
            tracks=source.sequence_frame_indices(),
            sample_valid=index.frame_hand_valid[
                :, {"left": 0, "right": 1}[hand_type]
            ],
            mode=mode,
            chunk_size=chunk_size,
            memory_capacity=memory_capacity,
            resolution=resolution,
            flip_left_hand=flip_left_hand,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            sequence_augmentor=None,
            augmentation_seed=None,
            fps={i: float(rate) for i, rate in enumerate(index.sequence_fps)},
        )
        self._multiview = index.multiview_sequence_sample_indices

    def sample_metadata(self, sample_indices: NDArray[np.int64]) -> dict[str, Any]:
        """Add exact common source seconds for the selected local rows."""
        result = super().sample_metadata(sample_indices)
        times = self._wild_index.frame_timestamps[sample_indices]
        times.setflags(write=False)
        result["frame_times_s"] = times
        return result

    def chunk_metadata(self, chunk_idx: int) -> dict[str, Any]:
        """Report actual observed intervals rather than a nominal frame period."""
        result = super().chunk_metadata(chunk_idx)
        times = np.r_[
            result["history"]["frame_times_s"], result["current"]["frame_times_s"]
        ]
        intervals = np.diff(times)
        intervals.setflags(write=False)
        result["frame_intervals_s"] = intervals
        result["effective_fps"] = (
            float(len(intervals) / intervals.sum()) if len(intervals) else None
        )
        return result

    def iter_multiview_clip(
        self, clip_idx: int, *, get_img: bool = True
    ) -> Iterator[tuple[dict[str, Any], ...]]:
        """Yield one synchronized three-camera moment at a time.

        Parameters
        ----------
        clip_idx : int
            Row in the full index's sequence_names.
        get_img : bool
            Decode the installed RGB for each view when true.

        Yields
        ------
        tuple of dict
            Three views in manifest order. Each view has both named hands,
            pinhole calibration, source time, camera name and an optional image.
        """
        for moment in self._multiview[clip_idx]:
            views = []
            for sample_idx in moment:
                row = self._wild_index.annotation_index(int(sample_idx))
                _, view_idx, frame_idx = self._wild_index.frame_indexmap[sample_idx]
                view = self._wild_reader.read_pseudo_labels(row)
                view["view_name"] = self._wild_index.view_names[view_idx]
                view["frame_idx"] = int(frame_idx)
                if get_img:
                    view["img"] = self._wild_reader.read_image(row)
                views.append(view)
            yield tuple(views)
