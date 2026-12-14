"""Compose 15 FPS HRDexDB right-hand tracks into causal chunks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from common.training import SingleWarpSequenceAugmentor

from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import HRDexDBFrameDataset
from .dataset_index import HRDexDBDatasetIndex
from .dataset_reader_h5 import FRAME_STRIDE, SOURCE_FPS

__all__ = ["HRDexDBTemporalChunkDataset"]


class HRDexDBTemporalChunkDataset(_TemporalChunkDataset):
    """Group supported views into independent, contiguous single-hand tracks.

    Native 30 FPS video IDs are preserved as metadata. Halving even video IDs
    gives the continuity axis for the prepared JPEGs at 15 FPS.

    Parameters
    ----------
    data_dir : str or Path
        HRDexDB installation root.
    chunk_size, memory_capacity : int
        Maximum lengths of current and strictly earlier history.
    mode : {"train", "val", "test"}, default="train"
        Train enables optional sequence and time augmentation.
    resolution : int, default=256
        Square model input in pixels.
    num_hypotheses : int, default=100
        Number of repeated full MANO pose hypotheses.
    bbox_expansion : float, default=1.5
        Multiplier of the hand crop size.
    annotation_h5_path : str or Path, optional
        Packed annotation override when no index is supplied.
    index : HRDexDBDatasetIndex, optional
        Local observation subset, including its HDF5 path.
    sequence_augmentor : SingleWarpSequenceAugmentor, optional
        Shared train-time spatial and appearance augmentation.
    augmentation_seed : int, optional
        Seed for reproducible time and augmentation choices.
    reverse_probability, history_shortening_probability : float
        Train-time traversal reversal and history masking probabilities.
    stride_probability, stride_min_fps : float
        Probability of resampling a training window and minimum target rate in Hz.
    window_shift_radius : int
        Train-time window shift in prepared observations.

    ``include_proximity_field`` adds normalized contact targets to current
    frames. ``proximity_thresholds_m`` defaults to ``(0.0, 0.025)`` metres
    in complete-contact, no-contact order.
    """

    def __init__(
        self,
        data_dir: str | Path,
        chunk_size: int,
        memory_capacity: int,
        mode: Literal["train", "val", "test"] = "train",
        *,
        resolution: int = 256,
        num_hypotheses: int = 100,
        bbox_expansion: float = 1.5,
        annotation_h5_path: str | Path | None = None,
        index: HRDexDBDatasetIndex | None = None,
        sequence_augmentor: SingleWarpSequenceAugmentor | None = None,
        augmentation_seed: int | None = None,
        reverse_probability: float = 0.0,
        history_shortening_probability: float = 0.0,
        window_shift_radius: int = 0,
        stride_probability: float = 0.0,
        stride_min_fps: float = 5.0,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        frames = HRDexDBFrameDataset(
            data_dir,
            mode,
            resolution=resolution,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            augment_pipeline=(),
            annotation_h5_path=annotation_h5_path,
            index=index,
            include_proximity_field=include_proximity_field,
            proximity_thresholds_m=proximity_thresholds_m,
        )
        index = frames.index
        video_ids = index.frame_indexmap[:, 2]
        super().__init__(
            frames,
            frame_indexmap=index.frame_indexmap,
            frame_numbers=video_ids,
            continuity_axis=video_ids // FRAME_STRIDE,
            annotation_indices=index.annotation_indices,
            hand_names=np.full(len(index), "hand"),
            view_names=index.view_names,
            tracks=frames.sequence_frame_indices(),
            sample_valid=index.frame_hand_valid,
            mode=mode,
            chunk_size=chunk_size,
            memory_capacity=memory_capacity,
            resolution=resolution,
            flip_left_hand=frames.flip_left_hand,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            sequence_augmentor=sequence_augmentor,
            augmentation_seed=augmentation_seed,
            reverse_probability=reverse_probability,
            history_shortening_probability=history_shortening_probability,
            window_shift_radius=window_shift_radius,
            stride_probability=stride_probability,
            stride_min_fps=stride_min_fps,
            fps=SOURCE_FPS / FRAME_STRIDE,
        )

    def sample_metadata(self, sample_indices: NDArray[np.int64]) -> dict[str, Any]:
        """Extend local sample identities with nominal episode-relative seconds."""
        result = super().sample_metadata(sample_indices)
        frame_times = result["frame_indices"].astype(np.float64) / SOURCE_FPS
        frame_times.setflags(write=False)
        result["frame_times_s"] = frame_times
        return result
