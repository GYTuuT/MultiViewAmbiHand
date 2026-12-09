"""Assemble source-contiguous Contact4D chunks for one hand and camera."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from common.training import SingleWarpSequenceAugmentor

from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import Contact4DFrameDataset
from .dataset_index import Contact4DDatasetIndex

__all__ = ["Contact4DTemporalChunkDataset"]


class Contact4DTemporalChunkDataset(_TemporalChunkDataset):
    """Keep history and current observations within one contiguous source track.

    The frame source selects geometrically croppable fits before track assembly. Gaps in
    source frame IDs split tracks even when neighbouring local indices remain.

    Parameters
    ----------
    data_dir : str or Path
        Contact4D Exo dataset root.
    chunk_size, memory_capacity : int
        Maximum current and strictly earlier history observations.
    source_fps : float, default=20
        Nominal FPS of the retained JPEGs. The released Exo images use 20 FPS.
    hand_type : {"left", "right"}, default="right"
        Native MANO slot to use throughout a track.
    mode : {"train"}, default="train"
        The installed set supplies training observations.
    resolution : int, default=256
        Square model input size.
    flip_left_hand : bool, default=True
        Mirror left coordinates and image while retaining the left MANO side.
    num_hypotheses : int, default=100
        Number of repeated MANO rotation hypotheses.
    bbox_expansion : float, default=1.5
        Expansion of the square crop.
    annotation_h5_path : str or Path, optional
        Packed annotation override.
    index : Contact4DDatasetIndex, optional
        Candidate observation subset and its HDF5 path.
    sequence_augmentor : SingleWarpSequenceAugmentor, optional
        Replayable spatial and appearance augmentation for a window.
    augmentation_seed : int, optional
        Seed for augmentation and time-window sampling.
    reverse_probability, history_shortening_probability : float
        Probabilities for time traversal reversal and history masking.
    stride_probability, stride_min_fps : float
        Probability of resampling a training window and minimum target rate in Hz.
    window_shift_radius : int
        Train-time window shift in source observations.
    """

    def __init__(
        self,
        data_dir: str | Path,
        chunk_size: int,
        memory_capacity: int,
        *,
        source_fps: float = 20.0,
        hand_type: Literal["left", "right"] = "right",
        mode: Literal["train"] = "train",
        resolution: int = 256,
        flip_left_hand: bool = True,
        num_hypotheses: int = 100,
        bbox_expansion: float = 1.5,
        annotation_h5_path: str | Path | None = None,
        index: Contact4DDatasetIndex | None = None,
        sequence_augmentor: SingleWarpSequenceAugmentor | None = None,
        augmentation_seed: int | None = None,
        reverse_probability: float = 0.0,
        history_shortening_probability: float = 0.0,
        window_shift_radius: int = 0,
        stride_probability: float = 0.0,
        stride_min_fps: float = 5.0,
    ) -> None:
        frames = Contact4DFrameDataset(
            data_dir,
            hand_type,
            mode,
            resolution=resolution,
            flip_left_hand=flip_left_hand,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            augment_pipeline=(),
            annotation_h5_path=annotation_h5_path,
            index=index,
        )
        self.source_fps = source_fps
        index = frames.index
        source_frame_ids = index.frame_indexmap[:, 2]
        super().__init__(
            frames,
            frame_indexmap=index.frame_indexmap,
            frame_numbers=source_frame_ids,
            continuity_axis=source_frame_ids,
            annotation_indices=index.annotation_indices,
            hand_names=np.full(len(index), hand_type),
            view_names=index.view_names,
            tracks=frames.sequence_frame_indices(),
            sample_valid=np.ones(len(index), dtype=np.bool_),
            mode=mode,
            chunk_size=chunk_size,
            memory_capacity=memory_capacity,
            resolution=resolution,
            flip_left_hand=flip_left_hand,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            sequence_augmentor=sequence_augmentor,
            augmentation_seed=augmentation_seed,
            reverse_probability=reverse_probability,
            history_shortening_probability=history_shortening_probability,
            window_shift_radius=window_shift_radius,
            stride_probability=stride_probability,
            stride_min_fps=stride_min_fps,
            fps=source_fps,
        )

    def sample_metadata(self, sample_indices: NDArray[np.int64]) -> dict[str, Any]:
        """Add nominal source-relative seconds to the inherited identity fields."""
        metadata = super().sample_metadata(sample_indices)
        frame_times_s = (
            metadata["frame_indices"].astype(np.float64) - 1
        ) / self.source_fps
        frame_times_s.setflags(write=False)
        metadata["frame_times_s"] = frame_times_s
        return metadata
