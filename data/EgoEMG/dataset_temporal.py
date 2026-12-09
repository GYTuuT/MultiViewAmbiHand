"""Assemble fixed-target-grid causal EgoEMG hand chunks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from torch import Tensor

from common.training import SingleWarpAugmentState, SingleWarpSequenceAugmentor

from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import EgoEMGFrameDataset
from .dataset_index import EgoEMGDatasetIndex
from .dataset_reader_h5 import FRAME_CLOCK_FIELDS, EgoEMGGroundTruthReader

__all__ = ["EgoEMGTemporalChunkDataset"]


class EgoEMGTemporalChunkDataset(_TemporalChunkDataset):
    """Group qualified frames without spanning clip, camera or target-grid gaps.

    Parameters
    ----------
    data_dir : str or Path
        Prepared three-view dataset root.
    chunk_size, memory_capacity : int
        Maximum real current observations and strictly earlier history.
    hand_type : {"left", "right"}, default="right"
        Native named hand shared by all observations in a track.
    mode : {"train"}, default="train"
        Prepared training collection.
    resolution : int, default=256
        Square crop resolution.
    flip_left_hand : bool, default=True
        Mirror left samples and select the canonical right MANO asset.
    num_hypotheses : int, default=100
        Number of repeated ground-truth pose hypotheses.
    bbox_expansion : float, default=1.5
        Shared crop expansion.
    annotation_h5_path : str or Path, optional
        Override the packed GroundTruth path.
    index : EgoEMGDatasetIndex, optional
        Candidate observation subset.
    sequence_augmentor : SingleWarpSequenceAugmentor, optional
        Replayable spatial and appearance augmentation.
    augmentation_seed : int, optional
        Seed for per-window replay.
    reverse_probability : float, default=0
        Probability of traversing a continuous segment in reverse.
    history_shortening_probability : float, default=0
        Probability of hiding a prefix of real history observations.
    stride_probability, stride_min_fps : float
        Probability of resampling a training window and minimum target rate in Hz.
    window_shift_radius : int, default=0
        Maximum anchor displacement in target frames within a segment.
    """

    reader: EgoEMGGroundTruthReader

    def __init__(
        self,
        data_dir: str | Path,
        chunk_size: int,
        memory_capacity: int,
        *,
        hand_type: Literal["left", "right"] = "right",
        mode: Literal["train"] = "train",
        resolution: int = 256,
        flip_left_hand: bool = True,
        num_hypotheses: int = 100,
        bbox_expansion: float = 1.5,
        annotation_h5_path: str | Path | None = None,
        index: EgoEMGDatasetIndex | None = None,
        sequence_augmentor: SingleWarpSequenceAugmentor | None = None,
        augmentation_seed: int | None = None,
        reverse_probability: float = 0.0,
        history_shortening_probability: float = 0.0,
        window_shift_radius: int = 0,
        stride_probability: float = 0.0,
        stride_min_fps: float = 5.0,
    ) -> None:
        frames = EgoEMGFrameDataset(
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
        index = frames.index
        rows = index.annotation_indices
        fps = frames.reader.output_fps
        target_times = frames.reader.frame_clocks_us[FRAME_CLOCK_FIELDS[0]][rows]
        camera_spans = frames.reader.frame_camera_continuity_segments[rows]
        tracks = []
        for track in frames.sequence_frame_indices():
            time_deltas_us = np.diff(target_times[track])
            breaks = (
                np.flatnonzero(
                    (np.diff(camera_spans[track]) != 0)
                    | (np.abs(time_deltas_us * fps - 1_000_000) >= fps)
                )
                + 1
            )
            tracks.extend(np.split(track, breaks))
        frame_numbers = index.frame_indexmap[:, 2]
        super().__init__(
            frames,
            frame_indexmap=index.frame_indexmap,
            frame_numbers=frame_numbers,
            continuity_axis=frame_numbers,
            annotation_indices=rows,
            hand_names=np.full(len(index), hand_type),
            view_names=index.view_names,
            tracks=tracks,
            sample_valid=np.ones(len(index), dtype=bool),
            mode=mode,
            chunk_size=chunk_size,
            memory_capacity=memory_capacity,
            resolution=resolution,
            flip_left_hand=flip_left_hand,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            sequence_augmentor=sequence_augmentor,
            augmentation_seed=augmentation_seed,
            fps=fps,
            reverse_probability=reverse_probability,
            history_shortening_probability=history_shortening_probability,
            window_shift_radius=window_shift_radius,
            stride_probability=stride_probability,
            stride_min_fps=stride_min_fps,
        )

    def sample_metadata(self, sample_indices: NDArray[np.int64]) -> dict[str, Any]:
        """Add relative target seconds and original UTC clocks to local identities."""
        metadata = super().sample_metadata(sample_indices)
        rows = metadata["annotation_indices"]
        sequences = self.reader.frame_indexmap[rows, 0]
        clocks = {
            field.removeprefix("frame_"): self.reader.frame_clocks_us[field][rows]
            for field in FRAME_CLOCK_FIELDS
        }
        frame_times_s = (
            clocks["target_timestamps_us"]
            - self.reader.sequence_start_timestamps_us[sequences]
        ) / 1e6
        frame_times_s.setflags(write=False)
        for values in clocks.values():
            values.setflags(write=False)
        return {**metadata, **clocks, "frame_times_s": frame_times_s}

    def _assemble_current_frame(
        self, state: SingleWarpAugmentState, record: dict[str, Any]
    ) -> dict[str, Tensor]:
        sample = super()._assemble_current_frame(state, record)
        if self.flip_left_hand:
            sample["is_right"].fill_(True)
        return sample
