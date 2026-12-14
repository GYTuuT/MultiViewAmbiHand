"""Provide InterHand single and interacting chunks on per-capture sampling grids."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from common.training import SingleWarpAugmentState, SingleWarpSequenceAugmentor

from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import (
    InterHandSingleFrameDataset,
    InterHandSingleFrameDatasetExpand,
)
from .dataset_reader_h5 import InterHandSingleGroundTruth

__all__ = [
    "InterHandInteractTemporalChunkDataset",
    "InterHandSingleTemporalChunkDataset",
]


def _sequence_sampling_strides(
    frame_indexmap: NDArray[np.int64], tracks: Sequence[NDArray[np.int64]]
) -> dict[int, int]:
    """Return each sequence's dominant within-view frame step.

    Step counts pool over the sequence's camera timelines; the most common
    step is the capture's nominal sampling interval, and ties keep the
    smaller step so a double interval never reads as continuous.
    """
    counts: dict[int, Counter[int]] = {}
    for track in tracks:
        sequence_idx = int(frame_indexmap[track[0], 0])
        frames = np.sort(frame_indexmap[track, 2])
        if len(frames) > 1:
            counts.setdefault(sequence_idx, Counter()).update(
                int(step) for step in np.diff(frames)
            )
    return {
        sequence_idx: min(
            step for step, count in counter.items() if count == max(counter.values())
        )
        for sequence_idx, counter in counts.items()
    }


def _sampling_positions(
    frame_indexmap: NDArray[np.int64],
    tracks: Sequence[NDArray[np.int64]],
    strides: dict[int, int],
) -> NDArray[np.int64]:
    """Advance one sampling position only on an exact dominant step.

    Any other gap advances by two so the shared contiguous split ends the
    segment there. Arithmetic grid division cannot replace this rule because
    half-step pairs would align to consecutive floors.
    """
    positions = np.zeros(len(frame_indexmap), dtype=np.int64)
    for track in tracks:
        stride = strides.get(int(frame_indexmap[track[0], 0]))
        if stride is None:
            continue
        steps = np.diff(frame_indexmap[track, 2])
        positions[track] = np.r_[0, np.cumsum(np.where(steps == stride, 1, 2))]
    return positions


def _sequence_effective_fps(
    frame_indexmap: NDArray[np.int64],
    tracks: Sequence[NDArray[np.int64]],
    strides: Mapping[int, int],
) -> dict[int, float]:
    """Convert native train-frame steps to effective sequence rates.

    The installed train captures use the 90-Hz RGB/monochrome capture rig
    described in InterHand2.6M section 3.1, footnote 3. Their camera metadata
    includes the monochrome streams; the 30-Hz rig is all-color. The nominal
    5-Hz export therefore advances 18 native frames. Repeated export drops
    and annotation filtering can leave larger steps in the supervised view.
    Sequences with no within-view interval retain the nominal export rate;
    their singleton chunks have no measurable effective window FPS.
    """
    sequences = {int(frame_indexmap[track[0], 0]) for track in tracks}
    return {sequence: 90.0 / strides.get(sequence, 18) for sequence in sequences}


def _sequence_hand_sides(
    source: InterHandSingleFrameDataset, tracks: Sequence[NDArray[np.int64]]
) -> NDArray[np.str_]:
    """Label rows with their sequence's constant native hand side.

    The official single-hand export never mixes hand sides within one
    sequence, so one payload read per sequence fixes every row's identity.
    """
    sides: dict[int, str] = {}
    names = np.empty(len(source), dtype="U5")
    for track in tracks:
        sequence_idx = int(source.index.frame_indexmap[track[0], 0])
        side = sides.get(sequence_idx)
        if side is None:
            truth = cast(
                InterHandSingleGroundTruth,
                source.reader.read_ground_truth(
                    source.index.annotation_index(int(track[0]))
                ),
            )
            side = "right" if truth["hand"]["is_right"] else "left"
            sides[sequence_idx] = side
        names[track] = side
    return names


class _InterHandTemporalChunkDataset(_TemporalChunkDataset):
    """Apply InterHand source-validity flags to current targets.

    Left observations mirror into the corrected right MANO asset, so
    ``is_right`` becomes true together with the mirrored geometry.
    """

    def _assemble_current_frame(
        self, state: SingleWarpAugmentState, record: dict[str, Any]
    ) -> dict[str, Tensor]:
        sample = super()._assemble_current_frame(state, record)
        if self.flip_left_hand:
            sample["is_right"] = torch.tensor(True, dtype=torch.bool)
        return sample


class InterHandSingleTemporalChunkDataset(_InterHandTemporalChunkDataset):
    """Load official single-hand train chunks on native sampling grids.

    Tracks follow the index's sequence-camera groups; hand side is constant
    within a sequence in the official export, and construction reads one
    payload per sequence to label ``hand_names`` with that native identity.
    Reported frame numbers stay native while the continuity axis counts
    sampling positions: consecutive frames continue a segment only when
    their numbers differ by exactly the sequence's dominant step, so half
    steps, dropped samples, and off-grid jumps all end segments.

    No source row is excluded. Official train hand-type flags are all valid,
    and partial joint validity only masks joints, mirroring the frame
    interface's supervision. Single-frame segments keep absolute-pose
    targets without Motion transitions.

    Left observations mirror into right-hand geometry by default; the
    corrected fixed-left shape basis then selects the right MANO asset and
    ``is_right`` becomes true while metadata keeps the native side. With
    ``flip_left_hand`` false, native sides reach the decoder unchanged.
    ``chunk_size`` and ``memory_capacity`` count sampling intervals of each
    sequence's own stride. Effective FPS is derived per sequence from the
    installed train capture's 90-Hz native frame numbers; ``fps`` overrides
    it with a scalar or a mapping keyed by source sequence ID. ``num_hypotheses``
    repeats GT. ``sequence_augmentor`` shares randomness within each
    history/current window; omission gives deterministic crops, and
    ``augmentation_seed`` plus ``set_epoch`` controls training replay.
    ``annotation_h5_path`` and ``split_dir`` select the existing annotation
    layout and official single split lists. Val and test splits belong to
    benchmark preparation and are not exposed by this training interface.
    """

    def __init__(
        self,
        data_dir: str | Path,
        chunk_size: int,
        memory_capacity: int,
        resolution: int = 256,
        flip_left_hand: bool = True,
        num_hypotheses: int = 100,
        bbox_expansion: float = 1.5,
        annotation_h5_path: str | Path | None = None,
        split_dir: str | Path | None = None,
        sequence_augmentor: SingleWarpSequenceAugmentor | None = None,
        augmentation_seed: int | None = None,
        reverse_probability: float = 0.0,
        history_shortening_probability: float = 0.0,
        window_shift_radius: int = 0,
        stride_probability: float = 0.0,
        stride_min_fps: float = 5.0,
        fps: float | Mapping[int, float] | None = None,
    ) -> None:
        source = InterHandSingleFrameDataset(
            data_dir,
            resolution=resolution,
            flip_left_hand=flip_left_hand,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            augment_pipeline=(),
            annotation_h5_path=annotation_h5_path,
            split_dir=split_dir,
        )
        tracks = source.index.sequence_view_sample_indices
        frames = source.index.frame_indexmap
        strides = _sequence_sampling_strides(frames, tracks)
        effective_fps = (
            _sequence_effective_fps(frames, tracks, strides) if fps is None else fps
        )
        super().__init__(
            source,
            frame_indexmap=frames,
            frame_numbers=frames[:, 2],
            continuity_axis=_sampling_positions(frames, tracks, strides),
            annotation_indices=source.index.annotation_indices,
            hand_names=_sequence_hand_sides(source, tracks),
            view_names=source.index.view_names,
            tracks=tracks,
            sample_valid=np.ones(len(source), dtype=np.bool_),
            mode="train",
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
            fps=effective_fps,
        )
        self.index = source.index
        self.reader = source.reader


class InterHandInteractTemporalChunkDataset(_InterHandTemporalChunkDataset):
    """Load official interacting-hand train chunks for one named hand.

    ``hand_type`` fixes the named hand every sample exposes, matching the
    frame interface's expand consumption of interacting sources; no payload
    scan is needed because the named hand is a stable identity. Continuity
    follows each sequence's dominant sampling step exactly as in the single
    interface, with native frame numbers reported for identity. No source
    row is excluded; partial joint validity masks joints at materialization.

    Left observations mirror into right-hand geometry by default and flip
    ``is_right`` to true with the corrected shape basis; ``flip_left_hand``
    false keeps native sides. ``chunk_size`` and ``memory_capacity`` count
    sampling intervals of the sequence's own stride. ``fps`` overrides the
    effective rates derived from the 90-Hz train capture time base, using
    either one scalar or a mapping keyed by source sequence ID. ``num_hypotheses``
    repeats GT. ``sequence_augmentor`` shares randomness within each
    history/current window; omission gives deterministic crops, and
    ``augmentation_seed`` plus ``set_epoch`` controls training replay.
    ``annotation_h5_path`` and ``split_dir`` select the existing annotation
    layout and official interact split lists. Val and test splits belong to
    benchmark preparation and are not exposed by this training interface.

    ``include_proximity_field`` adds normalized contact targets to current
    frames. ``proximity_thresholds_m`` defaults to ``(0.0, 0.025)`` metres
    in complete-contact, no-contact order.
    """

    def __init__(
        self,
        data_dir: str | Path,
        chunk_size: int,
        memory_capacity: int,
        hand_type: Literal["left", "right"] = "right",
        resolution: int = 256,
        flip_left_hand: bool = True,
        num_hypotheses: int = 100,
        bbox_expansion: float = 1.5,
        annotation_h5_path: str | Path | None = None,
        split_dir: str | Path | None = None,
        sequence_augmentor: SingleWarpSequenceAugmentor | None = None,
        augmentation_seed: int | None = None,
        reverse_probability: float = 0.0,
        history_shortening_probability: float = 0.0,
        window_shift_radius: int = 0,
        stride_probability: float = 0.0,
        stride_min_fps: float = 5.0,
        fps: float | Mapping[int, float] | None = None,
        *,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        source = InterHandSingleFrameDatasetExpand(
            data_dir,
            hand_type=hand_type,
            resolution=resolution,
            flip_left_hand=flip_left_hand,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            augment_pipeline=(),
            annotation_h5_path=annotation_h5_path,
            split_dir=split_dir,
            include_proximity_field=include_proximity_field,
            proximity_thresholds_m=proximity_thresholds_m,
        )
        tracks = source.index.sequence_view_sample_indices
        frames = source.index.frame_indexmap
        strides = _sequence_sampling_strides(frames, tracks)
        effective_fps = (
            _sequence_effective_fps(frames, tracks, strides) if fps is None else fps
        )
        super().__init__(
            source,
            frame_indexmap=frames,
            frame_numbers=frames[:, 2],
            continuity_axis=_sampling_positions(frames, tracks, strides),
            annotation_indices=source.index.annotation_indices,
            hand_names=np.broadcast_to(np.asarray(hand_type), (len(source),)),
            view_names=source.index.view_names,
            tracks=tracks,
            sample_valid=np.ones(len(source), dtype=np.bool_),
            mode="train",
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
            fps=effective_fps,
        )
        self.index = source.index
        self.reader = source.reader
        self.hand_type = hand_type
