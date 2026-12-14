"""Group OakInk2 named-hand observations without inventing uniform source time."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from common.training import SingleWarpSequenceAugmentor

from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import OakInk2FrameDataset

__all__ = ["OakInk2TemporalChunkDataset"]


class OakInk2TemporalChunkDataset(_TemporalChunkDataset):
    """Compose causal chunks on RGB adjacency and a bounded mocap-time gap.

    Adjacent original RGB ordinals with mocap fid difference at most eight
    share a segment. Missing selections and unsupported hands end segments.
    All eligible current targets remain covered, including singleton tails.
    Eight ticks is a conservative two-video-period policy, not a drop label.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        JPEG dataset root with the complete training H5.
    chunk_size, memory_capacity : int
        Counts of current and strictly earlier history RGB observations.
    hand_type : {"left","right"}, default="right"
        Fixed native hand identity; mirroring never changes this metadata.
    mode : {"train"}, default="train"
        All installed H5 rows form the training source.
    resolution, num_hypotheses, bbox_expansion :
        Shared frame geometry settings; hypotheses repeat complete GT.
    flip_left_hand : bool, default=True
        Mirror left geometry but retain is_right=False for native-left FK.
    annotation_h5_path : str or pathlib.Path or None
        Override for the complete packed H5.
    sequence_augmentor : SingleWarpSequenceAugmentor or None
        Train-only shared geometric/appearance augmentation. None is deterministic.
    augmentation_seed : int or None
        Shared replay seed, combined with epoch and chunk identity.
    reverse_probability, history_shortening_probability : float, default=0
        Train-only traversal reversal and hiding of oldest history observations.
    stride_probability, stride_min_fps : float
        Probability of resampling a training window and minimum target rate in Hz.
    window_shift_radius : int, default=0
        Train-only anchor displacement measured in RGB observations.

    ``include_proximity_field`` adds normalized contact targets to current
    frames. ``proximity_thresholds_m`` defaults to ``(0.0, 0.025)`` metres
    in complete-contact, no-contact order.

    Notes
    -----
    sample_metadata.frame_times_s and chunk_metadata.frame_intervals_s use
    the nominal 120-Hz mocap grid, not measured exposure timestamps. Source
    FPS is the nominal video rate 30; effective_fps uses selected mocap times.
    Stride selects RGB observations by position within each continuous segment.
    """

    def __init__(
        self,
        data_dir: str | Path,
        chunk_size: int,
        memory_capacity: int,
        hand_type: Literal["left", "right"] = "right",
        mode: Literal["train"] = "train",
        resolution: int = 256,
        flip_left_hand: bool = True,
        num_hypotheses: int = 100,
        bbox_expansion: float = 1.5,
        annotation_h5_path: str | Path | None = None,
        sequence_augmentor: SingleWarpSequenceAugmentor | None = None,
        augmentation_seed: int | None = None,
        reverse_probability: float = 0.0,
        history_shortening_probability: float = 0.0,
        window_shift_radius: int = 0,
        stride_probability: float = 0.0,
        stride_min_fps: float = 5.0,
        *,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        source = OakInk2FrameDataset(
            data_dir,
            hand_type=hand_type,
            mode=mode,
            resolution=resolution,
            flip_left_hand=flip_left_hand,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            augment_pipeline=(),
            annotation_h5_path=annotation_h5_path,
            include_proximity_field=include_proximity_field,
            proximity_thresholds_m=proximity_thresholds_m,
        )
        index = source.index
        tracks = source.sequence_frame_indices()
        frames = index.frame_indexmap
        positions = index.frame_image_indices.copy()
        for track in tracks:
            # Preserve omitted RGB positions, and insert a break for long source gaps.
            positions[track] += np.r_[0, np.cumsum(np.diff(frames[track, 2]) > 8)]
        super().__init__(
            source,
            frame_indexmap=frames,
            frame_numbers=frames[:, 2],
            continuity_axis=positions,
            annotation_indices=index.annotation_indices,
            hand_names=np.broadcast_to(np.asarray(hand_type), (len(source),)),
            view_names=index.view_names,
            tracks=tracks,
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
            sequence_augmentor=sequence_augmentor,
            augmentation_seed=augmentation_seed,
            reverse_probability=reverse_probability,
            history_shortening_probability=history_shortening_probability,
            window_shift_radius=window_shift_radius,
            stride_probability=stride_probability,
            stride_min_fps=stride_min_fps,
            fps=30.0,
        )
        self.hand_type = hand_type

    def sample_metadata(self, sample_indices: NDArray[np.int64]) -> dict[str, Any]:
        """Extend shared identity metadata with nominal fid/120 time in seconds."""
        result = super().sample_metadata(sample_indices)
        times = result["frame_indices"].astype(np.float64) / 120.0
        times.setflags(write=False)
        result["frame_times_s"] = times
        return result

    def chunk_metadata(self, chunk_idx: int) -> dict[str, Any]:
        """Report the actual selected fid intervals on the nominal mocap grid.

        The base selects/replays a window once. Only its metadata timing is
        replaced; augmentation, membership, sample tensors and RNG are shared.
        Reversed windows retain positive elapsed intervals and direction=-1.
        """
        result = super().chunk_metadata(chunk_idx)
        times = np.r_[
            result["history"]["frame_times_s"], result["current"]["frame_times_s"]
        ]
        intervals = np.abs(np.diff(times))
        intervals.setflags(write=False)
        result["frame_intervals_s"] = intervals
        result["effective_fps"] = (
            float(len(intervals) / intervals.sum()) if len(intervals) else None
        )
        return result
