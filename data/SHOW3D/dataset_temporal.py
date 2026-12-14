"""Compose SHOW3D named-hand chunks while retaining measured source time gaps."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from common.training import SingleWarpAugmentState, SingleWarpSequenceAugmentor

from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import SHOW3DFrameDataset

__all__ = ["SHOW3DTemporalChunkDataset"]


class SHOW3DTemporalChunkDataset(_TemporalChunkDataset):
    """Build history/current windows within valid constant-15-Hz source runs.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        Prepared SHOW3D training root.
    chunk_size, memory_capacity : int
        Current target count and maximum earlier history observations.
    hand_type : {"left","right"}, default="right"
        Native named hand. Tracks also separate subject/scene and camera.
    mode : {"train"}, default="train"
        Sole supported mode; no split membership.
    resolution, num_hypotheses, bbox_expansion :
        Shared frame geometry and repeated-GT hypothesis settings.
    flip_left_hand : bool, default=True
        Mirror left geometry and mark it right for corrected-basis decoding.
    annotation_h5_path : str or pathlib.Path or None
        Optional complete H5 override.
    sequence_augmentor : SingleWarpSequenceAugmentor or None
        Shared sequence geometry/appearance transform; None is deterministic.
    augmentation_seed : int or None
        Replay seed combined with epoch and chunk identity.
    reverse_probability, history_shortening_probability : float, default=0
        Traversal reversal and hiding oldest visual history.
    stride_probability, stride_min_fps : float
        Probability of resampling a training window and minimum target rate in Hz.
    window_shift_radius : int, default=0
        Anchor displacement in source observation counts.

    ``include_proximity_field`` adds normalized contact targets to current
    frames. ``proximity_thresholds_m`` defaults to ``(0.0, 0.025)`` metres
    in complete-contact, no-contact order.

    Notes
    -----
    Consecutive video indices differ by four and measured time by 1/15 s
    (absolute tolerance 1e-6 s). Invalid/missing observations and the three
    0.1-s source gaps end segments before stride samples the retained observations.
    Metadata exposes real float64 times/intervals and original acquisition
    identities. Camera-space root motion includes camera movement.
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
        source = SHOW3DFrameDataset(
            data_dir,
            hand_type,
            mode,
            resolution,
            flip_left_hand,
            num_hypotheses,
            bbox_expansion=bbox_expansion,
            augment_pipeline=(),
            annotation_h5_path=annotation_h5_path,
            include_proximity_field=include_proximity_field,
            proximity_thresholds_m=proximity_thresholds_m,
        )
        index = source.index
        frames = index.frame_indexmap
        tracks = source.sequence_frame_indices()
        positions = frames[:, 2] // 4
        for track in tracks:
            time_breaks = ~np.isclose(
                np.diff(index.frame_timestamps_s[track]), 1 / 15, atol=1e-6, rtol=0
            )
            positions[track] += np.r_[0, np.cumsum(time_breaks)]
        super().__init__(
            source,
            frame_indexmap=frames,
            frame_numbers=frames[:, 2],
            continuity_axis=positions,
            annotation_indices=index.annotation_indices,
            hand_names=np.broadcast_to(np.asarray(hand_type), (len(source),)),
            view_names=index.view_names,
            tracks=tracks,
            sample_valid=np.ones(len(source), np.bool_),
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
            fps=15.0,
        )
        self.hand_type = hand_type

    def sample_metadata(self, sample_indices: NDArray[np.int64]) -> dict[str, Any]:
        """Add read-only actual source seconds and agt identities to selected rows."""
        result = super().sample_metadata(sample_indices)
        for key, values in (
            ("frame_times_s", self.index.frame_timestamps_s),
            ("agt_frame_ids", self.index.frame_agt_ids),
        ):
            selected = values[sample_indices].copy()
            selected.setflags(write=False)
            result[key] = selected
        phases = self.index.sequence_sampling_phases[
            self.index.frame_indexmap[sample_indices, 0]
        ].copy()
        phases.setflags(write=False)
        result["sampling_phases"] = phases
        return result

    def chunk_metadata(self, chunk_idx: int) -> dict[str, Any]:
        """Use actual selected timestamps for positive elapsed intervals and FPS."""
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

    def _assemble_current_frame(
        self, state: SingleWarpAugmentState, record: dict[str, Any]
    ) -> dict[str, Tensor]:
        sample = super()._assemble_current_frame(state, record)
        # The shared temporal template mirrors geometry but retains native side.
        if self.flip_left_hand:
            sample["is_right"] = torch.tensor(True, dtype=torch.bool)
        return sample
