"""Compose named-hand chunks on TACO native 30-FPS video ordinals."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from common.training import SingleWarpSequenceAugmentor

from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import TACOFrameDataset

__all__ = ["TACOTemporalChunkDataset"]


class TACOTemporalChunkDataset(_TemporalChunkDataset):
    """Keep each camera and native hand on its own causal video track.

    Only adjacent video ordinals with selected-hand image support connect.
    Tail padding and history follow the shared temporal contract. Time is
    ordinal/30 on the nominal video grid, not measured exposure time. Each
    of the four exocentric cameras retains its native camera-space geometry.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        TACO JPEG and H5Annotation root.
    chunk_size, memory_capacity : int
        Current and strictly earlier history observation counts.
    hand_type : {"left", "right"}
        Native named hand; left mirroring retains the native side label.
    mode : {"train"}
        Complete installed subset, with no invented train/test split.
    resolution, flip_left_hand, num_hypotheses, bbox_expansion :
        Same geometric contract as TACOFrameDataset.
    annotation_h5_path : str or pathlib.Path or None
        Override for the complete packed annotation file.
    sequence_augmentor : SingleWarpSequenceAugmentor or None
        Shared sequence geometry and appearance; None is deterministic.
    augmentation_seed : int or None
        Replay seed combined with epoch and chunk identity.
    reverse_probability, history_shortening_probability : float
        Optional train-time traversal reversal and history hiding.
    stride_probability, stride_min_fps : float
        Probability of resampling a training window and minimum target rate in Hz.
    window_shift_radius : int
        Optional current-window displacement in native observations.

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
        source = TACOFrameDataset(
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
        super().__init__(
            source,
            frame_indexmap=frames,
            frame_numbers=frames[:, 2],
            continuity_axis=frames[:, 2],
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
        """Add nominal video time while retaining the shared identity fields.

        Parameters
        ----------
        sample_indices : numpy.ndarray
            Frame-source local rows, (K,), int64; not global annotation rows.

        Returns
        -------
        dict
            Shared identity metadata plus read-only float64 frame_times_s (K,),
            equal to native video ordinal/30 rather than measured timestamps.
        """
        result = super().sample_metadata(sample_indices)
        times = result["frame_indices"].astype(np.float64) / 30.0
        times.setflags(write=False)
        result["frame_times_s"] = times
        return result
