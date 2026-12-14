"""Provide causal SynGraspXL right-hand chunks with explicitly assumed timing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common.training import SingleWarpSequenceAugmentor

from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import SynGraspXLFrameDataset

__all__ = ["SynGraspXLTemporalChunkDataset"]


class SynGraspXLTemporalChunkDataset(_TemporalChunkDataset):
    """Group native adjacent frames within one sequence, camera and right hand.

    The source archive provides ordered poses. The assumed effective rate
    controls FPS and interval metadata and temporal stride augmentation.
    Without temporal augmentation, each stored frame is a current target
    once and native gaps reset history. The temporal core owns standard
    padding, shared sequence warps and epoch-aware augmentation, while
    SynGraspXL owns membership and geometry.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        SynGraspXL root containing H5Annotation/SynGraspXL_GroundTruth_packed.h5
        and the rendered JPEGs.
    chunk_size : int
        Maximum current target slots per chunk.
    memory_capacity : int
        Maximum earlier visual-history slots from the same continuous track.
    resolution : int, default=256
        Square image size in pixels.
    num_hypotheses : int, default=100
        Number of repeated complete source-MANO GT hypotheses.
    bbox_expansion : float, default=1.5
        Common crop-resize hand-box expansion.
    sequence_augmentor : SingleWarpSequenceAugmentor or None, default=None
        Shared window transform; None uses deterministic crop-resize.
    augmentation_seed : int or None, default=None
        Base RNG seed combined with epoch and chunk index for replay.
    reverse_probability : float, default=0.0
        Probability of traversing a training window backwards.
    history_shortening_probability : float, default=0.0
        Probability of hiding an oldest prefix of real history observations.
    window_shift_radius : int, default=0
        Maximum anchor shift in native source sampling steps.
    stride_probability : float, default=0.0
        Probability of subsampling at an assumed target FPS.
    stride_min_fps : float, default=5.0
        Minimum assumed target FPS, bounded by the source rate/window room.
    fps : float, default=15.0
        Positive finite assumed effective source rate in frames per second.
        An explicit value overrides the default for the experiment.

    ``include_proximity_field`` adds normalized contact targets to current
    frames. ``proximity_thresholds_m`` defaults to ``(0.0, 0.025)`` metres
    in complete-contact, no-contact order.

    See Also
    --------
    SynGraspXLFrameDataset : Single-frame access without a timing assumption.
    """

    def __init__(
        self,
        data_dir: str | Path,
        chunk_size: int,
        memory_capacity: int,
        resolution: int = 256,
        num_hypotheses: int = 100,
        bbox_expansion: float = 1.5,
        sequence_augmentor: SingleWarpSequenceAugmentor | None = None,
        augmentation_seed: int | None = None,
        reverse_probability: float = 0.0,
        history_shortening_probability: float = 0.0,
        window_shift_radius: int = 0,
        stride_probability: float = 0.0,
        stride_min_fps: float = 5.0,
        *,
        fps: float = 15.0,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        source = SynGraspXLFrameDataset(
            data_dir,
            resolution=resolution,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            include_proximity_field=include_proximity_field,
            proximity_thresholds_m=proximity_thresholds_m,
        )
        frames = source.index.frame_indexmap
        super().__init__(
            source,
            frame_indexmap=frames,
            frame_numbers=frames[:, 2],
            continuity_axis=frames[:, 2],
            annotation_indices=source.index.annotation_indices,
            hand_names=np.broadcast_to(np.asarray("right"), (len(source),)),
            view_names=source.index.view_names,
            tracks=source.sequence_frame_indices(),
            sample_valid=np.ones(len(source), dtype=np.bool_),
            mode="train",
            chunk_size=chunk_size,
            memory_capacity=memory_capacity,
            resolution=resolution,
            flip_left_hand=False,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            sequence_augmentor=sequence_augmentor,
            augmentation_seed=augmentation_seed,
            reverse_probability=reverse_probability,
            history_shortening_probability=history_shortening_probability,
            window_shift_radius=window_shift_radius,
            stride_probability=stride_probability,
            stride_min_fps=stride_min_fps,
            fps=fps,
        )
