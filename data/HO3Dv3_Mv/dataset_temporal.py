"""Provide continuous HO3Dv3-Mv train and evaluation chunks."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from common.training import SingleWarpSequenceAugmentor

from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import Ho3dv3MvFrameDataset

__all__ = ["Ho3dv3MvTemporalChunkDataset"]


class Ho3dv3MvTemporalChunkDataset(_TemporalChunkDataset):
    """Load independent Mv splits, breaking tracks at source-frame gaps.

    ``mode`` selects the Mv capture split, including complete MANO supervision
    for ``evaluation``; source image path prefixes are not split authority.
    Each capture/view segment has consecutive source frames. ``num_hypotheses``
    repeats its single GT pose and no visibility field is synthesized.

    ``chunk_size`` current slots and ``memory_capacity`` history slots use the
    common causal contract. ``sequence_augmentor`` applies only in training;
    omission uses deterministic crop-resize. ``augmentation_seed`` plus
    ``set_epoch`` controls training replay. ``annotation_h5_path`` and
    ``split_dir`` override packed GroundTruth and ``splits/HO3Dv3-Mv``.

    ``include_proximity_field`` adds normalized contact targets to current
    frames. ``proximity_thresholds_m`` defaults to ``(0.0, 0.025)`` metres
    in complete-contact, no-contact order.
    """

    def __init__(
        self,
        data_dir: str | Path,
        mode: Literal["train", "evaluation"],
        chunk_size: int,
        memory_capacity: int,
        resolution: int = 256,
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
        fps: float = 30.0,
        *,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        source = Ho3dv3MvFrameDataset(
            data_dir,
            mode,
            resolution=resolution,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            augment_pipeline=(),
            annotation_h5_path=annotation_h5_path,
            split_dir=split_dir,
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
            hand_names=np.broadcast_to(np.asarray("hand"), (len(source),)),
            view_names=source.index.serial_names,
            tracks=source.sequence_frame_indices(),
            sample_valid=np.ones(len(source), dtype=np.bool_),
            mode=mode,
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
        self.index = source.index
        self.reader = source.reader
