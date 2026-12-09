"""Provide HanCo training chunks with fixed background and source-time gaps."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common.training import SingleWarpSequenceAugmentor

from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import HancoFrameDataset
from .dataset_reader_h5 import ImageBackground

__all__ = ["HancoTemporalChunkDataset"]


class HancoTemporalChunkDataset(_TemporalChunkDataset):
    """Load training-only, camera-specific clips in one image background.

    ``img_background`` selects green or homo images of the same annotations;
    it never changes membership or time. ``validated_only=False`` retains
    all stored MANO fits. Enabling it selects manually validated rows through
    the frame index; coverage then describes that selected source view.
    Gaps from either fit availability or validation remain segment boundaries.
    Single-frame segments retain absolute-pose targets but no Motion step.

    By default, ``chunk_size`` and ``memory_capacity`` count consecutive source frames.
    GT repeats along the ``num_hypotheses`` axis without visibility labels.
    Geometry uses source camera metres, natural MANO order and right hands.
    ``sequence_augmentor`` shares parameters across each history/current
    window; omission gives deterministic crop-resize. Training replay uses
    ``augmentation_seed`` and ``set_epoch``. ``annotation_h5_path`` can select
    either existing HDF5 layout. There is no independent evaluation split.
    """

    def __init__(
        self,
        data_dir: str | Path,
        img_background: ImageBackground,
        chunk_size: int,
        memory_capacity: int,
        resolution: int = 256,
        num_hypotheses: int = 100,
        validated_only: bool = False,
        bbox_expansion: float = 1.5,
        annotation_h5_path: str | Path | None = None,
        sequence_augmentor: SingleWarpSequenceAugmentor | None = None,
        augmentation_seed: int | None = None,
        reverse_probability: float = 0.0,
        history_shortening_probability: float = 0.0,
        window_shift_radius: int = 0,
        stride_probability: float = 0.0,
        stride_min_fps: float = 5.0,
        fps: float = 5.0,
    ) -> None:
        source = HancoFrameDataset(
            data_dir,
            img_background,
            resolution=resolution,
            num_hypotheses=num_hypotheses,
            validated_only=validated_only,
            bbox_expansion=bbox_expansion,
            augment_pipeline=(),
            annotation_h5_path=annotation_h5_path,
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
        self.index = source.index
        self.reader = source.reader
        self.img_background = img_background
        self.validated_only = validated_only
