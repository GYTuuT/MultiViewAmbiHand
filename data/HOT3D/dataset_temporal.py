"""Provide HOT3D temporal chunks per hand after crop-availability filtering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from common.training import SingleWarpAugmentState, SingleWarpSequenceAugmentor

from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import HOT3DFrameDataset

__all__ = ["HOT3DTemporalChunkDataset"]


class HOT3DTemporalChunkDataset(_TemporalChunkDataset):
    """Load official train clips per named hand in virtual crop cameras.

    The source index already keeps only rows where the official export
    emitted the selected hand's virtual crop camera, so tracks follow the
    filtered clip-stream groups. Native Aria frame numbers advance by one
    inside a clip, and the holes left by hand-crop unavailability end
    segments through the shared contiguous split. Current samples retain
    the annotation bits and record both source and crop image exclusion.

    Every image, joint, and root rotation is expressed in the selected
    hand's per-frame, ground-truth-conditioned virtual crop pinhole
    camera. Motion transitions therefore include physical Aria camera
    motion plus the crop camera's re-aiming, and the learned dynamics
    target the input camera frame rather than camera-free hand motion.

    Left observations mirror into right-hand geometry by default and flip
    ``is_right`` to true with the corrected shape basis; ``flip_left_hand``
    false keeps native sides. ``chunk_size`` and ``memory_capacity`` count
    consecutive Aria frames by default. ``num_hypotheses`` repeats GT.
    ``sequence_augmentor`` shares randomness within each history/current
    window; omission gives deterministic crops, and ``augmentation_seed``
    plus ``set_epoch`` controls training replay. ``annotation_h5_path`` and
    ``split_dir`` select the existing annotation layout and the official
    train list; the official export installs no other split.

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
        fps: float = 30.0,
        *,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        source = HOT3DFrameDataset(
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
        frames = source.index.frame_indexmap
        super().__init__(
            source,
            frame_indexmap=frames,
            frame_numbers=frames[:, 2],
            continuity_axis=frames[:, 2],
            annotation_indices=source.index.annotation_indices,
            hand_names=np.broadcast_to(np.asarray(hand_type), (len(source),)),
            view_names=source.index.view_names,
            tracks=source.index.sequence_view_sample_indices,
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
            fps=fps,
        )
        self.index = source.index
        self.reader = source.reader
        self.hand_type = hand_type

    def _assemble_current_frame(
        self, state: SingleWarpAugmentState, record: dict[str, Any]
    ) -> dict[str, Tensor]:
        sample = super()._assemble_current_frame(state, record)
        if self.flip_left_hand:
            sample["is_right"] = torch.tensor(True, dtype=torch.bool)
        return sample
