"""Provide H2O3D named-hand training chunks over valid physical intervals."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from common.training import SingleWarpAugmentState, SingleWarpSequenceAugmentor

from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import H2O3DTrainFrameDataset

__all__ = ["H2O3DTrainTemporalChunkDataset"]


class H2O3DTrainTemporalChunkDataset(_TemporalChunkDataset):
    """Load official-train hand clips for canonical-right pose and motion.

    ``hand_type`` fixes the original left/right identity for each instance.
    All source joint and pose flags must be valid; an invalid hand ends its
    segment. ``excluded_sample_indices`` retains those frame-source rows for
    ``sample_metadata``. Construction reads the selected hand's derived
    per-row validity vector once without reading RGB. Cropped joint validity
    is computed for these eligible hands and does not remove further targets
    or history observations.

    The index already aligns SHB camera frame offsets. ``frame_indices`` in
    metadata preserves these physical numbers; it does not apply the offset
    again. Each camera's timeline is independent of other cameras' presence.

    Left observations are always mirrored into right-hand geometry. Their
    fixed-left shape basis then uses the right MANO asset, so ``is_right`` is
    true while metadata still says ``left``. Source camera metres, natural
    joint order and official H2O3D fingertip locations are preserved.

    By default, ``chunk_size`` and ``memory_capacity`` count consecutive physical frames;
    ``num_hypotheses`` repeats GT. ``sequence_augmentor`` shares randomness
    within each history/current window; omission gives deterministic crops.
    ``augmentation_seed`` plus ``set_epoch`` controls training replay.
    ``annotation_h5_path`` and ``split_dir`` select the existing annotation
    layout and official split lists. Official evaluation has no full pose GT
    and is not exposed through this supervised training interface.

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
        source = H2O3DTrainFrameDataset(
            data_dir,
            hand_type=hand_type,
            resolution=resolution,
            flip_left_hand=True,
            num_hypotheses=num_hypotheses,
            bbox_expansion=bbox_expansion,
            augment_pipeline=(),
            annotation_h5_path=annotation_h5_path,
            split_dir=split_dir,
            include_proximity_field=include_proximity_field,
            proximity_thresholds_m=proximity_thresholds_m,
        )
        validity = source.reader.read_all_train_hand_validity(hand_type)[
            source.index.annotation_indices
        ]
        frames = source.index.frame_indexmap
        super().__init__(
            source,
            frame_indexmap=frames,
            frame_numbers=frames[:, 2],
            continuity_axis=frames[:, 2],
            annotation_indices=source.index.annotation_indices,
            hand_names=np.broadcast_to(np.asarray(hand_type), (len(source),)),
            view_names=source.index.view_names,
            tracks=source.sequence_frame_indices(),
            sample_valid=validity,
            mode="train",
            chunk_size=chunk_size,
            memory_capacity=memory_capacity,
            resolution=resolution,
            flip_left_hand=True,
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
        sample["is_right"] = torch.tensor(True, dtype=torch.bool)
        return sample
