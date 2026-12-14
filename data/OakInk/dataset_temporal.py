"""Provide OakInk SP2 chunks preserving native image time and hand identity."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from common.training import SingleWarpSequenceAugmentor

from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import OakInkFrameDataset

__all__ = ["OakInkTemporalChunkDataset"]


class OakInkTemporalChunkDataset(_TemporalChunkDataset):
    """Load SP2 train/val/test by sequence, camera and original hand slot.

    Both handover hands may be right hands; ``hand_0`` and ``hand_1`` remain
    separate identities. Source sample indices address frame-dataset pseudo
    rows, while ``ori_ind`` addresses native image rows. ``chunk_metadata``
    retains both identities and original filename frame numbers instead of
    the compressed time positions in the HDF5 index. Missing hand slots and
    source-frame gaps end their corresponding segments.

    Images resolve through the existing PNG-key to JPEG reader mapping.
    ``num_hypotheses`` repeats GT; no visibility labels are manufactured.
    By default, ``chunk_size`` and ``memory_capacity`` count native consecutive frames.
    Train-only ``sequence_augmentor`` parameters replay over history/current;
    omission and evaluation use deterministic crop-resize. Train replay is
    controlled by ``augmentation_seed`` and ``set_epoch``. Exact annotation
    and split roots can be selected with ``annotation_h5_path`` and ``split_dir``.

    ``include_proximity_field`` adds normalized contact targets to current
    frames. ``proximity_thresholds_m`` defaults to ``(0.0, 0.025)`` metres
    in complete-contact, no-contact order.
    """

    def __init__(
        self,
        data_dir: str | Path,
        mode: Literal["train", "val", "test"],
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
        fps: float = 30.0,
        *,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        source = OakInkFrameDataset(
            data_dir,
            mode,
            split_protocol="sp2",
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
        leaf_indices, hand_indices = source.pseudo_frame_table.T
        frames = source.index.frame_indexmap[leaf_indices].copy()
        original_frames = np.asarray(
            [
                int(Path(name).stem.rsplit("_", 1)[1])
                for name in source.index.frame_names
            ],
            dtype=np.int64,
        )
        frames[:, 2] = original_frames[leaf_indices]
        super().__init__(
            source,
            frame_indexmap=frames,
            frame_numbers=frames[:, 2],
            continuity_axis=frames[:, 2],
            annotation_indices=source.index.annotation_indices[leaf_indices],
            hand_names=np.asarray(["hand_0", "hand_1"])[hand_indices],
            view_names=source.index.view_names,
            tracks=source.sequence_frame_indices(),
            sample_valid=np.ones(len(source), dtype=np.bool_),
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
            fps=fps,
        )
        self.index = source.index
        self.reader = source.reader
        self.split_protocol = "sp2"
