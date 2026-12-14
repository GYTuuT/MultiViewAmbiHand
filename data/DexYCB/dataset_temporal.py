"""Provide DexYCB temporal chunks with optional AmbiHand supervision."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from common.training import SingleWarpAugmentState, SingleWarpSequenceAugmentor
from common.utils.geometry import RotationCvt

from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import DexycbFrameDataset
from .frame_ops import sample_ambihand_hand_rvc

__all__ = ["DexycbTemporalChunkDataset"]


class DexycbTemporalChunkDataset(_TemporalChunkDataset):
    """Load continuous train/val/test tracks as causal chunks.

    With temporal options disabled, ``chunk_size`` and ``memory_capacity``
    count native consecutive source frames. Every target then occurs once;
    history is right-aligned and strictly earlier. Geometry is canonical-right
    when ``flip_left_hand=True`` while ``is_right`` retains the native MANO
    asset side.

    ``ambihand_mode="pose"`` preserves the existing AmbiHand finger-bank and
    visibility supervision. ``"none"`` repeats GT without reading that subtree.
    ``num_hypotheses`` fixes the target axis in either mode. Train augmentation
    is supplied as one ``sequence_augmentor``; omission and every evaluation
    split use deterministic crop-resize. ``augmentation_seed`` with ``set_epoch``
    controls train replay; evaluation replay is independent of worker and epoch.

    ``annotation_h5_path`` and ``split_dir`` override the packed GroundTruth and
    external splits beneath ``data_dir/H5Annotation``. See the inherited
    ``chunk_metadata``, ``sample_metadata``, ``segment_chunk_indices`` and
    ``coverage`` for source alignment and online evaluation.

    ``include_proximity_field`` adds normalized contact targets to current
    frames. ``proximity_thresholds_m`` defaults to ``(0.0, 0.025)`` in
    complete-contact, no-contact order.
    """

    def __init__(
        self,
        data_dir: str | Path,
        mode: str,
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
        ambihand_mode: Literal["none", "pose"] = "pose",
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
        source = DexycbFrameDataset(
            data_dir,
            mode,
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
            hand_names=np.broadcast_to(np.asarray("hand"), (len(source),)),
            view_names=source.index.serial_names,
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
        self.reader = source.reader
        self.index = source.index
        self.ambihand_mode = ambihand_mode

    def _current_hypotheses(
        self, pose: NDArray[np.float32], frame: dict[str, Any]
    ) -> NDArray[np.float32]:
        multi_pose = super()._current_hypotheses(pose, frame)
        if "hand_multi_rvc" in frame:
            multi_pose[:, 1:] = RotationCvt.rvc_2_rmt(frame["hand_multi_rvc"])
        return multi_pose

    def _assemble_current_frame(
        self, state: SingleWarpAugmentState, record: dict[str, Any]
    ) -> dict[str, Tensor]:
        sample = super()._assemble_current_frame(state, record)
        if self.ambihand_mode != "none":
            sample["joint_vis"] = torch.from_numpy(
                record["frame_data"]["joint_vis"]
            ).bool()
        return sample

    def _current_padding_frame(self, is_right: Tensor) -> dict[str, Tensor]:
        sample = super()._current_padding_frame(is_right)
        if self.ambihand_mode != "none":
            sample["joint_vis"] = torch.zeros(5, 4, dtype=torch.bool)
        return sample

    def _read_current_annotations(
        self, sample_idx: int, rng: np.random.Generator
    ) -> dict[str, Any]:
        if self.ambihand_mode == "none":
            return {}
        annotation_idx = self.index.annotation_index(sample_idx)
        return {
            "joint_vis": self.reader.read_joint_visibility(annotation_idx),
            "hand_multi_rvc": sample_ambihand_hand_rvc(
                self.reader.read_amb_finger_pose(annotation_idx),
                num_hypotheses=self.num_hypotheses,
                rng=rng,
            ),
        }
