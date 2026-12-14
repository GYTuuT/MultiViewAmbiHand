"""Provide ReInterHand temporal chunks on true-time 5-fps segment timelines."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from common.training import SingleWarpAugmentState, SingleWarpSequenceAugmentor

from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.temporal import _TemporalChunkDataset
from .dataset_frame import ReInterHandFrameDataset
from .dataset_index import ReInterHandDatasetIndex

__all__ = ["ReInterHandTemporalChunkDataset"]


def _orig_frame_positions(
    data_dir: Path, index: ReInterHandDatasetIndex
) -> NDArray[np.int64]:
    """Map each sample's frame to its row in the capture's original list.

    ``frame_list_orig.txt`` holds one frame id per line in capture order,
    before the official export dropped invalid frames; ``frame_list.txt``
    and the packed index are order-preserving subsets of it. A missing
    capture file, a frame absent from the original list, or a duplicate id
    in the original list is an inconsistent raw input and fails
    construction.
    """
    captures: dict[str, tuple[Path, dict[int, int]]] = {}
    positions = np.empty(len(index.frame_indexmap), dtype=np.int64)
    for sample_idx, (seq_idx, _view_idx, frame_idx) in enumerate(
        index.frame_indexmap
    ):
        sequence = str(index.sequence_names[int(seq_idx)])
        capture = sequence.split("/", 1)[0]
        entry = captures.get(capture)
        if entry is None:
            path = data_dir / capture / "frame_list_orig.txt"
            table: dict[int, int] = {}
            for row, frame in enumerate(path.read_text(encoding="utf-8").split()):
                if int(frame) in table:
                    raise ValueError(f"Duplicate frame id {frame} in {path}")
                table[int(frame)] = row
            entry = captures[capture] = (path, table)
        row = entry[1].get(int(frame_idx))
        if row is None:
            raise ValueError(
                f"Frame {int(frame_idx)} of sequence {sequence} is absent "
                f"from {entry[0]}"
            )
        positions[sample_idx] = row
    return positions


def _orig_position_axis(
    tracks: Sequence[NDArray[np.int64]], orig_positions: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Advance one axis position only on an exact six-row original spacing.

    The per-frame relight export samples every sixth valid row of each
    segment's filtered frame list, so consecutive sampled moments sit six
    ``frame_list_orig.txt`` rows apart exactly when the export dropped no
    frame between them; any larger original gap is deleted recording time,
    advances the axis by the gap itself, and the shared contiguous split
    ends the segment there.
    """
    positions = np.zeros(len(orig_positions), dtype=np.int64)
    for track in tracks:
        steps = np.diff(orig_positions[track])
        positions[track] = np.r_[0, np.cumsum(np.where(steps == 6, 1, steps))]
    return positions


class ReInterHandTemporalChunkDataset(_TemporalChunkDataset):
    """Load official train clips per named hand on true-time 5-fps segments.

    Tracks follow the index's capture-segment camera groups; ``hand_type``
    fixes the named hand every sample exposes. Continuity follows each
    frame's row in the capture's ``frame_list_orig.txt``: the export samples
    every sixth valid row of the filtered frame list, so a six-row original
    spacing between neighbours is one 5-fps interval, while a larger gap is
    deleted recording time that ends the segment and resets memory.
    Reported frame numbers stay native and identify the shared physical
    moment across the twenty views.

    Images come from the per-frame ``envmap_per_frame`` relighting, so the
    visual history is deliberately lighting-nonstationary; this interface
    accepts that source characteristic instead of filtering it. No source
    row is excluded, and current ``joint_supervision_valid`` tightens with the row's
    source flags exactly as the frame interface does.

    Left observations mirror into right-hand geometry by default and flip
    ``is_right`` to true with the corrected shape basis; ``flip_left_hand``
    false keeps native sides. ``chunk_size`` and ``memory_capacity`` count
    5-fps sampling intervals. ``num_hypotheses`` repeats GT.
    ``sequence_augmentor`` shares randomness within each history/current
    window; omission gives deterministic crops, and ``augmentation_seed``
    plus ``set_epoch`` controls training replay. ``annotation_h5_path`` and
    ``split_dir`` select the existing annotation layout and official split
    lists. Only the ``train`` split feeds this interface; the official test
    list is benchmark material.

    ``include_proximity_field`` adds normalized contact targets to current
    frames. ``proximity_thresholds_m`` defaults to ``(0.0, 0.025)`` in
    complete-contact, no-contact order.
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
        fps: float = 5.0,
        *,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        source = ReInterHandFrameDataset(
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
        tracks = source.index.sequence_view_sample_indices
        frames = source.index.frame_indexmap
        orig_positions = _orig_frame_positions(Path(data_dir), source.index)
        super().__init__(
            source,
            frame_indexmap=frames,
            frame_numbers=frames[:, 2],
            continuity_axis=_orig_position_axis(tracks, orig_positions),
            annotation_indices=source.index.annotation_indices,
            hand_names=np.broadcast_to(np.asarray(hand_type), (len(source),)),
            view_names=source.index.view_names,
            tracks=tracks,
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
