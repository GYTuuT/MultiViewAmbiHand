"""Share causal chunks of contiguous, supervised single-hand observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from common.training import (
    SingleWarpAugmentState,
    SingleWarpSequenceAugmentor,
    build_single_warp_pipeline,
)
from common.utils.geometry import RotationCvt

from .interaction_proximity import empty_interaction_proximity_targets
from .joint_supervision import (
    history_pose_supervision_valid,
    joints_inside_image,
    build_hand_and_joint_masks,
    uncropped_joint_image_support,
)

if TYPE_CHECKING:
    from .frame import _FrameDatasetBase

    type FrameSource = _FrameDatasetBase[Any]

__all__: list[str] = []


@dataclass(frozen=True)
class _ChunkSelection:
    segment_idx: int
    base_start: int
    anchor: int
    direction: int
    source_fps: float
    target_fps: float
    frame_intervals_s: NDArray[np.float64]
    history: NDArray[np.int64]
    current: NDArray[np.int64]
    history_observation_count: int


class _TemporalChunkDataset(Dataset[dict[str, Tensor]]):
    """Load fixed target chunks and bounded, strictly earlier visual prefixes.

    Source sample indices address the composed frame dataset. ``index`` and
    ``reader`` retain their native image-row domains. Source metadata and
    augmentation-free reads belong to the frame source; only temporal layout
    and sequence transformations are shared here. ``continuity_axis`` gives
    each sample's position on the split axis whose consecutive difference is
    one inside a continuous run, so a source may advance several native image
    numbers per interval; ``frame_numbers`` keeps the reported native identity
    either way. Both axes are per-dataset decisions made by the subclass.

    Without temporal augmentation every eligible target appears once. An
    absent or invalid source frame ends a segment. Training can reverse,
    shift or subsample a window within that segment, and shorten
    its visible history without removing history GT. Singleton segments
    remain absolute-pose targets but contribute no Motion transition.

    ``chunk_metadata`` maps chunk outputs back to source identities without
    loading images. ``segment_chunk_indices`` supplies evaluation memory reset
    groups; consume only current images when carrying memory within a group.
    Training samples one augmentation for each full history/current window.

    All temporal options default to disabled and apply only in train mode.
    ``reverse_probability`` flips traversal. ``window_shift_radius`` bounds
    the anchor shift in source sampling intervals. ``fps`` supplies effective
    source rates, either one scalar or a mapping keyed by source sequence ID.
    ``stride_probability`` samples a target rate uniformly in FPS between
    ``stride_min_fps`` and the source rate, restricted by current-window room.
    Slower sources retain their rate. Rounded cumulative sampling positions
    approximate the target rate without interpolation or duplicate frames.
    Current target counts, including tails, stay fixed. History follows the
    same direction and sampling grid. ``history_shortening_probability`` hides a
    random oldest prefix, retaining zero to n-1 of the n real history images.
    Hidden observations keep their GT and their discrete memory slots.
    Temporal selection uses an independent seed/epoch/chunk RNG stream.

    Subclasses own any extra current fields.
    :meth:`_current_hypotheses` builds the current rotation-hypothesis axis,
    and overriding :meth:`_assemble_current_frame` / :meth:`_current_padding_frame` adds
    dataset-specific current fields, whose keys then define the output schema.
    """

    def __init__(
        self,
        frame_dataset: FrameSource,
        *,
        frame_indexmap: NDArray[np.int64],
        frame_numbers: NDArray[np.int64],
        continuity_axis: NDArray[np.int64],
        annotation_indices: NDArray[np.int64],
        hand_names: NDArray[np.str_],
        view_names: Sequence[str],
        tracks: Sequence[NDArray[np.int64]],
        sample_valid: NDArray[np.bool_],
        mode: str,
        chunk_size: int,
        memory_capacity: int,
        resolution: int,
        flip_left_hand: bool,
        num_hypotheses: int,
        bbox_expansion: float,
        sequence_augmentor: SingleWarpSequenceAugmentor | None,
        augmentation_seed: int | None,
        reverse_probability: float = 0.0,
        history_shortening_probability: float = 0.0,
        window_shift_radius: int = 0,
        stride_probability: float = 0.0,
        stride_min_fps: float = 5.0,
        fps: float | Mapping[int, float],
    ) -> None:
        super().__init__()
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if memory_capacity <= 0:
            raise ValueError(
                f"memory_capacity must be positive, got {memory_capacity}"
            )
        if bbox_expansion <= 0.0:
            raise ValueError(
                f"bbox_expansion must be positive, got {bbox_expansion}"
            )
        for name, probability in (
            ("reverse_probability", reverse_probability),
            ("history_shortening_probability", history_shortening_probability),
            ("stride_probability", stride_probability),
        ):
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {probability}")
        if window_shift_radius < 0:
            raise ValueError("window_shift_radius must be nonnegative")
        if not np.isfinite(stride_min_fps) or stride_min_fps <= 0:
            raise ValueError(
                f"stride_min_fps must be finite and positive, got {stride_min_fps}"
            )
        self.frame_dataset = frame_dataset
        self.index = frame_dataset.index
        self.reader = frame_dataset.reader
        self.data_dir = frame_dataset.reader.dataset_root
        self._frame_indexmap = _readonly(frame_indexmap)
        self._frame_numbers = _readonly(frame_numbers)
        self._annotation_indices = _readonly(annotation_indices)
        self._hand_names = _readonly(hand_names)
        self._view_names = tuple(view_names)
        self.excluded_sample_indices = _readonly(np.flatnonzero(~sample_valid))
        self._tracks = _split_contiguous_tracks(
            tracks, _readonly(continuity_axis), sample_valid
        )
        self._segment_fps = _readonly(
            np.asarray(
                [
                    fps[int(frame_indexmap[track[0], 0])]
                    if isinstance(fps, Mapping)
                    else fps
                    for track in self._tracks
                ],
                dtype=np.float64,
            )
        )
        if np.any(~np.isfinite(self._segment_fps) | (self._segment_fps <= 0)):
            raise ValueError(
                "fps must be finite and positive for every source segment"
            )
        self._chunk_track_indices, self._chunk_starts = _build_chunk_layout(
            np.asarray([len(track) for track in self._tracks], dtype=np.int64),
            chunk_size,
        )
        self.mode = mode
        self.chunk_size = chunk_size
        self.memory_capacity = memory_capacity
        self.resolution = resolution
        self.flip_left_hand = flip_left_hand
        self.num_hypotheses = num_hypotheses
        self.augmentation_seed = augmentation_seed
        self.reverse_probability = reverse_probability
        self.history_shortening_probability = history_shortening_probability
        self.window_shift_radius = window_shift_radius
        self.stride_probability = stride_probability
        self.stride_min_fps = stride_min_fps
        self._temporal_augmentation_enabled = mode == "train" and any(
            (
                reverse_probability,
                history_shortening_probability,
                window_shift_radius,
                stride_probability,
            )
        )
        # Capture this stream's seed before workers receive their own seeds so
        # metadata and data loading choose the same source identities.
        self._temporal_seed = (
            int(torch.initial_seed())
            if augmentation_seed is None
            else augmentation_seed
        )
        self._augmentation_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        pipeline = build_single_warp_pipeline(
            target_size=(resolution, resolution),
            bbox_expansion=bbox_expansion,
            geometric_probability=0.0,
            color_probability=0.0,
            noise_probability=0.0,
        )
        self.sequence_augmentor = (
            sequence_augmentor
            if mode == "train" and sequence_augmentor is not None
            else SingleWarpSequenceAugmentor(pipeline)
        )

    def __len__(self) -> int:
        """Return target chunks, including segment tails and singletons."""
        return len(self._chunk_starts)

    def _select_chunk_window(self, chunk_idx: int) -> _ChunkSelection:
        if chunk_idx < 0 or chunk_idx >= len(self):
            raise IndexError(f"chunk_idx {chunk_idx} out of range [0, {len(self)})")
        segment_idx = int(self._chunk_track_indices[chunk_idx])
        start = int(self._chunk_starts[chunk_idx])
        track = self._tracks[segment_idx]
        count = min(self.chunk_size, len(track) - start)
        direction, anchor = 1, start
        source_fps = float(self._segment_fps[segment_idx])
        target_fps = source_fps
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [
                    self._temporal_seed,
                    int(self._augmentation_epoch.item()),
                    2,
                    chunk_idx,
                ]
            )
        )
        if self._temporal_augmentation_enabled:
            direction = -1 if rng.random() < self.reverse_probability else 1
            anchor = start if direction == 1 else start + count - 1
            lower = max(0, anchor - self.window_shift_radius)
            upper = min(len(track) - 1, anchor + self.window_shift_radius)
            if rng.random() < self.stride_probability:
                minimum = min(self.stride_min_fps, source_fps)
                if count > 1:
                    available_span = (
                        len(track) - 1 - lower if direction == 1 else upper
                    )
                    # Fit the ideal current span inside the source segment;
                    # nearest-frame rounding then stays inside it as well.
                    minimum = max(
                        minimum, source_fps * ((count - 1) / available_span)
                    )
                target_fps = float(rng.uniform(minimum, source_fps))
            span = int(np.floor((count - 1) * (source_fps / target_fps) + 0.5))
            lower = max(lower, span if direction == -1 else 0)
            upper = min(
                upper, len(track) - 1 - span if direction == 1 else len(track) - 1
            )
            anchor = int(rng.integers(lower, upper + 1))
        positions = anchor + direction * np.floor(
            np.arange(-self.memory_capacity, count) * (source_fps / target_fps) + 0.5
        ).astype(np.int64)
        history_positions = positions[: self.memory_capacity]
        history_positions = history_positions[
            (history_positions >= 0) & (history_positions < len(track))
        ]
        current_positions = positions[self.memory_capacity :]
        history = track[history_positions]
        current = track[current_positions]
        intervals = (
            np.abs(np.diff(np.r_[history_positions, current_positions])) / source_fps
        )
        visible = len(history)
        if (
            self._temporal_augmentation_enabled
            and visible > 0
            and rng.random() < self.history_shortening_probability
        ):
            visible = int(rng.integers(visible))
        return _ChunkSelection(
            segment_idx,
            start,
            anchor,
            direction,
            source_fps,
            target_fps,
            _readonly(intervals),
            history,
            current,
            visible,
        )

    def sample_metadata(self, sample_indices: NDArray[np.int64]) -> dict[str, Any]:
        """Describe frame-source rows, including excluded hand observations.

        Returned arrays are read-only copies. ``annotation_indices`` addresses
        the native reader; ``hand_names`` disambiguates shared image rows.
        Frame numbers follow the source index: native image numbers or the
        dataset's already aligned physical frame numbers, never timestamps.
        """
        rows = self._frame_indexmap[sample_indices]
        return {
            "sample_indices": _readonly(sample_indices.copy()),
            "annotation_indices": _readonly(
                self._annotation_indices[sample_indices]
            ),
            "frame_indices": _readonly(self._frame_numbers[sample_indices]),
            "hand_names": _readonly(self._hand_names[sample_indices]),
            "sequence_names": tuple(
                self.index.sequence_names[int(i)] for i in rows[:, 0]
            ),
            "view_names": tuple(self._view_names[int(i)] for i in rows[:, 1]),
        }

    def chunk_metadata(self, chunk_idx: int) -> dict[str, Any]:
        """Return this epoch's selected identities; augmented windows reset memory."""
        selected = self._select_chunk_window(chunk_idx)
        return {
            "segment_idx": selected.segment_idx,
            "chunk_start": selected.base_start,
            "window_start": selected.anchor,
            "direction": selected.direction,
            "source_fps": selected.source_fps,
            "target_fps": selected.target_fps,
            "frame_intervals_s": selected.frame_intervals_s,
            "effective_fps": (
                float(
                    len(selected.frame_intervals_s)
                    / selected.frame_intervals_s.sum()
                )
                if len(selected.frame_intervals_s)
                else None
            ),
            "history_observation_count": selected.history_observation_count,
            "reset_memory": self._temporal_augmentation_enabled
            or selected.base_start == 0,
            "history": self.sample_metadata(selected.history),
            "current": self.sample_metadata(selected.current),
        }

    def segment_chunk_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return base-layout groups for unaugmented online evaluation only."""
        offsets = np.r_[
            0,
            np.cumsum(
                np.bincount(self._chunk_track_indices, minlength=len(self._tracks))
            ),
        ]
        return tuple(
            _readonly(np.arange(start, end, dtype=np.int64))
            for start, end in zip(offsets[:-1], offsets[1:], strict=True)
        )

    @property
    def coverage(self) -> dict[str, int]:
        """Count base-layout coverage, before temporal augmentation or sampling."""
        targets = sum(len(track) for track in self._tracks)
        return {
            "source_samples": len(self._annotation_indices),
            "excluded_samples": len(self.excluded_sample_indices),
            "target_frames": targets,
            "segments": len(self._tracks),
            "motion_transitions": targets - len(self._tracks),
            "chunks": len(self),
            "current_padding": len(self) * self.chunk_size - targets,
            "history_padding": int(
                np.maximum(self.memory_capacity - self._chunk_starts, 0).sum()
            ),
        }

    def __getitem__(self, chunk_idx: int) -> dict[str, Tensor]:
        """Return current (C, ...) fields, history (K, ...) fields and chunk ID.

        RGB is float32 CHW in [0, 1]; 3D geometry uses metres in the transformed
        source camera frame. MANO rotations follow parameter order, with the root first.
        Padding uses zero images, identity rotations, false validity
        and ``ori_ind=-1``. ``is_right`` is the source's normalized MANO asset
        side, following each dataset's own mirroring convention. History poses
        are GT targets for Motion, with ``history_pose_supervision_valid``
        marking eligible pose targets.
        ``history_observation_valid`` additionally limits visible history
        images; Motion applies its memory dropout after this availability mask.
        Subclasses can add current fields by producing them in both
        :meth:`_assemble_current_frame` and :meth:`_current_padding_frame`.
        Normalized proximity targets are read for true current rows and
        padded with zeros and false validity when enabled.
        """
        selected = self._select_chunk_window(chunk_idx)
        records, states = self._read_window_frames(
            selected.history,
            selected.current,
            transform_rng=self._item_rng(0, chunk_idx),
            hypothesis_rng=self._item_rng(1, chunk_idx),
        )
        current_start = len(selected.history)
        transformed = self.sequence_augmentor.run(
            states, reference_index=current_start
        )
        history = [
            self._assemble_history_frame(state, record)
            for state, record in zip(
                transformed[:current_start], records[:current_start], strict=True
            )
        ]
        current = [
            self._assemble_current_frame(state, record)
            for state, record in zip(
                transformed[current_start:], records[current_start:], strict=True
            )
        ]
        history_padding = self.memory_capacity - len(history)
        padding = self._current_padding_frame(current[0]["is_right"])
        if self.frame_dataset.interaction_proximity_reader is not None:
            for frame, sample_idx in zip(current, selected.current, strict=True):
                frame.update(
                    self.frame_dataset._read_sample_interaction_proximity_targets(
                        int(sample_idx)
                    )
                )
            padding.update(empty_interaction_proximity_targets())
        sample = {
            "history_" + key: torch.stack(
                [padding[key]] * history_padding + [frame[key] for frame in history]
            )
            for key in ("image", "root_rmt", "hand_rmt")
        }
        sample["history_valid"] = (
            torch.arange(self.memory_capacity) >= history_padding
        )
        sample["history_observation_valid"] = (
            torch.arange(self.memory_capacity)
            >= self.memory_capacity - selected.history_observation_count
        )
        history_pose_valid = torch.zeros_like(sample["history_valid"])
        if history:
            history_pose_valid[history_padding:] = torch.stack(
                [frame["pose_supervision_valid"] for frame in history]
            )
        sample["history_pose_supervision_valid"] = history_pose_valid
        current.extend([padding] * (self.chunk_size - len(current)))
        sample.update(
            {key: torch.stack([frame[key] for frame in current]) for key in padding}
        )
        sample["chunk_idx"] = torch.tensor(chunk_idx, dtype=torch.int64)
        return sample

    def _read_window_frames(
        self,
        history_indices: NDArray[np.int64],
        current_indices: NDArray[np.int64],
        *,
        transform_rng: np.random.Generator,
        hypothesis_rng: np.random.Generator,
    ) -> tuple[list[dict[str, Any]], list[SingleWarpAugmentState]]:
        """Read the ordered history/current observations and attach current-only labels."""
        records: list[dict[str, Any]] = []
        states: list[SingleWarpAugmentState] = []
        for position, sample_idx in enumerate(
            np.concatenate([history_indices, current_indices])
        ):
            frame = self.frame_dataset.fetch_frame_data(int(sample_idx))
            if position >= len(history_indices):
                frame.update(
                    self._read_current_annotations(int(sample_idx), hypothesis_rng)
                )
            pose = np.asarray(
                RotationCvt.rvc_2_rmt(frame["mano_rvc"]), dtype=np.float32
            )
            records.append(
                {
                    "annotation_idx": int(self._annotation_indices[sample_idx]),
                    "frame_data": frame,
                    "pose": pose,
                }
            )
            states.append(
                SingleWarpAugmentState(
                    image=frame["img"],
                    pts2d=frame["joint2d"].copy(),
                    pts3d=frame["joint3d"].copy(),
                    global_rotation=pose[0].copy(),
                    cam_K=frame["camera_K"].copy(),
                    rng=transform_rng,
                )
            )
        return records, states

    def _assemble_history_frame(
        self, state: SingleWarpAugmentState, record: dict[str, Any]
    ) -> dict[str, Tensor]:
        image = state.image
        pose = cast(NDArray[np.float32], record["pose"]).copy()
        pose[0] = cast(NDArray[np.float32], state.global_rotation)
        if self.flip_left_hand and not record["frame_data"]["is_right"]:
            image = cv2.flip(image, 1)
            pose = _mirror_pose(pose)
        root_rmt = torch.from_numpy(pose[:1])
        hand_rmt = torch.from_numpy(pose[1:])
        return {
            "image": torch.from_numpy(np.asarray(image)).permute(2, 0, 1).float()
            / 255.0,
            "root_rmt": root_rmt,
            "hand_rmt": hand_rmt,
            "pose_supervision_valid": history_pose_supervision_valid(
                record["frame_data"], root_rmt, hand_rmt
            ),
        }

    def _assemble_current_frame(
        self, state: SingleWarpAugmentState, record: dict[str, Any]
    ) -> dict[str, Tensor]:
        frame = record["frame_data"]
        sample = self._assemble_history_frame(state, record)
        joint2d = cast(NDArray[np.float32], state.pts2d).copy()
        joint3d = cast(NDArray[np.float32], state.pts3d).copy()
        proj_k = cast(NDArray[np.float32], state.cam_K).copy()
        pose = cast(NDArray[np.float32], record["pose"]).copy()
        pose[0] = cast(NDArray[np.float32], state.global_rotation)
        multi_pose = self._current_hypotheses(pose, frame)
        if self.flip_left_hand and not frame["is_right"]:
            joint2d[:, 0] = self.resolution - 1 - joint2d[:, 0]
            joint3d[:, 0] *= -1
            proj_k[0, 2] = self.resolution - 1 - proj_k[0, 2]
            multi_pose = _mirror_pose(multi_pose)
        sample.update(
            {
                "is_right": torch.tensor(frame["is_right"], dtype=torch.bool),
                "multi_rmt": torch.from_numpy(multi_pose).float(),
                "hand_shape": torch.from_numpy(frame["mano_shape"]).float(),
                "hand_trans": torch.from_numpy(joint3d[0]).float(),
                "root_depth": torch.from_numpy(joint3d[0, 2:]).float(),
                "joint3d": torch.from_numpy(joint3d).float(),
                "joint2d": torch.from_numpy(joint2d).float(),
                "proj_K": torch.from_numpy(proj_k).float(),
                "image_size": torch.tensor(
                    [self.resolution, self.resolution], dtype=torch.float32
                ),
                "ori_ind": torch.tensor(record["annotation_idx"], dtype=torch.int64),
            }
        )
        image_support = uncropped_joint_image_support(
            frame, frame["img"].shape[:2]
        ) & joints_inside_image(joint2d, state.image.shape[:2])
        sample.update(
            build_hand_and_joint_masks(
                sample, frame, sample["proj_K"], image_support
            )
        )
        return sample

    def _current_padding_frame(self, is_right: Tensor) -> dict[str, Tensor]:
        identity = torch.eye(3, dtype=torch.float32)
        pose = identity.expand(16, -1, -1).clone()
        sample = {
            "image": identity.new_zeros(3, self.resolution, self.resolution),
            "is_right": is_right.clone(),
            "joint_supervision_valid": torch.zeros(21, dtype=torch.bool),
            "joint_heatmap_valid": torch.zeros(21, dtype=torch.bool),
            "hand_supervision_valid": torch.tensor(False, dtype=torch.bool),
            "root_rmt": pose[:1],
            "hand_rmt": pose[1:],
            "multi_rmt": pose.unsqueeze(0)
            .expand(self.num_hypotheses, -1, -1, -1)
            .clone(),
            "hand_shape": identity.new_zeros(10),
            "hand_trans": identity.new_zeros(3),
            "root_depth": identity.new_zeros(1),
            "joint3d": identity.new_zeros(21, 3),
            "joint2d": identity.new_zeros(21, 2),
            "proj_K": identity,
            "image_size": torch.tensor(
                [self.resolution, self.resolution], dtype=torch.float32
            ),
            "ori_ind": torch.tensor(-1, dtype=torch.int64),
        }
        return sample

    def set_epoch(self, epoch: int) -> None:
        """Select training randomness, including in persistent loader workers."""
        self._augmentation_epoch.fill_(epoch)

    def _item_rng(self, stream: int, chunk_idx: int) -> np.random.Generator:
        # Evaluation targets, including optional pose banks, are stable across
        # worker assignments and training epoch changes.
        base_seed = self.augmentation_seed
        if base_seed is None:
            base_seed = int(torch.initial_seed()) if self.mode == "train" else 0
        epoch = int(self._augmentation_epoch.item()) if self.mode == "train" else 0
        return np.random.default_rng(
            np.random.SeedSequence([base_seed, epoch, stream, chunk_idx])
        )

    def _current_hypotheses(
        self, pose: NDArray[np.float32], frame: dict[str, Any]
    ) -> NDArray[np.float32]:
        """Build the current rotation-hypothesis axis before mirroring."""
        return np.repeat(pose[None], self.num_hypotheses, axis=0)

    def _read_current_annotations(
        self, sample_idx: int, rng: np.random.Generator
    ) -> dict[str, Any]:
        return {}


def _readonly[T: np.generic](values: NDArray[T]) -> NDArray[T]:
    values = values.view()
    values.setflags(write=False)
    return values


def _mirror_pose(pose: NDArray[np.float32]) -> NDArray[np.float32]:
    vectors = np.asarray(RotationCvt.rmt_2_rvc(pose), dtype=np.float32)
    vectors[..., 1:] *= -1
    return np.asarray(RotationCvt.rvc_2_rmt(vectors), dtype=np.float32)


def _split_contiguous_tracks(
    tracks: Sequence[NDArray[np.int64]],
    continuity_axis: NDArray[np.int64],
    sample_valid: NDArray[np.bool_],
) -> tuple[NDArray[np.int64], ...]:
    segments = []
    for track in tracks:
        selected = track[sample_valid[track]]
        if len(selected):
            breaks = np.flatnonzero(np.diff(continuity_axis[selected]) != 1) + 1
            segments.extend(_readonly(part) for part in np.split(selected, breaks))
    return tuple(segments)


def _build_chunk_layout(
    track_lengths: NDArray[np.int64], chunk_size: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return the segment owner and target start of every non-overlap chunk."""
    counts = (track_lengths + chunk_size - 1) // chunk_size
    owners = np.repeat(np.arange(len(track_lengths), dtype=np.int64), counts)
    starts = (
        np.concatenate(
            [np.arange(count, dtype=np.int64) * chunk_size for count in counts]
        )
        if len(track_lengths)
        else np.empty(0, dtype=np.int64)
    )
    return _readonly(owners), _readonly(starts)
