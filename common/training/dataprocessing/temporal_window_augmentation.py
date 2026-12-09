"""Build dataset-independent temporal-window augmentation plans."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .single_warp_augmentation import (
    SingleWarpAugmentPipeline,
    SingleWarpAugmentState,
    SingleWarpColorOp,
    SingleWarpNoiseOp,
    SingleWarpSpatialOp,
)

__all__ = [
    "TemporalAugmentationMode",
    "TemporalWindowAugmentor",
    "TemporalWindowPlan",
    "build_temporal_window_augmentor",
]


class TemporalAugmentationMode(str, Enum):
    """Identify one mutually exclusive temporal-window transformation."""

    IDENTITY = "identity"
    REVERSE = "reverse"
    LATENCY = "latency"
    STALL = "stall"
    LOW_FPS = "low_fps"
    SPEED_UP = "speed_up"


@dataclass(frozen=True, slots=True)
class TemporalWindowPlan:
    """Describe target and observation selections for one fixed-size window."""

    mode: TemporalAugmentationMode
    target_indices: NDArray[np.int64]
    observation_indices: NDArray[np.int64]
    target_time_s: NDArray[np.float64]
    observation_time_s: NDArray[np.float64]
    observation_new: NDArray[np.bool_]
    time_direction: int


class TemporalWindowAugmentor:
    """Sample physical-time transformations without knowing dataset layout."""

    def __init__(
        self,
        frame_pipeline: SingleWarpAugmentPipeline,
        *,
        latency_range_s: tuple[float, float],
        stall_duration_range_s: tuple[float, float],
        source_rate_scale: float,
        speed_factor: float,
        mode_probabilities: Mapping[TemporalAugmentationMode, float],
    ) -> None:
        latency_lower, latency_upper = latency_range_s
        stall_lower, stall_upper = stall_duration_range_s
        if latency_lower < 0.0 or latency_upper < latency_lower:
            raise ValueError(
                "latency_range_s must be an increasing non-negative range"
            )
        if stall_lower <= 0.0 or stall_upper < stall_lower:
            raise ValueError(
                "stall_duration_range_s must be an increasing positive range"
            )
        if not 0.0 < source_rate_scale <= 1.0:
            raise ValueError("source_rate_scale must be within (0, 1]")
        if speed_factor <= 1.0:
            raise ValueError("speed_factor must be greater than 1")

        modes = tuple(mode_probabilities)
        weights = np.asarray(
            [mode_probabilities[mode] for mode in modes], dtype=np.float64
        )
        if not modes or np.any(weights < 0.0) or float(weights.sum()) <= 0.0:
            raise ValueError("mode_probabilities must contain non-negative mass")

        self.frame_pipeline = frame_pipeline
        self.latency_range_s = latency_range_s
        self.stall_duration_range_s = stall_duration_range_s
        self.source_rate_scale = source_rate_scale
        self.speed_factor = speed_factor
        self._modes = modes
        self._mode_probabilities = weights / weights.sum()
        forward_mask = np.asarray(
            [mode is not TemporalAugmentationMode.REVERSE for mode in modes],
            dtype=np.bool_,
        )
        self._forward_modes = tuple(
            mode for mode in modes if mode is not TemporalAugmentationMode.REVERSE
        )
        forward_weights = self._mode_probabilities[forward_mask]
        self._forward_mode_probabilities = (
            forward_weights / forward_weights.sum()
            if len(forward_weights) and float(forward_weights.sum()) > 0.0
            else forward_weights
        )

    def sample_mode(self, rng: np.random.Generator) -> TemporalAugmentationMode:
        """Sample one temporal mode from the configured categorical mixture."""
        return self._modes[
            int(rng.choice(len(self._modes), p=self._mode_probabilities))
        ]

    def sample_forward_mode(
        self, rng: np.random.Generator
    ) -> TemporalAugmentationMode:
        """Sample a non-reverse mode after track direction is fixed forward."""
        if not self._forward_modes:
            raise ValueError("no forward temporal mode is configured")
        return self._forward_modes[
            int(
                rng.choice(
                    len(self._forward_modes), p=self._forward_mode_probabilities
                )
            )
        ]

    def plan(
        self,
        track_timestamps_s: NDArray[np.floating],
        *,
        window_start: int,
        window_size: int,
        mode: TemporalAugmentationMode,
        rng: np.random.Generator,
    ) -> TemporalWindowPlan:
        """Map one track window to target and causal observation frames."""
        timestamps = np.asarray(track_timestamps_s, dtype=np.float64)
        if timestamps.ndim != 1 or len(timestamps) < window_size:
            raise ValueError("track_timestamps_s must contain one complete window")
        if not np.all(np.isfinite(timestamps)) or np.any(np.diff(timestamps) <= 0.0):
            raise ValueError(
                "track_timestamps_s must be finite and strictly increasing"
            )
        if window_size < 2 or not 0 <= window_start <= len(timestamps) - window_size:
            raise ValueError(
                "window_start and window_size must select a complete window"
            )

        direction = -1 if mode is TemporalAugmentationMode.REVERSE else 1
        directed_indices = (
            np.arange(len(timestamps), dtype=np.int64)
            if direction > 0
            else np.arange(len(timestamps) - 1, -1, -1, dtype=np.int64)
        )
        directed_time = _directed_time(timestamps, directed_indices)
        target_positions = np.arange(
            window_start, window_start + window_size, dtype=np.int64
        )
        actual_mode = mode

        if mode is TemporalAugmentationMode.SPEED_UP:
            speed_positions = _speed_up_positions(
                directed_time,
                window_start=window_start,
                window_size=window_size,
                speed_factor=self.speed_factor,
            )
            if speed_positions is None:
                actual_mode = TemporalAugmentationMode.IDENTITY
            else:
                target_positions = speed_positions

        observation_positions = target_positions.copy()
        if mode is TemporalAugmentationMode.LATENCY:
            latency_s = float(rng.uniform(*self.latency_range_s))
            cutoffs = directed_time[target_positions] - latency_s
            observation_positions = (
                np.searchsorted(
                    directed_time, cutoffs + np.finfo(np.float64).eps, side="right"
                ).astype(np.int64)
                - 1
            )
            observation_positions = np.clip(
                observation_positions, 0, len(directed_time) - 1
            )
        elif mode is TemporalAugmentationMode.STALL:
            stall_slot = int(rng.integers(1, window_size))
            stall_start_s = directed_time[target_positions[stall_slot]]
            stall_end_s = stall_start_s + float(
                rng.uniform(*self.stall_duration_range_s)
            )
            held_position = target_positions[stall_slot - 1]
            stalled = (directed_time[target_positions] >= stall_start_s) & (
                directed_time[target_positions] < stall_end_s
            )
            observation_positions[stalled] = held_position
        elif mode is TemporalAugmentationMode.LOW_FPS:
            observation_positions = _low_fps_positions(
                directed_time,
                target_positions,
                source_rate_scale=self.source_rate_scale,
            )

        target_indices = directed_indices[target_positions]
        observation_indices = directed_indices[observation_positions]
        time_origin = directed_time[target_positions[0]]
        target_time_s = directed_time[target_positions] - time_origin
        observation_time_s = directed_time[observation_positions] - time_origin
        observation_new = np.concatenate(
            [
                np.ones(1, dtype=np.bool_),
                observation_indices[1:] != observation_indices[:-1],
            ]
        )
        return TemporalWindowPlan(
            mode=actual_mode,
            target_indices=_readonly(target_indices, np.int64),
            observation_indices=_readonly(observation_indices, np.int64),
            target_time_s=_readonly(target_time_s, np.float64),
            observation_time_s=_readonly(observation_time_s, np.float64),
            observation_new=_readonly(observation_new, np.bool_),
            time_direction=direction,
        )

    def augment_frames(
        self,
        frames: Sequence[SingleWarpAugmentState],
        observation_keys: Sequence[Hashable],
        *,
        rng: np.random.Generator,
    ) -> list[SingleWarpAugmentState]:
        """Apply shared frame transforms and source-consistent noise."""
        if len(frames) != len(observation_keys):
            raise ValueError("frames and observation_keys must align")
        if not frames:
            return []

        current = [frame.clone(rng=rng) for frame in frames]
        for operation in self.frame_pipeline.ops:
            params = operation.sample(current[0])
            if not params.apply:
                continue
            if isinstance(operation, SingleWarpNoiseOp):
                seeds: dict[Hashable, int] = {}
                next_frames = []
                for frame, key in zip(current, observation_keys, strict=True):
                    seed = seeds.setdefault(key, int(rng.integers(0, 2**32)))
                    next_frames.append(
                        operation.apply(frame, operation.reseed(params, seed))
                    )
                current = next_frames
            else:
                current = [operation.apply(frame, params) for frame in current]
        return current


def build_temporal_window_augmentor(
    *,
    target_size: tuple[int, int],
    bbox_expansion: float,
    latency_range_s: tuple[float, float],
    stall_duration_range_s: tuple[float, float],
    source_rate_scale: float = 0.5,
    speed_factor: float = 2.0,
    mode_probabilities: Mapping[TemporalAugmentationMode, float] | None = None,
    geometric_probability: float = 0.5,
    color_probability: float = 0.5,
    noise_probability: float = 0.2,
) -> TemporalWindowAugmentor:
    """Build the common frame and physical-time augmentation pipeline."""
    if mode_probabilities is None:
        mode_probabilities = {
            TemporalAugmentationMode.IDENTITY: 0.65,
            TemporalAugmentationMode.REVERSE: 0.10,
            TemporalAugmentationMode.LATENCY: 0.10,
            TemporalAugmentationMode.STALL: 0.08,
            TemporalAugmentationMode.LOW_FPS: 0.05,
            TemporalAugmentationMode.SPEED_UP: 0.02,
        }
    frame_pipeline = SingleWarpAugmentPipeline(
        [
            SingleWarpSpatialOp(
                target_size=target_size,
                bbox_expansion=bbox_expansion,
                geometric_probability=geometric_probability,
                scale_range=(0.9, 1.1),
                rotation_factor=0.65,
                translation_factor=0.125,
            ),
            SingleWarpColorOp(
                probability=color_probability,
                hue_shift_strength=0.05,
                saturation_range=(0.85, 1.15),
                brightness_range=(0.85, 1.15),
                contrast_range=(0.9, 1.1),
            ),
            SingleWarpNoiseOp(probability=noise_probability),
        ]
    )
    return TemporalWindowAugmentor(
        frame_pipeline,
        latency_range_s=latency_range_s,
        stall_duration_range_s=stall_duration_range_s,
        source_rate_scale=source_rate_scale,
        speed_factor=speed_factor,
        mode_probabilities=mode_probabilities,
    )


def _directed_time(
    timestamps: NDArray[np.float64], directed_indices: NDArray[np.int64]
) -> NDArray[np.float64]:
    selected = timestamps[directed_indices]
    intervals = np.abs(np.diff(selected))
    return np.concatenate(
        [np.zeros(1, dtype=np.float64), np.cumsum(intervals, dtype=np.float64)]
    )


def _low_fps_positions(
    directed_time: NDArray[np.float64],
    target_positions: NDArray[np.int64],
    *,
    source_rate_scale: float,
) -> NDArray[np.int64]:
    update_period_s = float(np.median(np.diff(directed_time))) / source_rate_scale
    selected = np.empty_like(target_positions)
    last_position = int(target_positions[0])
    selected[0] = last_position
    tolerance = np.finfo(np.float64).eps * max(1.0, update_period_s)
    for slot, target_position in enumerate(target_positions[1:], start=1):
        if (
            directed_time[target_position] - directed_time[last_position]
            >= update_period_s - tolerance
        ):
            last_position = int(target_position)
        selected[slot] = last_position
    return selected


def _speed_up_positions(
    directed_time: NDArray[np.float64],
    *,
    window_start: int,
    window_size: int,
    speed_factor: float,
) -> NDArray[np.int64] | None:
    base_period_s = float(np.median(np.diff(directed_time)))
    desired = directed_time[window_start] + (
        np.arange(window_size, dtype=np.float64) * base_period_s * speed_factor
    )
    if desired[-1] > directed_time[-1]:
        return None

    positions = np.empty(window_size, dtype=np.int64)
    positions[0] = window_start
    for slot in range(1, window_size):
        lower = int(positions[slot - 1]) + 1
        upper = len(directed_time) - (window_size - slot)
        insertion = int(np.searchsorted(directed_time, desired[slot]))
        candidates = np.asarray(
            [max(lower, insertion - 1), max(lower, insertion)], dtype=np.int64
        )
        candidates = np.clip(candidates, lower, upper)
        distances = np.abs(directed_time[candidates] - desired[slot])
        positions[slot] = candidates[int(np.argmin(distances))]
    return positions


def _readonly(array: NDArray[Any], dtype: Any) -> NDArray[Any]:
    result = np.asarray(array, dtype=dtype).copy()
    result.setflags(write=False)
    return result
