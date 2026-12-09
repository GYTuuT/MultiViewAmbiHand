"""Associate single-view detections into duplicate groups and native tracklets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

if TYPE_CHECKING:
    from ..WiLoRDetector import WiLoRDetections

__all__ = [
    "CandidateIndex",
    "DetectionBatch",
    "MAX_GEOMETRIC_JUMP",
    "RELIABLE_SCORE",
    "SIDE_MARGIN",
    "box_iou",
    "build_tracklets",
    "correspondence_exists",
    "flatten_detections",
    "motion_cost",
    "partial_assignment",
    "unique_correspondences",
]

_CANDIDATE_MIN_SCORE = 0.05
RELIABLE_SCORE = 0.3
SIDE_MARGIN = 0.25
MAX_GEOMETRIC_JUMP = 1.5


@dataclass(frozen=True)
class DetectionBatch:
    """Carry flattened WiLoR detections and their input-image offsets.

    Detection arrays keep the concatenation order of non-missing input
    detections. ``frame_offsets`` maps each input image row to its slice in the
    flattened arrays, so candidate addresses remain traceable to the detector
    output.
    """

    boxes_xyxy: np.ndarray
    scores: np.ndarray
    is_right: np.ndarray
    keypoints_xy: np.ndarray
    keypoint_scores: np.ndarray
    frame_offsets: NDArray[np.int64]


@dataclass(frozen=True)
class CandidateIndex:
    """Index one representative detection per duplicate group for each image.

    ``representative_ids[row]`` contains original detection addresses for one
    input image. ``group_votes`` is indexed by original detection and stores
    the signed duplicate-group side evidence; non-representatives remain zero.
    """

    detections: DetectionBatch
    representative_ids: tuple[NDArray[np.int64], ...]
    group_votes: NDArray[np.floating]


def _work_dtype(detections: Sequence[WiLoRDetections | None]) -> np.dtype:
    """Return the working precision implied by the detection arrays.

    The detector emits float32 and callers may supply float64. Integer and
    object fields carry no measurement precision and are excluded.
    """
    dtypes = [
        array.dtype
        for detection in detections
        if detection is not None
        for array in (
            detection.boxes_xyxy,
            detection.scores,
            detection.keypoints_xy,
            detection.keypoint_scores,
        )
    ]
    precision = np.result_type(*dtypes) if dtypes else np.dtype(np.float32)
    return np.dtype(np.float32) if precision.itemsize <= 4 else np.dtype(np.float64)


def flatten_detections(
    detections: Sequence[WiLoRDetections | None],
) -> DetectionBatch:
    """Flatten per-image detections while retaining image boundaries.

    Floating fields share the ``_work_dtype`` of the supplied detections for
    per-view processing.
    """
    counts = np.asarray(
        [len(detection) if detection is not None else 0 for detection in detections],
        dtype=np.int64,
    )
    frame_offsets = np.r_[0, np.cumsum(counts)]
    dtype = _work_dtype(detections)
    nonempty = [detection for detection in detections if detection is not None]
    if nonempty:
        boxes_xyxy = np.concatenate(
            [detection.boxes_xyxy for detection in nonempty], dtype=dtype
        )
        scores = np.concatenate(
            [detection.scores for detection in nonempty], dtype=dtype
        )
        is_right = np.concatenate([detection.is_right for detection in nonempty])
        keypoints_xy = np.concatenate(
            [detection.keypoints_xy for detection in nonempty], dtype=dtype
        )
        keypoint_scores = np.concatenate(
            [detection.keypoint_scores for detection in nonempty], dtype=dtype
        )
    else:
        boxes_xyxy = np.empty((0, 4), dtype=dtype)
        scores = np.empty(0, dtype=dtype)
        is_right = np.empty(0, bool)
        keypoints_xy = np.empty((0, 21, 2), dtype=dtype)
        keypoint_scores = np.empty((0, 21), dtype=dtype)
    return DetectionBatch(
        boxes_xyxy=boxes_xyxy,
        scores=scores,
        is_right=is_right,
        keypoints_xy=keypoints_xy,
        keypoint_scores=keypoint_scores,
        frame_offsets=frame_offsets,
    )


def box_iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the pairwise IoU matrix for source-pixel ``xyxy`` boxes."""
    lower = np.maximum(first[:, None, :2], second[None, :, :2])
    upper = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.prod(np.maximum(upper - lower, 0), axis=-1)
    first_area = np.prod(first[:, 2:] - first[:, :2], axis=-1)
    second_area = np.prod(second[:, 2:] - second[:, :2], axis=-1)
    return intersection / (first_area[:, None] + second_area[None, :] - intersection)


def _joint_distance(
    detections: DetectionBatch, first: int, second: int, scale: np.ndarray
) -> float | None:
    common = (detections.keypoint_scores[first] >= 0.5) & (
        detections.keypoint_scores[second] >= 0.5
    )
    if np.count_nonzero(common) < 6:
        return None
    delta = (
        detections.keypoints_xy[first, common]
        - detections.keypoints_xy[second, common]
    )
    return np.median(np.linalg.norm(delta / scale, axis=-1))


def _select_representatives(
    detections: DetectionBatch, start: int, stop: int
) -> tuple[NDArray[np.int64], NDArray[np.floating]]:
    indices = np.arange(start, stop, dtype=np.int64)
    boxes = detections.boxes_xyxy[indices]
    # Letterbox restoration can clamp a padding-only detection to zero area.
    usable = (detections.scores[indices] >= _CANDIDATE_MIN_SCORE) & np.all(
        boxes[:, 2:] > boxes[:, :2], axis=1
    )
    indices, boxes = indices[usable], boxes[usable]
    if not len(indices):
        return indices, np.empty(0)

    sizes = boxes[:, 2:] - boxes[:, :2]
    center_sums = boxes[:, :2] + boxes[:, 2:]
    min_sizes = np.minimum(sizes[:, None], sizes[None])
    center_delta = (center_sums[:, None] - center_sums[None, :]) / (2 * min_sizes)
    duplicates = (
        (box_iou(boxes, boxes) >= 0.7)
        & (np.linalg.norm(center_delta, axis=-1) <= 0.2)
        & np.all(min_sizes / np.maximum(sizes[:, None], sizes[None]) >= 0.7, axis=-1)
    )
    for first, second in np.argwhere(np.tril(duplicates, k=-1)).tolist():
        distance = _joint_distance(
            detections,
            int(indices[first]),
            int(indices[second]),
            min_sizes[first, second],
        )
        if distance is not None:
            duplicates[first, second] = duplicates[second, first] = distance <= 0.15

    groups: list[list[int]] = []
    for candidate in np.argsort(-detections.scores[indices], kind="stable"):
        for group in groups:
            if duplicates[candidate, group[0]]:
                group.append(int(candidate))
                break
        else:
            groups.append([int(candidate)])
    group_votes = []
    for group in groups:
        group_indices = indices[group]
        scores = detections.scores[group_indices]
        is_right = detections.is_right[group_indices]
        right = max(scores[is_right], default=0.0)
        left = max(scores[~is_right], default=0.0)
        margin = (right - left) / max(right, left)
        group_votes.append(0.0 if abs(margin) < SIDE_MARGIN else margin)
    return indices[[group[0] for group in groups]], np.asarray(
        group_votes, dtype=detections.boxes_xyxy.dtype
    )


def motion_cost(
    detections: DetectionBatch,
    previous: NDArray[np.int64],
    current: NDArray[np.int64],
) -> NDArray[np.floating]:
    """Measure geometric association cost between two representative sets."""
    first_boxes = detections.boxes_xyxy[previous]
    second_boxes = detections.boxes_xyxy[current]
    first_sizes = first_boxes[:, 2:] - first_boxes[:, :2]
    second_sizes = second_boxes[:, 2:] - second_boxes[:, :2]
    scale = np.minimum(first_sizes[:, None], second_sizes[None])
    center_delta = (
        (second_boxes[None, :, :2] + second_boxes[None, :, 2:])
        - (first_boxes[:, None, :2] + first_boxes[:, None, 2:])
    ) / (2 * scale)
    translation = np.linalg.norm(center_delta, axis=-1)
    size_change = np.linalg.norm(
        np.log(second_sizes[None] / first_sizes[:, None]), axis=-1
    )
    cost = (
        0.9 * translation
        + 0.6 * (1 - box_iou(first_boxes, second_boxes))
        + 0.4 * size_change
    )
    for row, first_index in enumerate(previous):
        for column, second_index in enumerate(current):
            distance = _joint_distance(
                detections, second_index, first_index, scale[row, column]
            )
            if distance is not None:
                cost[row, column] += 0.35 * min(float(distance), 2.0)
    cost[(translation > MAX_GEOMETRIC_JUMP) | (size_change > MAX_GEOMETRIC_JUMP)] = (
        np.inf
    )
    return cost * (0.85 / 1.55)


def partial_assignment(
    cost: NDArray[np.floating],
) -> tuple[set[tuple[int, int]], float]:
    """Solve a partial assignment with equal birth and disappearance costs."""
    rows, columns = cost.shape
    augmented = np.full((rows + columns, rows + columns), np.inf, dtype=cost.dtype)
    augmented[:rows, :columns] = cost
    augmented[np.arange(rows), columns + np.arange(rows)] = 0.425
    augmented[rows + np.arange(columns), np.arange(columns)] = 0.425
    augmented[rows:, columns:] = 0
    row, column = linear_sum_assignment(augmented)
    pairs = {
        (int(i), int(j))
        for i, j in zip(row, column, strict=True)
        if i < rows and j < columns
    }
    return pairs, float(augmented[row, column].sum())


def unique_correspondences(
    cost: NDArray[np.floating], pairs: set[tuple[int, int]], best_cost: float
) -> set[tuple[int, int]]:
    """Remove correspondences that can exchange identities at equal cost."""
    ambiguous_rows, ambiguous_columns = set(), set()
    for row, column in sorted(pairs):
        alternative_cost = cost.copy()
        alternative_cost[row, column] = np.inf
        alternative, total = partial_assignment(alternative_cost)
        if max(0.0, total - best_cost) >= 0.05:
            continue
        # Follow the alternating path affected by this edge. A real edge
        # competing solely with unmatched endpoints cannot exchange identities.
        changed = pairs ^ alternative
        changed_rows, changed_columns = {row}, {column}
        while True:
            joined = [
                (i, j)
                for i, j in changed
                if i in changed_rows or j in changed_columns
            ]
            size = len(changed_rows) + len(changed_columns)
            changed_rows.update(i for i, _ in joined)
            changed_columns.update(j for _, j in joined)
            if len(changed_rows) + len(changed_columns) == size:
                break
        if len(changed_rows) + len(changed_columns) > 2:
            ambiguous_rows.update(changed_rows)
            ambiguous_columns.update(changed_columns)
    return {
        (i, j)
        for i, j in pairs
        if i not in ambiguous_rows and j not in ambiguous_columns
    }


def build_tracklets(
    stream: NDArray[np.int64],
    frame_representatives: Sequence[NDArray[np.int64]],
    matches: list[set[tuple[int, int]]],
) -> list[list[tuple[int, int]]]:
    """Link representatives inside one uninterrupted native camera segment."""
    tracklets: list[list[tuple[int, int]]] = []
    previous_tracklets: list[int] = []
    for row, pairs in zip(stream, matches, strict=True):
        inherited = {
            current: previous_tracklets[previous] for previous, current in pairs
        }
        current_tracklets = []
        for index, detection in enumerate(frame_representatives[row]):
            tracklet = inherited.get(index)
            if tracklet is None:
                tracklet = len(tracklets)
                tracklets.append([])
            tracklets[tracklet].append((int(row), int(detection)))
            current_tracklets.append(tracklet)
        previous_tracklets = current_tracklets
    return tracklets


def correspondence_exists(
    detections: DetectionBatch,
    representative_ids: tuple[NDArray[np.int64], ...],
    endpoints: NDArray[np.int64],
    indices: NDArray[np.int64],
) -> bool:
    """Return whether a unique geometric correspondence joins two endpoints."""
    previous, current = (representative_ids[row] for row in endpoints)
    cost = motion_cost(detections, previous, current)
    pairs, total = partial_assignment(cost)
    return any(
        previous[a] == indices[0] and current[b] == indices[1]
        for a, b in unique_correspondences(cost, pairs, total)
    )
