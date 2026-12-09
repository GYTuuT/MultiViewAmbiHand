"""Select, smooth and reconcile dual-hand bbox observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .association import (
    MAX_GEOMETRIC_JUMP,
    RELIABLE_SCORE,
    DetectionBatch,
    box_iou,
    correspondence_exists,
)
from .evidence import SEGMENT_MAX_GAP_S, TIME_TOLERANCE_S

__all__ = ["DualHandBoxResult", "filter_side_stream", "resolve_fill_conflicts"]

_FILL_CONFLICT_IOU = 0.5
_MAX_FILL_CENTER_STD_RATIO = 0.25


@dataclass(frozen=True)
class DualHandBoxResult:
    """Carry source-aligned bbox results in fixed left, right slot order.

    Keeping source geometry and provenance together lets a caller use the
    filtered box while tracing any observation back to the detector output.
    Floating arrays use the working precision of the detection inputs: float32
    unless a detection field is float64.

    Attributes
    ----------
    valid : ndarray
        Boolean mask, shape (N, 2).
    bbox_xyxy, raw_bbox_xyxy : ndarray
        Final and original boxes in source pixels, shape (N, 2, 4). Missing
        geometry is NaN. Only observed slots have an original box.
    bbox_source : ndarray
        Shape (N, 2). Each slot is `observed`, `observed_smoothed`,
        `interpolated` or `missing`.
    bbox_confidence : ndarray
        Detector score or decayed endpoint score, shape (N, 2). Missing
        slots are NaN. The scores express evidence for bbox selection.
    detection_index : ndarray
        Int64 index into that image's original candidates, shape (N, 2).
        Interpolated and missing slots have index -1.
    interpolation_endpoint_rows : ndarray
        Int64 input row indices for the two interpolation endpoints,
        shape (N, 2, 2). Unproposed fills have endpoints [-1, -1]. Rejected
        cross-slot fills retain their proposed endpoints for diagnosis.
    segment_id : ndarray
        Int64 local geometric segment label, shape (N, 2), unique across
        slots within a sequence and camera. Missing slots have ID -1.
    bbox_state_covariance : ndarray
        RTS covariance for (cx_px, cy_px, log_width, log_height), shape
        (N, 2, 4, 4). Rows outside an RTS window are NaN.
    reason : ndarray
        Acceptance, interpolation or rejection reason, shape (N, 2).
    candidate_handedness_vote : tuple of ndarray
        Final correction votes indexed by image row and original candidate.
        Positive means right, negative means left, and NaN means no final
        vote. Duplicate-group evidence can still assign a side without a vote.
    """

    valid: NDArray[np.bool_]
    bbox_xyxy: NDArray[np.floating]
    raw_bbox_xyxy: NDArray[np.floating]
    bbox_source: np.ndarray
    bbox_confidence: NDArray[np.floating]
    detection_index: NDArray[np.int64]
    interpolation_endpoint_rows: NDArray[np.int64]
    segment_id: NDArray[np.int64]
    bbox_state_covariance: NDArray[np.floating]
    reason: np.ndarray
    candidate_handedness_vote: tuple[NDArray[np.floating], ...]


def box_measurement(box_xyxy: np.ndarray) -> np.ndarray:
    """Convert one source-pixel box to center and log-size coordinates."""
    center = (box_xyxy[:2] + box_xyxy[2:]) / 2
    return np.r_[center, np.log(box_xyxy[2:] - box_xyxy[:2])]


def measurement_noise(size_wh: np.ndarray) -> np.ndarray:
    """Return the center and log-size measurement covariance for one size."""
    deviations = np.array([*(0.02 * size_wh), 0.2, 0.2], dtype=size_wh.dtype)
    return np.diag(np.square(deviations))


def smooth_boxes_rts(
    seconds: np.ndarray,
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    observed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth box centers and log sizes with an eight-state CV model.

    Timestamp differences are converted to the box precision, so ``seconds``
    may keep its source dtype.
    """
    dtype = boxes_xyxy.dtype
    size_wh = boxes_xyxy[0, 2:] - boxes_xyxy[0, :2]
    scale = np.sqrt(np.prod(size_wh))
    mean = np.r_[box_measurement(boxes_xyxy[0]), np.zeros(4, dtype=dtype)]
    covariance = np.zeros((8, 8), dtype=dtype)
    covariance[:4, :4] = measurement_noise(size_wh)
    covariance[4:, 4:] = np.diag(
        np.square(np.array([2 * scale, 2 * scale, 0.5, 0.5], dtype=dtype))
    )
    means, covariances = [mean], [covariance]
    predictions, predicted_covariances, transitions = [], [], []

    for step, dt in enumerate(np.diff(seconds), start=1):
        dt = float(dt)
        transition = np.eye(8, dtype=dtype)
        transition[:4, 4:] = dt * np.eye(4, dtype=dtype)
        scale = np.sqrt(np.prod(size_wh))
        diffusion = np.diag(
            np.square(np.array([2.0 * scale, 2.0 * scale, 0.6, 0.6], dtype=dtype))
        )
        process_noise = np.block(
            [
                [dt**3 / 3 * diffusion, dt**2 / 2 * diffusion],
                [dt**2 / 2 * diffusion, dt * diffusion],
            ]
        )
        mean = transition @ mean
        covariance = transition @ covariance @ transition.T + process_noise
        transitions.append(transition)
        predictions.append(mean)
        predicted_covariances.append(covariance)
        if observed[step]:
            box_noise = measurement_noise(size_wh)
            if scores[step] < RELIABLE_SCORE:
                box_noise *= 4
            gain = np.linalg.solve(
                covariance[:4, :4] + box_noise, covariance[:4, :]
            ).T
            box = boxes_xyxy[step]
            mean = mean + gain @ (box_measurement(box) - mean[:4])
            residual_map = np.eye(8, dtype=dtype)
            residual_map[:, :4] -= gain
            updated = (
                residual_map @ covariance @ residual_map.T
                + gain @ box_noise @ gain.T
            )
            covariance = (updated + updated.T) / 2
            size_wh = box[2:] - box[:2]
        means.append(mean)
        covariances.append(covariance)

    means = np.asarray(means)
    covariances = np.asarray(covariances)
    for step in range(len(seconds) - 2, -1, -1):
        gain = np.linalg.solve(
            predicted_covariances[step], (covariances[step] @ transitions[step].T).T
        ).T
        means[step] += gain @ (means[step + 1] - predictions[step])
        updated = (
            covariances[step]
            + gain @ (covariances[step + 1] - predicted_covariances[step]) @ gain.T
        )
        covariances[step] = (updated + updated.T) / 2
    centers = means[:, :2]
    half_sizes = np.exp(means[:, 2:4]) / 2
    return np.c_[centers - half_sizes, centers + half_sizes], covariances[:, :4, :4]


def image_intersects(
    boxes_xyxy: np.ndarray, image_size_hw: np.ndarray
) -> np.ndarray:
    """Return whether each ``xyxy`` box has positive area inside its image."""
    return np.all(
        np.minimum(boxes_xyxy[..., 2:], image_size_hw[..., ::-1])
        > np.maximum(boxes_xyxy[..., :2], 0),
        axis=-1,
    )


def select_slot_observations(
    result: DualHandBoxResult,
    detections: DetectionBatch,
    representative_ids: tuple[NDArray[np.int64], ...],
    side_evidence: NDArray[np.floating],
    image_size_hw: np.ndarray,
    image_present: NDArray[np.bool_],
    min_score: float,
) -> NDArray[np.int64]:
    """Select the best current representative independently for each slot."""
    selected_detection_ids = np.full(result.valid.shape, -1, dtype=np.int64)
    for row, indices in enumerate(representative_ids):
        if not image_present[row]:
            result.reason[row] = "missing_image"
            continue
        sides = np.where(
            side_evidence[indices] != 0,
            side_evidence[indices] > 0,
            detections.is_right[indices],
        )
        for side in range(2):
            eligible = indices[sides == side]
            if not len(eligible):
                if len(result.candidate_handedness_vote[row]):
                    result.reason[row, side] = "no_same_hand_candidate"
                continue
            eligible = eligible[detections.scores[eligible] >= min_score]
            if not len(eligible):
                result.reason[row, side] = "below_score_threshold"
                continue
            intersects = image_intersects(
                detections.boxes_xyxy[eligible], image_size_hw[row]
            )
            eligible = eligible[intersects]
            if not len(eligible):
                result.reason[row, side] = "outside_image"
                continue
            index = eligible[np.argmax(detections.scores[eligible])]
            selected_detection_ids[row, side] = index
            result.valid[row, side] = True
            result.bbox_source[row, side] = "observed"
            result.reason[row, side] = "selected"
            result.bbox_confidence[row, side] = detections.scores[index]
            result.bbox_xyxy[row, side] = result.raw_bbox_xyxy[row, side] = (
                detections.boxes_xyxy[index]
            )
    return selected_detection_ids


def split_geometric_segments(
    detections: DetectionBatch,
    selected_detection_ids: NDArray[np.int64],
    seconds: np.ndarray,
):
    """Yield observed timelines separated by time, center or size jumps."""
    observed = np.flatnonzero(selected_detection_ids >= 0)
    boxes = detections.boxes_xyxy[selected_detection_ids[observed]]
    sizes = boxes[:, 2:] - boxes[:, :2]
    center_sums = boxes[:, :2] + boxes[:, 2:]
    center_jump = np.linalg.norm(
        (center_sums[:-1] - center_sums[1:])
        / (2 * np.minimum(sizes[:-1], sizes[1:])),
        axis=1,
    )
    size_jump = np.linalg.norm(np.log(sizes[1:] / sizes[:-1]), axis=1)
    cuts = (
        (np.diff(seconds[observed]) > SEGMENT_MAX_GAP_S + TIME_TOLERANCE_S)
        | (center_jump > MAX_GEOMETRIC_JUMP)
        | (size_jump > MAX_GEOMETRIC_JUMP)
    )
    if len(observed):
        yield from np.split(observed, np.flatnonzero(cuts) + 1)


def clear_fill(result: DualHandBoxResult, row: int, side: int, reason: str) -> None:
    """Remove one interpolation while retaining its diagnostic endpoints."""
    result.valid[row, side] = False
    result.bbox_xyxy[row, side] = np.nan
    result.bbox_source[row, side] = "missing"
    result.segment_id[row, side] = -1
    result.bbox_confidence[row, side] = np.nan
    result.reason[row, side] = reason


def filter_side_stream(
    result: DualHandBoxResult,
    detections: DetectionBatch,
    rows: NDArray[np.int64],
    selected_detection_ids: NDArray[np.int64],
    seconds: np.ndarray,
    image_size_hw: np.ndarray,
    image_present: NDArray[np.bool_],
    smooth: bool,
    max_gap_s: float,
    next_segment_id: int,
) -> int:
    """Apply RTS smoothing and interior gap filling to one native segment."""
    stream_seconds = seconds[rows]
    for side in range(2):
        indices = selected_detection_ids[rows, side]
        for observed_indices in split_geometric_segments(
            detections, indices, stream_seconds
        ):
            observed_rows = rows[observed_indices]
            result.segment_id[observed_rows, side] = next_segment_id
            next_segment_id += 1
            if not smooth and max_gap_s <= 0:
                continue
            timeline = slice(observed_indices[0], observed_indices[-1] + 1)
            active_rows = rows[timeline]
            observed = indices[timeline] >= 0
            boxes, covariance = smooth_boxes_rts(
                stream_seconds[timeline],
                result.raw_bbox_xyxy[active_rows, side],
                result.bbox_confidence[active_rows, side],
                observed,
            )
            result.bbox_state_covariance[active_rows, side] = covariance
            intersects = image_intersects(boxes, image_size_hw[active_rows])
            if smooth:
                replace = observed & intersects
                result.bbox_xyxy[active_rows[replace], side] = boxes[replace]
                result.bbox_source[active_rows[replace], side] = "observed_smoothed"

            if max_gap_s <= 0:
                continue
            center_std = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2)[:, :2])
            size_wh = boxes[:, 2:] - boxes[:, :2]
            usable = intersects & np.all(
                center_std / size_wh <= _MAX_FILL_CENTER_STD_RATIO, axis=1
            )
            for step in np.flatnonzero(
                ~observed & usable & image_present[active_rows]
            ):
                row = active_rows[step]
                right_endpoint = np.searchsorted(
                    observed_indices, timeline.start + step
                )
                before, after = observed_rows[
                    right_endpoint - 1 : right_endpoint + 1
                ]
                gap_s = seconds[after] - seconds[before]
                if gap_s > max_gap_s + TIME_TOLERANCE_S:
                    continue
                result.valid[row, side] = True
                result.bbox_xyxy[row, side] = boxes[step]
                result.bbox_source[row, side] = "interpolated"
                result.segment_id[row, side] = next_segment_id - 1
                result.interpolation_endpoint_rows[row, side] = before, after
                result.bbox_confidence[row, side] = min(
                    result.bbox_confidence[before, side],
                    result.bbox_confidence[after, side],
                ) * np.exp(-gap_s / max_gap_s)
                result.reason[row, side] = "short_gap_between_observations"
    return next_segment_id


def resolve_fill_conflicts(
    result: DualHandBoxResult,
    detections: DetectionBatch,
    rows: NDArray[np.int64],
    representative_ids: tuple[NDArray[np.int64], ...],
    tracklets: tuple[tuple[tuple[int, int], ...], ...],
    selected_detection_ids: NDArray[np.int64],
) -> None:
    """Cancel interpolations that lack a distinct second-hand path."""
    filled = result.bbox_source[rows] == "interpolated"
    conflicts = result.valid[rows].all(axis=1) & filled.any(axis=1)
    if not conflicts.any():
        return
    path_at = [dict(tracklet) for tracklet in tracklets]
    path_of = {
        index: number
        for number, tracklet in enumerate(tracklets)
        for _, index in tracklet
    }
    for step in np.flatnonzero(conflicts):
        row = rows[step]
        boxes = result.bbox_xyxy[row]
        overlap = box_iou(boxes[:1], boxes[1:])[0, 0]
        if filled[step].all():
            endpoints = result.interpolation_endpoint_rows[row]
            left_ids = selected_detection_ids[endpoints[0], 0]
            right_ids = selected_detection_ids[endpoints[1], 1]
            if len({path_of[index] for index in (*left_ids, *right_ids)}) == 1:
                confidence = result.bbox_confidence[row].copy()
                for side in np.flatnonzero(confidence <= confidence[::-1]):
                    clear_fill(
                        result, row, int(side), "same_hand_interpolation_conflict"
                    )
                continue
            distinct = (
                np.array_equal(endpoints[0], endpoints[1])
                and correspondence_exists(
                    detections, representative_ids, endpoints[0], left_ids
                )
                and correspondence_exists(
                    detections, representative_ids, endpoints[1], right_ids
                )
            )
            if not distinct and overlap >= _FILL_CONFLICT_IOU:
                for side in range(2):
                    clear_fill(result, row, side, "uncertain_bimanual_interpolation")
            continue

        fill_side = int(filled[step, 1])
        endpoints = result.interpolation_endpoint_rows[row, fill_side]
        indices = selected_detection_ids[endpoints, fill_side]
        observed_path = path_of[selected_detection_ids[row, 1 - fill_side]]
        if all(path_of[index] == observed_path for index in indices):
            clear_fill(result, row, fill_side, "same_hand_observed_in_other_slot")
        elif overlap >= _FILL_CONFLICT_IOU:
            other_path = path_at[observed_path]
            distinct = all(
                endpoint in other_path and other_path[endpoint] != index
                for endpoint, index in zip(endpoints, indices, strict=True)
            ) and correspondence_exists(
                detections, representative_ids, endpoints, indices
            )
            if not distinct:
                clear_fill(
                    result, row, fill_side, "uncertain_second_hand_interpolation"
                )
