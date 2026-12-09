"""Orchestrate candidate, temporal and cross-view side evidence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from common.utils.geometry.camera_models import ProjectionModel

from .association import (
    MAX_GEOMETRIC_JUMP,
    RELIABLE_SCORE,
    CandidateIndex,
    DetectionBatch,
    _select_representatives,
    box_iou,
    build_tracklets,
    correspondence_exists,
    flatten_detections,
    motion_cost,
    partial_assignment,
    unique_correspondences,
)
from .multiview import infer_multiview_votes

if TYPE_CHECKING:
    from ..WiLoRDetector import WiLoRDetections

__all__ = [
    "CandidateIndex",
    "DetectionBatch",
    "EvidenceResult",
    "HandednessEvidence",
    "MAX_GEOMETRIC_JUMP",
    "NativeSegment",
    "RELIABLE_SCORE",
    "SEGMENT_MAX_GAP_S",
    "TIME_TOLERANCE_S",
    "box_iou",
    "build_evidence",
    "correspondence_exists",
]

_MIN_RELIABLE_OBSERVATIONS = 3
_TEMPORAL_VOTE_MIN = 0.4
_MAX_LABEL_FLIP_SPAN_S = 0.3
SEGMENT_MAX_GAP_S = 0.3
TIME_TOLERANCE_S = 1e-10


@dataclass(frozen=True)
class NativeSegment:
    """Describe one uninterrupted native camera segment and its tracklets.

    ``rows`` are sorted original input rows in this segment. Each tracklet
    stores ``(source_row, detection_index)``; it is geometric association
    evidence, not a persistent hand identity.
    """

    rows: NDArray[np.int64]
    tracklets: tuple[tuple[tuple[int, int], ...], ...]


@dataclass(frozen=True)
class HandednessEvidence:
    """Carry per-detection temporal, final and slot-selection side evidence."""

    temporal_votes: NDArray[np.floating]
    final_votes: NDArray[np.floating]
    selection_evidence: NDArray[np.floating]


@dataclass(frozen=True)
class EvidenceResult:
    """Bundle candidate construction and side evidence for box filtering."""

    candidates: CandidateIndex
    handedness: HandednessEvidence
    streams: tuple[tuple[NativeSegment, ...], ...]


def tracklet_vote(
    detections: DetectionBatch,
    evidence: NDArray[np.floating],
    indices: NDArray[np.int64],
) -> float:
    """Aggregate reliable weighted side evidence over one candidate tracklet."""
    reliable = detections.scores[indices] >= RELIABLE_SCORE
    if np.count_nonzero(reliable) >= _MIN_RELIABLE_OBSERVATIONS:
        reliable_ids = indices[reliable]
        vote = float(
            np.average(
                evidence[reliable_ids], weights=detections.scores[reliable_ids]
            )
        )
        if abs(vote) >= _TEMPORAL_VOTE_MIN:
            return vote
    return np.nan


def _correct_short_label_flips(
    detections: DetectionBatch,
    tracklets: tuple[tuple[tuple[int, int], ...], ...],
    group_votes: NDArray[np.floating],
    timestamp_s: NDArray[np.float64],
    final_votes: NDArray[np.floating],
) -> None:
    for tracklet in tracklets:
        rows, ids = np.asarray(tracklet).T
        seconds = timestamp_s[rows]
        direct = np.isfinite(final_votes[ids])
        anchors = final_votes[ids].copy()
        for i in np.flatnonzero(~direct):
            window = (
                np.abs(seconds - seconds[i])
                <= _MAX_LABEL_FLIP_SPAN_S / 2 + TIME_TOLERANCE_S
            )
            anchors[i] = tracklet_vote(detections, group_votes, ids[window])
        anchor_positions = np.flatnonzero(np.isfinite(anchors))
        for i in np.flatnonzero(~direct):
            before, after = (
                anchor_positions[anchor_positions < i],
                anchor_positions[anchor_positions > i],
            )
            if not len(before) or not len(after):
                continue
            first, last = before[-1], after[0]
            if (
                seconds[last] - seconds[first]
                > _MAX_LABEL_FLIP_SPAN_S + TIME_TOLERANCE_S
            ):
                continue
            sign = np.sign(anchors[first])
            if sign == np.sign(anchors[last]) and detections.is_right[ids[i]] != (
                sign > 0
            ):
                final_votes[ids[i]] = sign * min(
                    abs(anchors[first]), abs(anchors[last])
                )


def build_evidence(
    detections: Sequence[WiLoRDetections | None],
    frame_index: NDArray[np.int64],
    timestamp_s: NDArray[np.float64],
    camera_parameters: np.ndarray | None,
    camera_to_reference: np.ndarray | None,
    projection_model: ProjectionModel,
) -> EvidenceResult:
    """Build per-candidate side evidence and native association tracklets.

    Duplicate groups provide the initial side vote. Native tracklets add stable
    temporal evidence, and calibrated simultaneous views can override both when
    their geometric consensus is strong enough. Tracklets are retained for box
    filtering because fill reconciliation needs the same local paths.

    Parameters
    ----------
    detections : sequence of WiLoRDetections or None
        Per-image source-pixel detections. None marks a missing image. Their
        floating dtypes set the working precision of per-view evidence: float32
        unless a detection field is float64.
    frame_index : ndarray
        Shape (N, 3) integer (sequence, camera, native frame) keys.
    timestamp_s : ndarray
        Shape (N,) source seconds, increasing in native order per camera. Time
        gates keep this precision.
    camera_parameters, camera_to_reference : ndarray or None
        Both arrays enable calibrated multi-view consensus; supplying neither
        keeps the uncalibrated path. Pair costs and their 20 px gate use
        float64.
    projection_model : ProjectionModel
        Camera model matching the source-pixel calibration.

    Returns
    -------
    EvidenceResult
        Candidate representatives, side evidence and native stream tracklets.
    """
    batch = flatten_detections(detections)
    dtype = batch.boxes_xyxy.dtype
    representative_ids = []
    group_votes = np.zeros(len(batch.scores), dtype=dtype)
    for start, stop in zip(
        batch.frame_offsets[:-1], batch.frame_offsets[1:], strict=True
    ):
        ids, margins = _select_representatives(batch, int(start), int(stop))
        representative_ids.append(ids)
        group_votes[ids] = margins
    candidate_index = CandidateIndex(
        detections=batch,
        representative_ids=tuple(representative_ids),
        group_votes=group_votes,
    )

    camera_streams: dict[tuple[int, int], list[int]] = {}
    for row, (sequence, camera, _) in enumerate(frame_index):
        camera_streams.setdefault((int(sequence), int(camera)), []).append(row)

    final_votes = np.full(len(batch.scores), np.nan, dtype=dtype)
    temporal_votes = np.full_like(final_votes, np.nan)
    streams = []
    calibrated = camera_parameters is not None and camera_to_reference is not None
    for camera_rows in camera_streams.values():
        rows = np.asarray(camera_rows, dtype=np.int64)
        rows = rows[np.argsort(frame_index[rows, 2], kind="stable")]
        discontinuities = np.flatnonzero(np.diff(frame_index[rows, 2]) != 1) + 1
        segments = []
        for segment in np.split(rows, discontinuities):
            unique_links = [set()]
            assignment_links = [set()]
            for before, after in zip(segment[:-1], segment[1:], strict=True):
                cost = motion_cost(
                    batch, representative_ids[before], representative_ids[after]
                )
                pairs, total = partial_assignment(cost)
                unique_links.append(unique_correspondences(cost, pairs, total))
                if calibrated:
                    assignment_links.append(pairs)
            tracklets = build_tracklets(segment, representative_ids, unique_links)
            segments.append(
                NativeSegment(
                    rows=segment,
                    tracklets=tuple(tuple(tracklet) for tracklet in tracklets),
                )
            )
            if calibrated:
                for tracklet in build_tracklets(
                    segment, representative_ids, assignment_links
                ):
                    ids = np.asarray(
                        [index for _, index in tracklet], dtype=np.int64
                    )
                    temporal_votes[ids] = tracklet_vote(batch, group_votes, ids)
        streams.append(tuple(segments))

    if camera_parameters is not None and camera_to_reference is not None:
        infer_multiview_votes(
            batch,
            frame_index,
            representative_ids,
            group_votes,
            temporal_votes,
            camera_parameters,
            camera_to_reference,
            projection_model,
            final_votes,
        )

    for segments in streams:
        for segment in segments:
            _correct_short_label_flips(
                batch, segment.tracklets, group_votes, timestamp_s, final_votes
            )
    selection_evidence = np.where(np.isfinite(final_votes), final_votes, group_votes)
    return EvidenceResult(
        candidates=candidate_index,
        handedness=HandednessEvidence(
            temporal_votes=temporal_votes,
            final_votes=final_votes,
            selection_evidence=selection_evidence,
        ),
        streams=tuple(streams),
    )
