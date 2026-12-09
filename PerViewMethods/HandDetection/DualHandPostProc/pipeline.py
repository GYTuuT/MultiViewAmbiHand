"""Coordinate offline dual-hand bbox post-processing stages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from common.utils.geometry.camera_models import PinholeCamera, ProjectionModel

from .boxes import (
    DualHandBoxResult,
    filter_side_stream,
    resolve_fill_conflicts,
    select_slot_observations,
)
from .evidence import build_evidence

if TYPE_CHECKING:
    from ..WiLoRDetector import WiLoRDetections

__all__ = ["postprocess_dual_hand_detections"]


def postprocess_dual_hand_detections(
    detections: Sequence[WiLoRDetections | None],
    frame_index: ArrayLike,
    timestamp_s: ArrayLike,
    image_size_hw: ArrayLike,
    *,
    camera_parameters: np.ndarray | None = None,
    camera_to_reference: np.ndarray | None = None,
    projection_model: ProjectionModel = PinholeCamera,
    min_score: float = 0.10,
    smooth: bool = True,
    max_gap_s: float = 0.30,
) -> DualHandBoxResult:
    """Select and filter at most one left and one right bbox per source image.

    Geometric duplicate groups and optional calibrated correspondence decide
    how detector candidates vote for a side. Temporal correction can use future
    observations. Each slot accepts its best current candidate before RTS
    smoothing and short-gap interpolation, so track history cannot veto a
    qualified observation.

    Parameters
    ----------
    detections : sequence of WiLoRDetections or None
        One detector result per image, with unexpanded source-pixel boxes and
        same-order keypoints. Empty results mean no detections in an available
        image. None marks an absent image and cannot receive a box. Original
        candidates and labels remain unchanged. Their floating dtypes set the
        working precision of floating results and per-view geometry: float32
        unless a detection field is float64.
    frame_index : array_like
        Shape (N, 3). Integer (sequence, camera, native frame) per input row.
        Each key identifies one image. Equal sequence and native frame identify
        simultaneous views. Native frame jumps split each camera's timeline.
    timestamp_s : array_like
        Shape (N,). Source seconds, increasing in native frame order within
        each contiguous camera stream. Converted to float64; time gates keep
        that precision.
    image_size_hw : array_like
        Shape (N, 2). Height and width in the same pixel space as detections.
    camera_parameters, camera_to_reference : ndarray or None, optional
        Supply both to enable calibrated handedness consensus. Camera-indexed
        matrices (V, 3, 3) for pinhole, or (V, 6) native parameters for Double
        Sphere. Transforms (V, 4, 4) map optical camera coordinates into a
        shared reference frame with a common length unit.
    projection_model : ProjectionModel, default=PinholeCamera
        Use PinholeCamera for pinhole pixels or DoubleSphereCamera for native
        Double Sphere pixels. Only affects calibrated consensus.
    min_score : float, default=0.10
        Minimum score to accept a representative as a current observation.
        Candidate grouping has a fixed detector score floor of 0.05.
    smooth : bool, default=True
        Use RTS boxes for observations where the smoothed box intersects the
        image. The original accepted box remains available.
    max_gap_s : float, default=0.30
        Maximum endpoint separation for an interior fill, in seconds. Zero
        disables filling. The reference geometric segment limit is 0.30 s.

    Returns
    -------
    DualHandBoxResult
        CPU NumPy results in input row order, with left and right slots.
        Floating arrays use the detection working precision.

    Raises
    ------
    ValueError
        If only one of the two calibration arrays is supplied.
    """
    if (camera_parameters is None) != (camera_to_reference is None):
        raise ValueError(
            "camera_parameters and camera_to_reference must be supplied together"
        )
    count = len(detections)
    keys = np.asarray(frame_index, dtype=np.int64).reshape(count, 3)
    seconds = np.asarray(timestamp_s, dtype=np.float64).reshape(count)
    sizes_hw = np.asarray(image_size_hw).reshape(count, 2)
    image_present = np.asarray(
        [detection is not None for detection in detections], dtype=bool
    )
    evidence = build_evidence(
        detections,
        keys,
        seconds,
        camera_parameters,
        camera_to_reference,
        projection_model,
    )
    batch = evidence.candidates.detections
    work_dtype = batch.boxes_xyxy.dtype
    offsets = batch.frame_offsets
    result = DualHandBoxResult(
        valid=np.zeros((count, 2), dtype=bool),
        bbox_xyxy=np.full((count, 2, 4), np.nan, dtype=work_dtype),
        raw_bbox_xyxy=np.full((count, 2, 4), np.nan, dtype=work_dtype),
        bbox_source=np.full((count, 2), "missing", dtype=object),
        bbox_confidence=np.full((count, 2), np.nan, dtype=work_dtype),
        detection_index=np.full((count, 2), -1, dtype=np.int64),
        interpolation_endpoint_rows=np.full((count, 2, 2), -1, dtype=np.int64),
        segment_id=np.full((count, 2), -1, dtype=np.int64),
        bbox_state_covariance=np.full((count, 2, 4, 4), np.nan, dtype=work_dtype),
        reason=np.full((count, 2), "no_detection", dtype=object),
        candidate_handedness_vote=tuple(
            evidence.handedness.final_votes[start:stop]
            for start, stop in zip(offsets[:-1], offsets[1:], strict=True)
        ),
    )
    selected_detection_ids = select_slot_observations(
        result,
        batch,
        evidence.candidates.representative_ids,
        evidence.handedness.selection_evidence,
        sizes_hw,
        image_present,
        min_score,
    )
    observed_rows, observed_sides = np.nonzero(selected_detection_ids >= 0)
    result.detection_index[observed_rows, observed_sides] = (
        selected_detection_ids[observed_rows, observed_sides]
        - offsets[observed_rows]
    )

    for stream in evidence.streams:
        next_segment_id = 0
        for segment in stream:
            next_segment_id = filter_side_stream(
                result,
                batch,
                segment.rows,
                selected_detection_ids,
                seconds,
                sizes_hw,
                image_present,
                smooth,
                max_gap_s,
                next_segment_id,
            )
            resolve_fill_conflicts(
                result,
                batch,
                segment.rows,
                evidence.candidates.representative_ids,
                segment.tracklets,
                selected_detection_ids,
            )
    return result
