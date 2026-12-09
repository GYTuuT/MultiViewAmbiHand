"""Migrate ZED plus two RealSense RGB recordings into frozen four-view groups."""

import os
import sys

sys.path.insert(0, os.getcwd())

import csv
import json
import logging
import multiprocessing
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from data.CustomMultiview.dataset_reader import CustomMultiviewsDataReader
from data.CustomMultiview.io._capture_images import copy_verified_jpeg
from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["prepare_group", "validate_group"]

_LOG = logging.getLogger(__name__)
_CAMERAS = ("zed_left", "zed_right", "rs_1", "rs_2")
_FRAME_FIELDS = (
    "frame_idx",
    "camera_name",
    "relative_path",
    "source_frame_id",
    "source_relative_path",
    "capture_frame_id",
    "host_monotonic_ns",
    "anchor_host_monotonic_ns",
    "device_timestamp_ms",
    "timestamp_domain",
    "device_frame_number",
    "device_gap",
)


def _write_csv(path: Path, fields, rows) -> None:
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_streams(source: Path) -> dict[str, list[dict[str, str]]]:
    streams = {}
    expected_paths = set()
    for stream in ("zed", "rs_1", "rs_2"):
        with (source / "timestamps" / f"{stream}.csv").open(newline="") as handle:
            rows = sorted(csv.DictReader(handle), key=lambda r: int(r["frame_id"]))
        ids = [int(r["frame_id"]) for r in rows]
        times = [int(r["host_monotonic_ns"]) for r in rows]
        # Duplicate addresses and reordered clocks would silently change matching.
        if len(ids) != len(set(ids)) or any(
            b <= a for a, b in zip(times, times[1:], strict=False)
        ):
            raise ValueError(
                f"Duplicate frame ID or non-increasing host clock: {stream}"
            )
        for row in rows:
            if row["saved"] != "1" or row["error"]:
                continue
            cameras = _CAMERAS[:2] if stream == "zed" else (stream,)
            paths = row["filename"].split(";")
            declared = [f"{c}/{int(row['frame_id']):06d}.jpg" for c in cameras]
            if paths != declared:
                raise ValueError(f"Frame/image identity disagrees: {stream} {row}")
            expected_paths.update(paths)
        streams[stream] = rows
    actual_paths = {
        p.relative_to(source).as_posix()
        for camera in _CAMERAS
        for p in (source / camera).glob("*.jpg")
    }
    if expected_paths != actual_paths:
        raise ValueError(f"Saved frame table and source JPEG files differ: {source}")
    return streams


def _pair_cost(pair, host: int) -> tuple[int, int, int, int]:
    a, b = (int(r["host_monotonic_ns"]) for r in pair)
    return (
        max(host, a, b) - min(host, a, b),
        abs(a - host) + abs(b - host),
        int(pair[0]["frame_id"]),
        int(pair[1]["frame_id"]),
    )


def _pair_frames(
    streams: dict[str, list[dict[str, str]]], max_host_span_ns: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int]]:
    usable = {
        name: [r for r in rows if r["saved"] == "1" and not r["error"]]
        for name, rows in streams.items()
    }
    anchors = usable["zed"]
    times = np.asarray([int(r["host_monotonic_ns"]) for r in anchors], np.int64)
    buckets: dict[str, dict[int, list[dict[str, str]]]] = {}
    reasons = {
        (name, r["frame_id"]): "not_saved_or_source_error"
        if r["saved"] != "1" or r["error"]
        else "competing_candidate"
        for name, rows in streams.items()
        for r in rows
    }
    for name in ("rs_1", "rs_2"):
        assigned: dict[int, list[dict[str, str]]] = {}
        for row in usable[name]:
            host = int(row["host_monotonic_ns"])
            insertion = int(np.searchsorted(times, host))
            candidates = [
                i for i in (insertion - 1, insertion) if 0 <= i < len(times)
            ]
            if not candidates:
                reasons[name, row["frame_id"]] = "no_zed_anchor"
                continue
            anchor = min(candidates, key=lambda i: (abs(int(times[i]) - host), i))
            assigned.setdefault(anchor, []).append(row)
        buckets[name] = assigned
    frames: list[dict[str, Any]] = []
    spans: list[int] = []
    used = set()
    for i, zed in enumerate(anchors):
        host = int(times[i])
        left, right = buckets["rs_1"].get(i, []), buckets["rs_2"].get(i, [])
        if not left or not right:
            reason = "missing_rs_view"
        else:
            selected = min(product(left, right), key=partial(_pair_cost, host=host))
            span = _pair_cost(selected, host)[0]
            reason = "host_span_exceeded" if span > max_host_span_ns else ""
            if not reason:
                spans.append(span)
                for camera, row in zip(_CAMERAS, (zed, zed, *selected), strict=True):
                    stream = "zed" if camera.startswith("zed_") else camera
                    used.add((stream, row["frame_id"]))
                    frames.append(
                        {
                            "frame_idx": int(zed["frame_id"]),
                            "camera_name": camera,
                            "relative_path": f"images/{camera}/{int(zed['frame_id']):06d}.jpg",
                            "source_frame_id": int(row["frame_id"]),
                            "source_relative_path": f"{camera}/{int(row['frame_id']):06d}.jpg",
                            "anchor_host_monotonic_ns": host,
                            **{
                                k: row[k]
                                for k in (
                                    "capture_frame_id",
                                    "host_monotonic_ns",
                                    "device_timestamp_ms",
                                    "timestamp_domain",
                                    "device_frame_number",
                                    "device_gap",
                                )
                            },
                        }
                    )
        if reason:
            for name, rows in (("zed", [zed]), ("rs_1", left), ("rs_2", right)):
                for row in rows:
                    reasons[name, row["frame_id"]] = reason
    unmatched = [
        {
            "source_stream": name,
            "source_frame_id": row["frame_id"],
            "source_relative_paths": row["filename"],
            "host_monotonic_ns": row["host_monotonic_ns"],
            "reason": reasons[name, row["frame_id"]],
        }
        for name, rows in streams.items()
        for row in rows
        if (name, row["frame_id"]) not in used
    ]
    return frames, unmatched, spans


def validate_group(destination: Path) -> dict[str, Any]:
    """Verify frozen four-view identity, timing and image inventory through Reader.

    Parameters
    ----------
    destination : Path
        Prepared group under <collection>/zed_realsense_4_views/groups/.

    Returns
    -------
    dict[str, Any]
        Verified frame/image counts and maximum receive-time span. Pixel decode
        and byte equality are checked separately by prepare_group's workers.
    """
    reader = CustomMultiviewsDataReader(
        str(destination.parents[2]),
        data_source="zed_realsense_4_views",
        group_name=destination.name,
    )
    matrix = reader.multiview_frame_indices
    if len(matrix) * 4 != len(reader):
        raise ValueError(
            f"Migrated group contains incomplete four-view frames: {destination}"
        )
    seen = set()
    maximum_span = 0
    for indices in matrix:
        rows = [reader.get_frame_metadata(int(i)) for i in indices]
        if len({r["timestamp_s"] for r in rows}) != 1:
            raise ValueError("Migrated views have different anchor times")
        hosts = [r["source_host_monotonic_ns"] for r in rows]
        span = max(hosts) - min(hosts)
        maximum_span = max(maximum_span, span)
        if span > reader.group_info["max_host_span_ns"]:
            raise ValueError("Migrated group exceeds its host-time span limit")
        for row in rows:
            key = (row["cam_name"], row["source_frame_id"])
            if key in seen:
                raise ValueError(
                    f"Source image reused across migrated frames: {key}"
                )
            seen.add(key)
    expected = {
        reader.get_frame_metadata(i)["relative_path"] for i in range(len(reader))
    }
    actual = {
        p.relative_to(destination).as_posix()
        for p in (destination / "images").glob("*/*.jpg")
    }
    if expected != actual:
        raise ValueError("Migrated JPEG inventory differs from frame table")
    return {
        "images": len(reader),
        "complete_multiview_frames": len(matrix),
        "maximum_host_span_ns": maximum_span,
    }


def prepare_group(
    source: Path,
    destination: Path,
    joint_calibration: Path | None,
    *,
    max_host_span_ms: float = 25.0,
    fixed_rig_evidence: str,
) -> dict[str, Any]:
    """Freeze nearest-anchor four-view pairs and byte-copy validated JPEGs.

    RS rows belong exclusively to their nearest ZED anchor (earlier on ties).
    Within each anchor, the pair minimizing full host-time span is selected,
    then total absolute offset and source IDs break ties. Only complete groups
    within max_host_span_ms are published to the candidate. This local rule
    does not maximize global pair cardinality or establish exposure synchrony.

    Parameters
    ----------
    source : Path
        Original session, its stream CSVs, JPEGs and archived factory intrinsics.
    destination : Path
        New group beneath a candidate collection's source/groups directory.
    joint_calibration : Path or None
        Explicit offline calibration directory; None keeps fixed poses unbound.
    max_host_span_ms : float, default=25.0
        Inclusive maximum four-view host receive span in milliseconds.
    fixed_rig_evidence : str
        Capture owner's basis for applying this calibration to the session.

    Returns
    -------
    dict[str, Any]
        Complete-pair counts, unmatched reasons, source timing and copy evidence.

    Side Effects
    ------------
    Creates a new candidate group, preserving original bytes and CSVs. At most
    two single-threaded workers compare and decode all copied JPEGs. A decoder
    failure or diagnostic aborts the group; partial output remains for review.
    Existing destinations are refused and source recordings are unchanged.
    """
    session = json.loads((source / "session.json").read_text())
    intrinsic = json.loads((source / "calibration/intrinsics.json").read_text())
    if joint_calibration is not None:
        joint = json.loads((joint_calibration / "calibration.json").read_text())
        if joint["cameras"] != intrinsic["cameras"]:
            raise ValueError(
                f"Joint and session intrinsic payloads differ: {source}"
            )
    streams = _read_streams(source)
    frames, unmatched, spans = _pair_frames(streams, round(max_host_span_ms * 1e6))
    if not frames:
        raise ValueError(
            f"No complete four-view pairs within {max_host_span_ms} ms: {source}"
        )
    destination.mkdir(parents=True, exist_ok=False)
    for camera in _CAMERAS:
        (destination / "images" / camera).mkdir(parents=True)
    for name in ("session.json", "summary.json"):
        shutil.copyfile(source / name, destination / name)
    shutil.copytree(source / "timestamps", destination / "timestamps")
    shutil.copytree(source / "calibration", destination / "calibration")
    if joint_calibration is not None:
        shutil.copytree(joint_calibration, destination / "calibration/joint")
    group = {
        "data_source": "zed_realsense_4_views",
        "name": source.name,
        "camera_names": list(_CAMERAS),
        "fps": session["config"]["zed"]["fps"],
        "t0_ns": session["started_monotonic_ns"],
        "source_directory": str(source.absolute()),
        "source_image_space": intrinsic["image_space"],
        "max_host_span_ns": round(max_host_span_ms * 1e6),
        "frame_correspondence": "migration-frozen nearest ZED anchor; exclusive RS assignment; minimum span; complete four-view groups",
        "time_source": "ZED anchor host_monotonic_ns relative to session started_monotonic_ns; receive time, not exposure time",
        "joint_calibration": None
        if joint_calibration is None
        else "calibration/joint/calibration.json",
        "fixed_rig_evidence": fixed_rig_evidence,
        "translation_unit": "meter",
        "reference_camera": "zed_left",
        "extrinsic_convention": "source reference-to-camera inverted by reader",
        "devices": session["devices"],
    }
    (destination / "group.json").write_text(json.dumps(group, indent=2) + "\n")
    _write_csv(destination / "frames.csv", _FRAME_FIELDS, frames)
    _write_csv(
        destination / "unmatched_frames.csv",
        (
            "source_stream",
            "source_frame_id",
            "source_relative_paths",
            "host_monotonic_ns",
            "reason",
        ),
        unmatched,
    )
    byte_count = 0
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=cv2.setNumThreads,
        initargs=(1,),
    ) as workers:
        futures = [
            workers.submit(
                copy_verified_jpeg,
                source / row["source_relative_path"],
                destination / row["relative_path"],
                (
                    intrinsic["cameras"][row["camera_name"]]["height"],
                    intrinsic["cameras"][row["camera_name"]]["width"],
                ),
            )
            for row in frames
        ]
        for count, (row, future) in enumerate(zip(frames, futures, strict=True), 1):
            size, decoded, diagnostic = future.result()
            if not decoded or diagnostic:
                raise ValueError(
                    f"JPEG decode failed: {row['relative_path']}: {diagnostic}"
                )
            byte_count += size
            if count % 2000 == 0:
                _LOG.info(
                    "%s: byte-compared and decoded %d/%d JPEGs",
                    source.name,
                    count,
                    len(frames),
                )
    report = {
        **validate_group(destination),
        "source": str(source.absolute()),
        "source_zed_anchors": len(streams["zed"]),
        "source_rows_per_stream": {
            name: len(rows) for name, rows in streams.items()
        },
        "unmatched_rows": len(unmatched),
        "unmatched_reasons": dict(Counter(r["reason"] for r in unmatched)),
        "host_span_quantiles_ns": {
            key: float(v)
            for key, v in zip(
                ("p50", "p95", "maximum"),
                np.quantile(spans, [0.5, 0.95, 1]),
                strict=True,
            )
        },
        "image_bytes": byte_count,
        "all_images_byte_compared": True,
        "all_images_decoded": True,
        "fixed_rig_evidence": fixed_rig_evidence,
        "synchronization": "software receive-time pairing; exposure offsets unmeasured",
    }
    (destination / "migration_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


@dataclass
class RunConfig:
    """Select task recordings, explicit fixed-rig calibration and a new build.

    Attributes
    ----------
    source_root, candidate_root : Path
        Original captures and new candidate source directory.
    session_names : tuple[str, ...]
        Four task recordings; the checkerboard session remains calibration input.
    joint_calibration : Path
        Offline joint calibration shared by the owner's fixed camera layout.
    max_host_span_ms : float
        Inclusive receive-time span limit, independent of exposure synchrony.
    fixed_rig_evidence : str
        Owner's confirmation that all five sessions share physical camera poses.
    """

    source_root: Path = PROJECT_PATH_MANAGER.data_root / "captures"
    candidate_root: Path = (
        PROJECT_PATH_MANAGER.data_root / "CustomData_build/zed_realsense_4_views"
    )
    joint_calibration: Path = (
        PROJECT_PATH_MANAGER.data_root
        / "captures/calibrations/offline_20261023_154104_9c3cdae2"
    )
    session_names: tuple[str, ...] = (
        "session_20261023_153301_ca5365fa",
        "session_20261023_153449_5bf67844",
        "session_20261023_153637_3640bd46",
        "session_20261023_153932_5940e279",
    )
    max_host_span_ms: float = 25.0
    fixed_rig_evidence: str = "Owner confirmed on 2026-10-23 that camera positions stayed fixed across all five sessions"


def main(config: RunConfig) -> None:
    """Build all configured sessions; publication follows completed validation.

    Parameters
    ----------
    config : RunConfig
        Entry-local input paths, fixed-rig evidence and receive-time threshold.

    Side Effects
    ------------
    Creates the candidate source, each group and an aggregate migration report.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config.candidate_root.mkdir(parents=True, exist_ok=False)
    reports = {}
    for name in config.session_names:
        source = config.source_root / name
        reports[source.name] = prepare_group(
            source,
            config.candidate_root / "groups" / source.name,
            config.joint_calibration,
            max_host_span_ms=config.max_host_span_ms,
            fixed_rig_evidence=config.fixed_rig_evidence,
        )
        _LOG.info(
            "%s: validated %d complete groups",
            source.name,
            reports[source.name]["complete_multiview_frames"],
        )
    (config.candidate_root / "migration_report.json").write_text(
        json.dumps(reports, indent=2) + "\n"
    )


if __name__ == "__main__":
    main(RunConfig())
