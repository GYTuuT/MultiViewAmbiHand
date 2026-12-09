"""Copy unannotated rig captures and validate every image before publication.

The entry point writes a new candidate group. It copies only JPEGs, the image
index and camera calibration; capture metadata is reduced to acquisition fields.
"""

import os
import sys

sys.path.insert(0, os.getcwd())

import csv
import json
import logging
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from data.CustomMultiview.dataset_reader import CustomMultiviewsDataReader
from data.CustomMultiview.io._capture_images import copy_verified_jpeg as _copy_image
from data.CustomMultiview.io._rig_frames import read_rig_frames, recorded_time_us
from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["prepare_group"]

_LOG = logging.getLogger(__name__)


def prepare_group(source: Path, destination: Path) -> dict[str, Any]:
    """Build and fully validate one rig group without importing hand annotations.

    Parameters
    ----------
    source : Path
        Original take containing meta.json, calib.json, index.csv and camN JPEGs.
    destination : Path
        New group directory under rig_system_8_views/groups/.

    Returns
    -------
    dict[str, Any]
        Image counts, missing frame IDs, source timing and verification coverage.

    Side Effects
    ------------
    Copies images byte-for-byte with two single-threaded worker processes,
    attempts every decode and records images with JPEG entropy diagnostics as
    unavailable in unusable_images.csv. Source files remain unchanged. Also
    writes acquisition-only metadata plus validation_report.json. Existing
    destinations are refused; a failed candidate is retained for inspection.
    """
    metadata = json.loads((source / "meta.json").read_text())
    calibration = json.loads((source / "calib.json").read_text())
    rows = read_rig_frames(source / "index.csv")
    cameras = {c["name"]: c for c in calibration["cameras"]}
    devices = metadata["devices"]
    expected_frames = set(range(metadata["frames"]))
    keys = [(int(r["frame"]), int(r["device"])) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(
            f"Duplicate frame/device addresses in {source / 'index.csv'}"
        )
    if {f for f, _ in keys} != expected_frames:
        raise ValueError(
            "Source index does not cover the declared recording timeline"
        )
    mapping = {f"cam_{d}": {"device": d, "source_name": f"cam{d}"} for d in devices}
    paths = set()
    for row in rows:
        frame, device = int(row["frame"]), int(row["device"])
        expected_path = f"{mapping[f'cam_{device}']['source_name']}/{frame:06d}.jpg"
        if row["path"] != expected_path:
            raise ValueError(f"Image path disagrees with frame/device: {row}")
        paths.add(row["path"])
    actual = {
        p.relative_to(source).as_posix()
        for d in devices
        for p in (source / f"cam{d}").glob("*.jpg")
    }
    if paths != actual:
        raise ValueError("Image index and source JPEG files differ")
    destination.mkdir(parents=True, exist_ok=False)
    for d in devices:
        (destination / f"cam{d}").mkdir()
    for name in ("calib.json", "index.csv"):
        with (destination / name).open("xb") as handle:
            handle.write((source / name).read_bytes())
    group = {
        "data_source": "rig_system_8_views",
        "name": source.name,
        "camera_names": list(mapping),
        "cameras": mapping,
        "fps": metadata["fps"],
        "num_frames": metadata["frames"],
        "t0_us": min(recorded_time_us(r) for r in rows),
        "source_directory": str(source.absolute()),
        "time_source": (
            "index.csv timestamp_ms; recorded camera time, exposure meaning unverified"
            if "source_timestamp_us" in rows[0]
            else "index.csv start_us/end_us in the source acquisition clock"
        ),
        "frame_correspondence": "original shared frame IDs; no per-camera renumbering",
        "extrinsic_convention": "camera_to_world",
        "translation_unit": "millimeter",
        "calibration_evidence": (
            "camera-to-world with millimeter translation is supported by the "
            "pre-migration internal projection comparison; physical accuracy "
            "and acquisition clock meaning are not independently established"
        ),
        "source_pixel_space": metadata.get(
            "image_format", "source JPEGs interpreted with supplied Brown distortion"
        ),
    }
    if "notes" in calibration:
        group["calibration_evidence"] = calibration["notes"]["rvec_tvec"]
    crop_x = int(metadata.get("crop_x", 0))
    if "crop_x" in metadata:
        width, height = metadata["image_size"]
        if any(c["image_size"] != [height, width] for c in cameras.values()):
            raise ValueError("Declared crop size differs from camera calibration")
        group["image_crop_xywh"] = [crop_x, 0, width, height]
        group["source_image_size_hw"] = [height, width + crop_x]
    (destination / "group.json").write_text(
        json.dumps(group, ensure_ascii=False, indent=2) + "\n"
    )
    jobs = [
        (
            source / r["path"],
            destination / r["path"],
            (
                int(cameras[f"cam{r['device']}"]["image_size"][0]),
                int(cameras[f"cam{r['device']}"]["image_size"][1]) + crop_x,
            ),
        )
        for r in rows
    ]
    byte_count, decoded_count = 0, 0
    unusable = []
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=cv2.setNumThreads,
        initargs=(1,),
    ) as workers:
        futures = [workers.submit(_copy_image, *job) for job in jobs]
        for count, (row, future) in enumerate(zip(rows, futures, strict=True), 1):
            size, decoded, diagnostic = future.result()
            byte_count += size
            decoded_count += int(decoded)
            if diagnostic:
                unusable.append(
                    {
                        "frame": row["frame"],
                        "device": row["device"],
                        "path": row["path"],
                        "diagnostic": diagnostic,
                    }
                )
            if count % 2000 == 0:
                _LOG.info(
                    "Copied, byte-compared and checked %d/%d JPEGs; %d unusable",
                    count,
                    len(rows),
                    len(unusable),
                )
    if unusable:
        with (destination / "unusable_images.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(unusable[0]))
            writer.writeheader()
            writer.writerows(unusable)
    per_camera = {}
    for d in devices:
        frames = {f for f, camera in keys if camera == d}
        stream = sorted(
            (r for r in rows if int(r["device"]) == d), key=lambda r: int(r["frame"])
        )
        starts = np.asarray([recorded_time_us(r) for r in stream], np.int64)
        reversed_exposure = "source_end_us" in stream[0] and any(
            r["source_end_us"] < r["source_start_us"] for r in stream
        )
        if np.any(np.diff(starts) <= 0) or reversed_exposure:
            raise ValueError(f"Non-monotonic or reversed source timestamps: cam{d}")
        per_camera[f"cam_{d}"] = {
            "images": len(frames),
            "missing_frames": sorted(expected_frames - frames),
            "unusable_frames": sorted(
                int(r["frame"]) for r in unusable if int(r["device"]) == d
            ),
            "image_size_hw": cameras[f"cam{d}"]["image_size"],
            "source_image_size_hw": [
                cameras[f"cam{d}"]["image_size"][0],
                cameras[f"cam{d}"]["image_size"][1] + crop_x,
            ],
        }
    reader = CustomMultiviewsDataReader(
        str(destination.parents[2]),
        data_source="rig_system_8_views",
        group_name=destination.name,
    )
    frame_ids, seconds = reader.get_sequence_timeline(0)
    spreads = {}
    for row in rows:
        spreads.setdefault(int(row["frame"]), []).append(recorded_time_us(row))
    time_spread_us = np.asarray([max(v) - min(v) for v in spreads.values()])
    report = {
        "source": str(source.absolute()),
        "images": len(rows),
        "image_bytes": byte_count,
        "all_images_byte_compared": True,
        "all_images_decode_attempted": True,
        "all_images_decoded": decoded_count == len(rows),
        "decoded_images": decoded_count,
        "unusable_images": len(unusable),
        "usable_images": len(reader),
        "per_camera": per_camera,
        "num_timestamps": len(frame_ids),
        "complete_multiview_frames": len(reader.multiview_frame_indices),
        "view_count_histogram": dict(Counter(Counter(f for f, _ in keys).values())),
        "usable_view_count_histogram": dict(
            Counter(
                np.bincount(
                    reader.frame_indexmap[:, 2], minlength=metadata["frames"]
                ).tolist()
            )
        ),
        "duration_s": float(seconds[-1] - seconds[0]),
        "recorded_view_time_spread_us": {
            "median": float(np.median(time_spread_us)),
            "maximum": int(time_spread_us.max()),
        },
        "geometry_validation": {
            "image_matching": "not evaluated by this image-copy builder",
            "physical_accuracy": "not independently established",
        },
        "scope": "JPEGs, camera calibration, acquisition identity and source timing only",
    }
    (destination / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    return report


@dataclass
class RunConfig:
    """Select acquisition input and a new candidate directory.

    Attributes
    ----------
    source : Path
        Original unmodified recording.
    destination : Path
        Candidate group; publication follows a separate successful review.
    """

    source: Path = PROJECT_PATH_MANAGER.data_root / "hoi"
    destination: Path = (
        PROJECT_PATH_MANAGER.data_root
        / "CustomData_build"
        / "rig_system_8_views/groups/hoi"
    )


def main(config: RunConfig) -> None:
    """Build the configured acquisition-only group with bounded CPU image IO."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cv2.setNumThreads(1)
    report = prepare_group(config.source, config.destination)
    _LOG.info("Validated %d images at %s", report["images"], config.destination)


if __name__ == "__main__":
    for name in ("hoi", "dual_hands"):
        main(
            RunConfig(
                source=PROJECT_PATH_MANAGER.data_root / name,
                destination=(
                    PROJECT_PATH_MANAGER.data_root
                    / "CustomData_build"
                    / "rig_system_8_views/groups"
                    / name
                ),
            )
        )
