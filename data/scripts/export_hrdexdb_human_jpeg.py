"""Prepare synchronized five-view RGB and frame mappings from HRDexDB Human."""

from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.getcwd())

import cv2
import numpy as np
from tqdm import tqdm

from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["export_human_jpeg"]

_CAMERA_IDS = ("22645026", "22684210", "22684737", "23028333", "23029839")
_SOURCE_SIZE = (2048, 1536)
_SOURCE_FPS = 30
_FRAME_STRIDE = 2
_JPEG_SIZE = (1024, 768)
_JPEG_QUALITY = 90
_CSV_FIELDS = ("video_frame_id", "annotation_frame_id", "timestamp_s")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _source_frame_count(source: Path) -> int:
    mano_params = {
        int(path.stem) for path in (source / "hand/mano_params").glob("*.json")
    }
    mano_meshes = {int(path.stem) for path in (source / "hand/mano").glob("*.obj")}
    object_poses = {
        int(path.stem.removeprefix("pose_"))
        for path in (source / "object_6d").glob("pose_*.txt")
    }
    if (
        not mano_params
        or mano_params != set(range(len(mano_params)))
        or mano_meshes != mano_params
        or object_poses != mano_params
    ):
        raise ValueError(
            f"Expected matching zero-based annotation timelines in {source}"
        )
    return len(mano_params)


def _jpeg_calibration(source: Path) -> dict[str, dict]:
    cam_param = source / "cam_param"
    source_intrinsics = _read_json(cam_param / "intrinsics.json")
    source_extrinsics = _read_json(cam_param / "extrinsics.json")
    # Output center 0 averages source centers 0 and 1 in the 2x area resize.
    jpeg_from_source = np.array([[0.5, 0, -0.25], [0, 0.5, -0.25], [0, 0, 1]])
    intrinsics = {}
    for camera_id in _CAMERA_IDS:
        camera = source_intrinsics[camera_id]
        if (camera["width"], camera["height"]) != _SOURCE_SIZE:
            raise ValueError(
                f"Unexpected calibration image size in {source}/{camera_id}"
            )
        k_jpeg = jpeg_from_source @ np.asarray(camera["intrinsics_undistort"])
        intrinsics[camera_id] = {
            "width": _JPEG_SIZE[0],
            "height": _JPEG_SIZE[1],
            "intrinsics_undistort": k_jpeg.tolist(),
        }
    return {
        "intrinsics.json": intrinsics,
        "extrinsics.json": {
            camera_id: source_extrinsics[camera_id] for camera_id in _CAMERA_IDS
        },
    }


def _export_camera(
    video_path: Path, destination: Path, source_frame_count: int
) -> None:
    destination.mkdir(parents=True)
    capture = cv2.VideoCapture(
        str(video_path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]
    )
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open {video_path}")
        if capture.get(cv2.CAP_PROP_FPS) != _SOURCE_FPS:
            raise ValueError(f"Expected {_SOURCE_FPS} fps in {video_path}")

        for video_frame_id in range(source_frame_count):
            try:
                if not capture.grab():
                    raise OSError("Video ended before the annotation timeline")
                if video_frame_id % _FRAME_STRIDE != 0:
                    continue
                valid, image_bgr = capture.retrieve()
                if not valid or image_bgr.shape[:2] != _SOURCE_SIZE[::-1]:
                    raise OSError(f"Expected a decoded {_SOURCE_SIZE} source image")
                resized_bgr = cv2.resize(
                    image_bgr, _JPEG_SIZE, interpolation=cv2.INTER_AREA
                )
                encoded, buffer = cv2.imencode(
                    ".jpg", resized_bgr, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY]
                )
                if not encoded:
                    raise OSError("JPEG encoding failed")
                (destination / f"{video_frame_id:05d}.jpg").write_bytes(
                    buffer.tobytes()
                )
            except (cv2.error, OSError) as error:
                error.add_note(f"Video {video_path}, source frame {video_frame_id}")
                raise

        if capture.grab():
            raise ValueError(
                f"Frame {source_frame_count} in {video_path} lacks annotations"
            )
    finally:
        capture.release()


def _verify_completed(
    destination: Path, rows: list[tuple[str, str, str]], calibration: dict[str, dict]
) -> None:
    expected_jpegs = {
        f"{int(video_frame_id):05d}.jpg" for video_frame_id, _, _ in rows
    }
    with (destination / "frames.csv").open(encoding="utf-8", newline="") as stream:
        if list(csv.reader(stream)) != [list(_CSV_FIELDS), *map(list, rows)]:
            raise ValueError(f"Existing frame mapping differs in {destination}")
    for name, expected in calibration.items():
        if _read_json(destination / "cam_param" / name) != expected:
            raise ValueError(
                f"Existing calibration differs in {destination / 'cam_param' / name}"
            )

    rgb_dir = destination / "rgb"
    if {path.name for path in rgb_dir.iterdir()} != set(_CAMERA_IDS):
        raise ValueError(f"Existing camera membership differs in {rgb_dir}")
    for camera_id in _CAMERA_IDS:
        camera_dir = rgb_dir / camera_id
        with os.scandir(camera_dir) as entries:
            jpeg_names = {entry.name for entry in entries if entry.is_file()}
        if jpeg_names != expected_jpegs:
            raise ValueError(
                f"Existing JPEG frame membership differs in {camera_dir}"
            )


def _export_episode(source: Path, destination: Path) -> int:
    source_frame_count = _source_frame_count(source)
    calibration = _jpeg_calibration(source)
    rows = [
        (str(frame_id), str(frame_id), format(frame_id / _SOURCE_FPS, ".12g"))
        for frame_id in range(0, source_frame_count, _FRAME_STRIDE)
    ]
    if destination.exists():
        _verify_completed(destination, rows, calibration)
        return len(rows)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f".{destination.name}.", dir=destination.parent
    ) as directory:
        staging = Path(directory)
        for camera_id in _CAMERA_IDS:
            _export_camera(
                source / "vid" / f"{camera_id}.mp4",
                staging / "rgb" / camera_id,
                source_frame_count,
            )
        with (staging / "frames.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(_CSV_FIELDS)
            writer.writerows(rows)
        (staging / "cam_param").mkdir()
        for name, value in calibration.items():
            (staging / "cam_param" / name).write_text(
                json.dumps(value, indent=2) + "\n", encoding="utf-8"
            )
        staging.rename(destination)
    return len(rows)


def export_human_jpeg(
    source_root: Path,
    destination_root: Path,
    *,
    max_workers: int,
    episodes: tuple[Path, ...] | None = None,
) -> int:
    """Export calibrated JPEGs indexed by native video and annotation frame IDs.

    Parameters
    ----------
    source_root : Path
        Extracted Human directory containing object and sequence subdirectories.
    destination_root : Path
        Prepared root with the same object and sequence identities.
    max_workers : int
        Maximum number of sequences processed concurrently.
    episodes : tuple of Path, optional
        Selected object/sequence paths relative to the source root. By default
        all sequences are exported.

    Returns
    -------
    int
        Number of verified sampled time points, including reused sequences.

    Side Effects
    ------------
    Publishes each complete sequence by renaming a temporary sibling. On rerun,
    compares its frame mapping, calibration and JPEG membership with the source.
    """
    if episodes is None:
        episodes = tuple(
            sequence.relative_to(source_root)
            for obj in sorted(source_root.iterdir())
            if obj.is_dir()
            for sequence in sorted(obj.iterdir())
            if sequence.is_dir()
        )

    time_points = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        jobs = {
            pool.submit(
                _export_episode, source_root / episode, destination_root / episode
            ): episode
            for episode in episodes
        }
        for job in tqdm(
            as_completed(jobs),
            total=len(jobs),
            desc="HRDexDB sequences",
            mininterval=5,
        ):
            try:
                time_points += job.result()
            except Exception as error:
                error.add_note(f"HRDexDB sequence {jobs[job]}")
                for pending in jobs:
                    pending.cancel()
                raise
    return time_points


@dataclass(frozen=True)
class _Config:
    source_root: Path
    destination_root: Path = (
        PROJECT_PATH_MANAGER.data_root / "HRDexDB" / "human_jpeg_1024x768_15fps_q90"
    )
    max_workers: int = 12


def main() -> None:
    """Export all extracted Human sequences from the HRDEXDB_HUMAN_ROOT path."""
    config = _Config(source_root=Path(os.environ["HRDEXDB_HUMAN_ROOT"]))
    cv2.setNumThreads(1)
    time_points = export_human_jpeg(
        config.source_root, config.destination_root, max_workers=config.max_workers
    )
    print(f"{time_points:,} time points, {time_points * len(_CAMERA_IDS):,} JPEGs")


if __name__ == "__main__":
    main()
