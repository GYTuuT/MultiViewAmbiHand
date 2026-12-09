"""Build a capture-group collection while preserving source videos and images."""

import os
import sys

sys.path.insert(0, os.getcwd())

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data.CustomMultiview.frame import extract_frames, probe_video
from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["build_collection"]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def build_collection(
    source_root: Path, legacy_root: Path, output_root: Path, *, fps: float = 30.0
) -> dict[str, Any]:
    """Build group-local calibration and independently sampled camera streams.

    Parameters
    ----------
    source_root : Path
        CUG source containing ``data*/subject_*/cam_*.mp4`` and calibration outputs.
    legacy_root : Path
        Original flat Custom dataset. Its JPEGs are copied without re-encoding.
    output_root : Path
        New collection directory. It must not already exist; partial builds are
        left in place and never published automatically.
    fps : float
        Output sampling frequency. The legacy images retain their confirmed
        30 FPS timing regardless of this setting.

    Returns
    -------
    dict[str, Any]
        Per-group stream counts and total image count, also saved as
        ``build_report.json`` after all extractions complete.

    Notes
    -----
    Each group keeps its own source-unit extrinsics. ``cam_m`` contributes
    images and intrinsics only. ``data605`` uses the complete newer
    ``calibration_frames_1`` output. Matching output frame numbers are an
    initial time-grid correspondence, not measured exposure synchronization.
    """
    output_root.mkdir(parents=True)
    groups_dir = output_root / "groups"
    groups_dir.mkdir()
    report: dict[str, Any] = {"groups": {}, "num_images": 0}

    legacy_dir = groups_dir / "legacy"
    legacy_dir.mkdir()
    for name in ("intrinsics", "extrinsics"):
        shutil.copytree(legacy_root / name, legacy_dir / name)
    _write_json(
        legacy_dir / "group.json",
        {
            "source_dir": str(legacy_root.resolve()),
            "calibration_source": str(legacy_root.resolve()),
            "camera_roles": {f"cam_{i}": "fixed" for i in range(3)},
            "extrinsics_direction": "camera_to_world",
            "translation_unit": "source calibration units",
            "pixel_space_evidence": "existing Custom calibration and reader verification",
        },
    )
    legacy_sequences = legacy_dir / "sequences"
    legacy_sequences.mkdir()
    legacy_streams: dict[str, Any] = {}
    for sequence in sorted(legacy_root.iterdir()):
        if not sequence.is_dir() or not sequence.name.startswith(
            ("subject", "subjcet")
        ):
            continue
        destination = legacy_sequences / sequence.name
        destination.mkdir()
        streams = {}
        for camera in sorted(sequence.glob("cam_*")):
            shutil.copytree(camera, destination / camera.name)
            streams[camera.name] = {
                "source_images": str(camera.resolve()),
                "output_frame_count": len(list(camera.glob("*.jpg"))),
            }
        _write_json(
            destination / "sequence.json",
            {
                "fps": 30.0,
                "sampling": "existing JPEGs copied without re-encoding",
                "synchronization": "same frame number; capture owner confirmed approximate synchronization",
                "streams": streams,
            },
        )
        legacy_streams[sequence.name] = streams
    report["groups"]["legacy"] = legacy_streams

    for source_group in sorted(source_root.glob("data*")):
        frames_name = (
            "calibration_frames_1"
            if source_group.name == "data605"
            else "calibration_frames"
        )
        calibration = source_group / "calibration" / frames_name / "output"
        group_dir = groups_dir / source_group.name
        (group_dir / "intrinsics").mkdir(parents=True)
        (group_dir / "extrinsics").mkdir()
        extrinsics_path = calibration / "calib_multi_zed2/cameras_info.json"
        shutil.copy2(extrinsics_path, group_dir / "extrinsics/cameras_info.json")
        fixed_names = {
            camera["name"].replace("cam", "cam_", 1)
            for camera in json.loads(extrinsics_path.read_text())["cameras"]
        }
        roles = {}
        for intrinsic in sorted(
            (calibration / "calib_single").glob("cam_*/calib.json")
        ):
            camera_name = intrinsic.parent.name
            shutil.copy2(intrinsic, group_dir / "intrinsics" / f"{camera_name}.json")
            roles[camera_name] = "fixed" if camera_name in fixed_names else "dynamic"
        _write_json(
            group_dir / "group.json",
            {
                "source_dir": str(source_group.resolve()),
                "calibration_source": str(calibration.resolve()),
                "camera_roles": roles,
                "extrinsics_direction": "camera_to_world interpretation; see calibration check",
                "translation_unit": "source calibration units; metric conversion unconfirmed",
                "pixel_space_evidence": "MP4 geometry preserved; device undistortion unconfirmed",
            },
        )
        group_streams: dict[str, Any] = {}
        for sequence in sorted(source_group.glob("subject_*")):
            sequence_dir = group_dir / "sequences" / sequence.name
            sequence_dir.mkdir(parents=True)
            streams = {}
            for video in sorted(sequence.glob("cam_*.mp4")):
                header = probe_video(video)
                count = extract_frames(video, sequence_dir, fps)
                streams[video.stem] = {
                    "source_video": str(video.resolve()),
                    "source_header": header,
                    "output_frame_count": count,
                }
            _write_json(
                sequence_dir / "sequence.json",
                {
                    "fps": fps,
                    "sampling": "FFmpeg fps filter with default timestamp rounding; zero-based JPEG numbering",
                    "synchronization": "same output frame number; exposure synchronization unmeasured",
                    "streams": streams,
                },
            )
            group_streams[sequence.name] = streams
        report["groups"][source_group.name] = group_streams

    report["num_images"] = sum(
        stream["output_frame_count"]
        for sequences in report["groups"].values()
        for streams in sequences.values()
        for stream in streams.values()
    )
    _write_json(output_root / "build_report.json", report)
    return report


@dataclass
class RunConfig:
    """Paths and sampling frequency for the collection-building entry point."""

    source_root: Path = PROJECT_PATH_MANAGER.data_root / "ZDQ/multiview_CUG"
    legacy_root: Path = PROJECT_PATH_MANAGER.data_root / "CustomMultiviews_original"
    output_root: Path = (
        PROJECT_PATH_MANAGER.data_root / "CustomData_build/mobile_phone_3_views"
    )
    fps: float = 30.0


def main(config: RunConfig) -> None:
    """Build the collection without changing its published directory.

    Parameters
    ----------
    config : RunConfig
        Entry-point paths and output sampling frequency.
    """
    report = build_collection(
        config.source_root, config.legacy_root, config.output_root, fps=config.fps
    )
    print(
        f"Collection complete: {report['num_images']} images -> {config.output_root}",
        flush=True,
    )


if __name__ == "__main__":
    main(RunConfig())
