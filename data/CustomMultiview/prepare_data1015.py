"""Prepare data1015 phone videos with uniform pixels and source-frame timing.

The entry point creates an independent collection candidate. Original videos
and calibration remain untouched; publication is a separate operation.
"""

import os
import sys

sys.path.insert(0, os.getcwd())

import csv
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import imageio_ffmpeg
import numpy as np

from data.CustomMultiview.dataset_reader import CustomMultiviewsDataReader
from data.CustomMultiview.frame import probe_video
from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["prepare_group", "validate_group"]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _image_transform(camera: str, source_hw: tuple[int, int]):
    """Return FFmpeg filters, pixel-center mapping, and optical-axis rotation."""
    resize = np.array(
        [
            [1080 / 1920, 0, (1080 / 1920 - 1) / 2],
            [0, 608 / 1080, (608 / 1080 - 1) / 2],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    rotate = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 1079.0], [0.0, 0.0, 1.0]])
    axes = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    if camera == "cam_1":
        transforms = {
            (1920, 1080): (
                "transpose=cclock,scale=1080:608:flags=area,setsar=1",
                resize @ rotate,
            ),
            (1080, 1920): (
                "crop=608:1080:656:0,transpose=cclock,setsar=1",
                np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 1263.0], [0.0, 0.0, 1.0]]),
            ),
        }
    else:
        axes = np.eye(3)
        transforms = {
            (1920, 1080): (
                "crop=1080:608:0:656,setsar=1",
                np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -656.0], [0.0, 0.0, 1.0]]),
            ),
            (1080, 1920): ("scale=1080:608:flags=area,setsar=1", resize),
        }
    filters, pixels = transforms[source_hw]
    return filters, pixels, axes


def _camera_k(intr):
    return np.array(
        [[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]],
        dtype=np.float64,
    )


def _prepare_calibration(calibration: Path, group: Path):
    extr = json.loads(
        (calibration / "calib_multi_zed2/cameras_info.json").read_text()
    )
    extr["source_rms_reproj_err_px"] = extr.pop("rms_reproj_err_px")
    transforms = {}
    for camera in extr["cameras"]:
        name = camera["name"].replace("cam", "cam_", 1)
        mono = json.loads(
            (calibration / f"calib_single/{name}/calib.json").read_text()
        )
        _, pixels, axes = _image_transform(name, tuple(mono["image_size"]))
        intr = mono["intrinsic"]
        k_new = pixels @ _camera_k(intr) @ axes.T
        intr.update(fx=k_new[0, 0], fy=k_new[1, 1], cx=k_new[0, 2], cy=k_new[1, 2])
        if name == "cam_1":
            intr["p1"], intr["p2"] = -intr["p2"], intr["p1"]
        mono["image_size"] = [608, 1080]
        mono["source_rms_reproj_err_px"] = mono.pop("rms_reproj_err_px")
        _write_json(group / f"intrinsics/{name}.json", mono)
        rotation = cv2.Rodrigues(np.asarray(camera["rvec"], np.float64))[0]
        camera.update(
            rvec=cv2.Rodrigues(rotation @ axes.T)[0].ravel().tolist(),
            intrinsic=intr.copy(),
            image_size=[608, 1080],
        )
        transforms[name] = {
            "source_image_size_hw": [1920, 1080],
            "source_to_output_pixel": pixels.tolist(),
            "camera_axes_from_source": axes.tolist(),
        }
    _write_json(group / "extrinsics/cameras_info.json", extr)
    return transforms


def _extract_stream(video: Path, sequence: Path, frame_limit: int | None):
    header = probe_video(video)
    height, width = cast(list[int], header["image_size_hw"])
    filters, pixels, _ = _image_transform(video.stem, (height, width))
    output = sequence / video.stem
    output.mkdir()
    timing = output / "frames.csv"
    ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-xerror",
        "-n",
        "-threads",
        "2",
        "-i",
        str(video),
        "-map",
        "0:v:0",
        "-an",
        "-filter_threads",
        "2",
        "-vf",
        f"fps=30,{filters}",
        "-fps_mode",
        "passthrough",
        "-threads",
        "2",
        "-q:v",
        "2",
        "-stats_enc_pre",
        str(timing),
        "-stats_enc_pre_fmt",
        "{n},{pts},{tb},{ni},{ptsi},{tbi}",
        "-start_number",
        "0",
    ]
    if frame_limit is not None:
        command.extend(["-frames:v", str(frame_limit)])
    command.append(str(output / "%06d.jpg"))
    subprocess.run(command, check=True)
    with timing.open(newline="") as handle:
        rows = list(csv.reader(handle))
    with timing.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "output_frame",
                "output_pts",
                "output_time_base",
                "source_frame",
                "source_pts",
                "source_time_base",
            ]
        )
        writer.writerows(rows)
    print(f"{sequence.name}/{video.stem}: {len(rows)} frames", flush=True)
    return {
        "source_video": str(video.resolve()),
        "source_header": header,
        "output_frame_count": len(rows),
        "output_image_size_hw": [608, 1080],
        "source_to_output_pixel": pixels.tolist(),
        "ffmpeg_filters": filters,
        "frame_mapping": f"{video.stem}/frames.csv",
    }


def prepare_group(
    source_root: Path, output_root: Path, *, frame_limit: int | None = None
) -> dict[str, Any]:
    """Build one independent data1015 candidate without publishing it.

    Parameters
    ----------
    source_root : Path
        data1015 capture containing subject/action/camera MP4s and calibration.
    output_root : Path
        New phone-source root. An existing root raises FileExistsError.
    frame_limit : int or None, default=None
        Per-stream output limit for bounded previews; None decodes full videos.

    Returns
    -------
    dict[str, Any]
        Stream counts and validation results, also saved within the group.

    Notes
    -----
    Outputs use 30 FPS and 1080 x 608 pixels, without pre-undistortion.
    The pixel-center transform preserves projection when paired with the
    rotated camera axes. Source translation units are retained. Original
    calibration fit errors are retained explicitly as source-space errors.
    """
    output_root.mkdir(parents=True)
    group = output_root / "groups/data1015"
    (group / "intrinsics").mkdir(parents=True)
    (group / "extrinsics").mkdir()
    calibration = source_root / "calibration/calibration_frames/output"
    transforms = _prepare_calibration(calibration, group)
    _write_json(
        group / "group.json",
        {
            "source_dir": str(source_root.resolve()),
            "calibration_source": str(calibration.resolve()),
            "camera_roles": {f"cam_{i}": "fixed" for i in range(3)},
            "extrinsics_direction": "camera_to_world",
            "extrinsics_direction_evidence": "17 source corner frames; Sampson median 0.37-0.70 px",
            "translation_unit": "source calibration units; metric conversion unconfirmed",
            "pixel_space_evidence": "fixed crop, CCW rotation and area resize; device undistortion unconfirmed",
            "output_image_size_hw": [608, 1080],
            "calibration_image_transforms": transforms,
            "extraction_frame_limit": frame_limit,
        },
    )
    streams = {}
    for action in ("book", "cup", "fruit"):
        for subject in ("subject_1", "subject_2"):
            sequence = group / "sequences" / f"{action}_{subject}"
            sequence.mkdir(parents=True)
            cameras = {}
            for i in range(3):
                video = source_root / subject / action / f"cam_{i}.mp4"
                cameras[video.stem] = _extract_stream(video, sequence, frame_limit)
            _write_json(
                sequence / "sequence.json",
                {
                    "subject": subject,
                    "object": action,
                    "fps": 30.0,
                    "sampling": "FFmpeg fps=30, default near rounding; zero-based JPEG numbering",
                    "synchronization": "same output frame number; exposure synchronization unmeasured",
                    "streams": cameras,
                },
            )
            streams[sequence.name] = cameras
    report = {
        "groups": {"data1015": streams},
        "num_images": sum(
            stream["output_frame_count"]
            for cameras in streams.values()
            for stream in cameras.values()
        ),
    }
    _write_json(group / "build_report.json", report)
    report["validation"] = validate_group(group)
    return report


def validate_group(group: Path) -> dict[str, Any]:
    """Decode every candidate JPEG and check its time grid and camera projection.

    Parameters
    ----------
    group : Path
        Prepared data1015 group with stream mappings and transformed cameras.

    Returns
    -------
    dict[str, Any]
        Full image counts, source-time deviations, reader samples and analytic
        projection agreement. Saved as validation_report.json within the group.

    Notes
    -----
    Projection agreement verifies the image/calibration transformation, not
    physical calibration accuracy, exposure synchronization or metric scale.
    """
    cv2.setNumThreads(2)
    info = json.loads((group / "group.json").read_text())
    report: dict[str, Any] = {
        "num_images": 0,
        "sequences": {},
        "image_size_hw": [608, 1080],
    }
    for sequence in sorted((group / "sequences").iterdir()):
        metadata = json.loads((sequence / "sequence.json").read_text())
        counts = {}
        for name, stream in metadata["streams"].items():
            paths = sorted((sequence / name).glob("*.jpg"))
            with (sequence / stream["frame_mapping"]).open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            expected = stream["output_frame_count"]
            if len(paths) != expected or len(rows) != expected or expected == 0:
                raise ValueError(
                    f"{sequence.name}/{name}: JPEG/timing/count mismatch"
                )
            source_times = []
            for n, (path, row) in enumerate(zip(paths, rows, strict=True)):
                if path.name != f"{n:06d}.jpg" or int(row["output_frame"]) != n:
                    raise ValueError(f"{path}: non-contiguous frame identity")
                image = cv2.imread(str(path))
                if image is None or image.shape != (608, 1080, 3):
                    raise ValueError(
                        f"{path}: failed decode or incorrect dimensions"
                    )
                numerator, denominator = map(int, row["source_time_base"].split("/"))
                source_times.append(int(row["source_pts"]) * numerator / denominator)
            counts[name] = expected
            stream["source_time_grid_max_deviation_s"] = float(
                np.max(np.abs(np.asarray(source_times) - np.arange(expected) / 30))
            )
            report["num_images"] += expected
        if len(set(counts.values())) != 1:
            raise ValueError(f"{sequence.name}: unequal view frame counts {counts}")
        report["sequences"][sequence.name] = {
            "counts": counts,
            "source_time_grid_max_deviation_s": {
                name: stream["source_time_grid_max_deviation_s"]
                for name, stream in metadata["streams"].items()
            },
        }
        print(f"Validated {sequence.name}: {counts}", flush=True)
    source = json.loads(
        (
            Path(info["calibration_source"]) / "calib_multi_zed2/cameras_info.json"
        ).read_text()
    )
    transformed = json.loads((group / "extrinsics/cameras_info.json").read_text())
    errors = {}
    for old, new in zip(source["cameras"], transformed["cameras"], strict=True):
        name = old["name"].replace("cam", "cam_", 1)
        pixels = np.asarray(
            info["calibration_image_transforms"][name]["source_to_output_pixel"]
        )
        uv = np.array(
            [[200.0, 700.0, 1.0], [800.0, 1000.0, 1.0], [600.0, 1200.0, 1.0]]
        )
        camera_points = (
            uv
            @ np.linalg.inv(_camera_k(old["intrinsic"])).T
            * np.array([[400.0], [900.0], [1500.0]])
        )
        world = camera_points @ cv2.Rodrigues(np.array(old["rvec"]))[0].T + np.array(
            old["tvec"]
        )
        new_points = (world - np.array(new["tvec"])) @ cv2.Rodrigues(
            np.array(new["rvec"])
        )[0]
        projected = new_points @ _camera_k(new["intrinsic"]).T
        projected = projected / projected[:, 2, None]
        expected_pixels = uv @ pixels.T
        errors[name] = float(np.max(np.abs(projected - expected_pixels)))
        if errors[name] > 1e-8:
            raise ValueError(
                f"{name}: image/calibration projection mismatch {errors[name]} px"
            )
    report["analytic_projection_max_error_px"] = errors
    reader = CustomMultiviewsDataReader(
        str(group.parent.parent), group_name=group.name
    )
    samples = 0
    for indices in reader.sequence_frame_indices():
        for index in (indices[0], indices[len(indices) // 2], indices[-1]):
            for undistort in (False, True):
                frame = reader.fetch_frame_data(int(index), undistort=undistort)
                if frame["img"].shape != (608, 1080, 3):
                    raise ValueError(
                        f"Reader image size mismatch: {frame['frame_name']}"
                    )
                samples += 1
    report["reader_decoded_samples"] = samples
    report["evidence_limit"] = (
        "exposure synchronization, metric scale and physical calibration accuracy unmeasured"
    )
    _write_json(group / "validation_report.json", report)
    return report


@dataclass
class RunConfig:
    """Input capture, independent output root and optional preview frame bound."""

    source_root: Path = PROJECT_PATH_MANAGER.data_root / "data1015"
    output_root: Path = (
        PROJECT_PATH_MANAGER.data_root
        / "CustomData_build/mobile_phone_3_views_data1015"
    )
    frame_limit: int | None = None


def main(config: RunConfig) -> None:
    """Build and validate the configured candidate, leaving publication separate.

    Parameters
    ----------
    config : RunConfig
        Entry-point source, output and optional preview bound.
    """
    report = prepare_group(
        config.source_root, config.output_root, frame_limit=config.frame_limit
    )
    print(
        f"Complete: {report['num_images']} images -> {config.output_root}",
        flush=True,
    )


if __name__ == "__main__":
    main(RunConfig())
