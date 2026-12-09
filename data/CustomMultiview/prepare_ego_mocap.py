"""Extract native six-view DAS Ego images while retaining source message time."""

import os
import sys

sys.path.insert(0, os.getcwd())

import csv
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["prepare_recording"]

_CAMERAS = tuple(f"cam_{i}" for i in range(6))
_FIELDS: tuple[str, ...] = (
    "camera_name",
    "frame_idx",
    "log_time_ns",
    "source_sequence_num",
    "source_message_index",
    "relative_path",
    "decode_status",
)


def _ffmpeg_executable() -> str:
    executable = shutil.which("ffmpeg")
    if executable is not None:
        return executable
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _nal_types(data: bytes) -> set[int]:
    return {
        unit[0] & 31 for unit in re.split(rb"\x00\x00(?:\x00)?\x01", data) if unit
    }


def _decode_camera(
    camera: str,
    rows: list[dict[str, Any]],
    group_dir: Path,
    ffmpeg: str,
    deadline: float,
) -> dict[str, Any]:
    work = group_dir / "_decode" / camera
    with (work / "ffmpeg.log").open("wb") as log:
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-threads",
                "2",
                "-f",
                "h264",
                "-i",
                str(work / "stream.h264"),
                "-fps_mode",
                "passthrough",
                "-threads",
                "2",
                "-q:v",
                "2",
                "-start_number",
                "0",
                "-n",
                str(work / "%06d.jpg"),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=log,
            timeout=max(0.001, deadline - time.monotonic()),
        )
    decoded = sorted(work.glob("*.jpg"))
    retained = [row for row in rows if row["decode_status"] == "pending"]
    if len(decoded) != len(retained):
        raise ValueError(
            f"{camera}: {len(decoded)} decoded images for {len(retained)} source AUs"
        )
    sizes = set()
    image_dir = group_dir / "images" / camera
    image_dir.mkdir(parents=True)
    for path, row in zip(decoded, retained, strict=False):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"FFmpeg output is not a readable JPEG: {path}")
        sizes.add(image.shape[:2])
        target = image_dir / f"{row['frame_idx']:06d}.jpg"
        with target.open("xb") as destination, path.open("rb") as source:
            shutil.copyfileobj(source, destination)
        path.unlink()
        row["relative_path"] = target.relative_to(group_dir).as_posix()
        row["decode_status"] = "decoded"
    if len(sizes) != 1:
        raise ValueError(f"{camera}: decoded stream image sizes are {sizes}")
    return {
        "image_size_hw": list(next(iter(sizes))),
        "message_count": len(rows),
        "decoded_count": len(retained),
        "prefix_message_count": len(rows) - len(retained),
    }


def prepare_recording(
    source_path: Path,
    group_dir: Path,
    *,
    ffmpeg: str | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Prepare one MCAP as an independent six-camera group.

    Parameters
    ----------
    source_path : Path
        Original DAS Ego recording. It is opened read-only.
    group_dir : Path
        Fresh destination directory. Existing output is never overwritten.
    ffmpeg : str or None
        FFmpeg executable; None uses PATH or imageio_ffmpeg's bundled binary.
    deadline : float or None
        Absolute time.monotonic deadline shared by both camera decoder workers.
        None allows thirty minutes for this recording.

    Returns
    -------
    dict[str, Any]
        Published group metadata including source address, shared t0 and counts.

    Notes
    -----
    mcap and mcap-protobuf-support are imported only at this extraction boundary.
    The inspected recordings contain one P/I picture per message and no B
    pictures. Decode-order mapping is limited to this source contract. Partial
    output and decoder logs remain available on failure.
    """
    from google.protobuf.json_format import MessageToDict
    from mcap.reader import NonSeekingReader
    from mcap_protobuf.decoder import DecoderFactory

    group_dir.mkdir(parents=True)
    end_time = time.monotonic() + 1800 if deadline is None else deadline
    executable = _ffmpeg_executable() if ffmpeg is None else ffmpeg
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in _CAMERAS}
    calibrations: dict[str, dict[str, Any]] = {name: {} for name in _CAMERAS}
    topics = {
        f"/robot0/sensor/camera{i}/{suffix}": (camera, suffix)
        for i, camera in enumerate(_CAMERAS)
        for suffix in ("compressed", "camera_info", "camera_info_resize")
    }
    started = dict.fromkeys(_CAMERAS, False)
    with ExitStack() as stack:
        streams = {}
        for camera in _CAMERAS:
            work = group_dir / "_decode" / camera
            work.mkdir(parents=True)
            streams[camera] = stack.enter_context((work / "stream.h264").open("xb"))
        source = stack.enter_context(source_path.open("rb"))
        reader = NonSeekingReader(source, decoder_factories=[DecoderFactory()])
        for _, channel, message, decoded in reader.iter_decoded_messages(
            topics=topics, log_time_order=False
        ):
            camera, suffix = topics[channel.topic]
            if suffix != "compressed":
                key = "native" if suffix == "camera_info" else "resize"
                if key not in calibrations[camera]:
                    calibrations[camera][key] = {
                        "topic": channel.topic,
                        "log_time_ns": message.log_time,
                        "message": MessageToDict(
                            decoded, preserving_proto_field_name=True
                        ),
                    }
                continue
            payload = bytes(decoded.data)
            if not started[camera] and {5, 7, 8}.issubset(_nal_types(payload)):
                started[camera] = True
            if started[camera]:
                streams[camera].write(payload)
            rows[camera].append(
                {
                    "camera_name": camera,
                    "log_time_ns": message.log_time,
                    "source_sequence_num": int(decoded.header.sequence_num),
                    "source_message_index": len(rows[camera]),
                    "relative_path": "",
                    "decode_status": "pending"
                    if started[camera]
                    else "before_first_keyframe",
                }
            )
    t0_ns = min(row["log_time_ns"] for stream in rows.values() for row in stream)
    for stream in rows.values():
        for row in stream:
            row["frame_idx"] = (
                (row["log_time_ns"] - t0_ns) * 30 + 500_000_000
            ) // 1_000_000_000
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda camera: _decode_camera(
                    camera, rows[camera], group_dir, executable, end_time
                ),
                _CAMERAS,
            )
        )
    group = {
        "data_source": "ego_mocap_6_views",
        "group_name": group_dir.name,
        "source_mcap": str(source_path.absolute()),
        "source_filename": source_path.name,
        "camera_names": list(_CAMERAS),
        "sequence_names": ["recording"],
        "t0_ns": t0_ns,
        "fps": 30.0,
        "frame_correspondence": "nearest 30 Hz grid from common MCAP log-time origin",
        "image_space": "native DS pixels; H.264 decoded once to quality-2 JPEG",
        "extrinsics": "raw T_b_c only; convention and world pose are not established",
        "streams": dict(zip(_CAMERAS, results, strict=False)),
    }
    with (group_dir / "frames.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(row for camera in _CAMERAS for row in rows[camera])
    for filename, payload in (
        ("calibration.json", calibrations),
        ("group.json", group),
    ):
        with (group_dir / filename).open("x") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    shutil.rmtree(group_dir / "_decode")
    return group


@dataclass
class RunConfig:
    source_root: Path = (
        PROJECT_PATH_MANAGER.data_root / "CustomData_raw/20261115/ego_mocap"
    )
    output_root: Path = (
        PROJECT_PATH_MANAGER.data_root
        / "CustomData_build/20261115/ego_mocap_6_views/groups"
    )
    recordings: tuple[tuple[str, str], ...] = (
        (
            "DAS-Ego_20261115205533_none_none_b2e4e0_29b29b48.mcap",
            "20261115_205533_29b29b48",
        ),
        (
            "DAS-Ego_20261115210600_none_none_b2e4e0_3218fbb5.mcap",
            "20261115_210600_3218fbb5",
        ),
    )


def main(config: RunConfig) -> None:
    """Extract the two configured recordings without publishing the collection."""
    for filename, group in config.recordings:
        metadata = prepare_recording(
            config.source_root / filename,
            config.output_root / group,
            deadline=time.monotonic() + 1800,
        )
        print(json.dumps(metadata, ensure_ascii=False), flush=True)
        size = sum(
            path.stat().st_size
            for path in config.output_root.rglob("*")
            if path.is_file()
        )
        if size > 32 * 1024**3:
            raise RuntimeError(
                "CustomData staging exceeds the 32 GiB extraction limit"
            )


if __name__ == "__main__":
    main(RunConfig())
