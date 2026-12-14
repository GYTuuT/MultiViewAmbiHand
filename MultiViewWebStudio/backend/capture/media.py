"""Video presentation timestamps, synchronized sampling and browser video encoding."""

import json
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO, TextIO, cast

import cv2
import numpy as np

__all__ = [
    "Source",
    "capture_timing_mismatches",
    "decoded_frames",
    "duration_mismatch",
    "open_video",
    "probe",
    "source_frame",
    "validate_video",
    "video_writer",
]


@dataclass(frozen=True)
class Source:
    """A camera's video clock in presentation order, including its exclusive end."""

    name: str
    path: Path
    width: int
    height: int
    rate: Fraction
    times: tuple[Fraction, ...]
    end: Fraction


def probe(
    path: Path,
    name: str,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> Source:
    """Read the first video's presentation timestamps in seconds.

    Parameters
    ----------
    path : Path
        Video to scan in presentation order.
    name : str
        Camera name associated with the returned clock.
    on_progress : callable, optional
        Receive scanned frames and the container's declared frame count, or
        None for an unknown count. Successful completion is signaled by the
        returned Source.

    Returns
    -------
    Source
        The native video clock, including its exclusive end.
    """
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0"]
    total = None
    if on_progress is not None:
        header = subprocess.run(
            [
                *command,
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        streams = json.loads(header.stdout)["streams"]
        if streams and (count := streams[0].get("nb_frames")) not in (None, "N/A"):
            total = int(count) or None
        on_progress(0, total)

    command += [
        "-show_entries",
        "stream=width,height,avg_frame_rate,time_base:frame=best_effort_timestamp,pkt_duration,duration",
        "-of",
        "compact",
        str(path),
    ]
    frames = []
    stream = {}
    last_percent = 0
    # Keep stderr off the pipe so a corrupt file cannot block the frame reader.
    with (
        TemporaryFile() as errors,
        subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=errors, text=True
        ) as process,
    ):
        for line in cast(TextIO, process.stdout):
            section, *fields = line.rstrip().split("|")
            if section not in ("frame", "stream"):
                continue
            values = dict(field.split("=", 1) for field in fields if "=" in field)
            if section == "stream":
                stream = values
                continue
            frames.append(values)
            if on_progress is not None and total is not None:
                percent = min(99, 100 * len(frames) // total)
                if percent > last_percent:
                    on_progress(len(frames), total)
                    last_percent = percent
        if returncode := process.wait():
            errors.seek(0)
            raise subprocess.CalledProcessError(
                returncode, command, stderr=errors.read().decode(errors="replace")
            )
    if not frames:
        raise ValueError(f"{name} 没有可解码的视频帧")
    tick = Fraction(stream["time_base"])
    times = tuple(int(f["best_effort_timestamp"]) * tick for f in frames)
    if any(a >= b for a, b in pairwise(times)):
        raise ValueError(f"{name} 含非递增的视频显示时间戳")
    rate = Fraction(stream["avg_frame_rate"])
    duration = next(
        (
            int(value) * tick
            for key in ("duration", "pkt_duration")
            if (value := frames[-1].get(key)) not in (None, "N/A")
        ),
        Fraction(0),
    )
    return Source(
        name,
        path,
        int(stream["width"]),
        int(stream["height"]),
        rate,
        times,
        times[-1] + (duration or 1 / rate),
    )


def capture_timing_mismatches(
    timings: list[tuple[Fraction, Fraction]],
) -> tuple[bool, bool]:
    """Return frame-rate and duration mismatches for a complete group of views.

    Each pair is the exact frame rate and the video track duration in seconds.
    Duration spread may be at most 0.5 seconds and 5% of the shortest track.
    """
    rates, durations = zip(*timings, strict=True)
    shortest = min(durations)
    return len(set(rates)) > 1, duration_mismatch(shortest, max(durations))


def duration_mismatch(shortest: Fraction, longest: Fraction) -> bool:
    return longest - shortest > min(Fraction(1, 2), shortest / 20)


@contextmanager
def open_video(source: Source):
    cap = cv2.VideoCapture(str(source.path), cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    try:
        yield cap
    finally:
        cap.release()


def source_frame(source: Source, index: int) -> np.ndarray:
    """Decode a source-indexed BGR frame for the import preview."""
    with open_video(source) as cap:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"{source.name} 无法读取源帧 {index}")
        return image


@contextmanager
def video_writer(
    path: Path,
    rate: Fraction,
    width: int,
    height: int,
    *,
    frame_slots: tuple[int, ...] = (),
) -> Iterator[Callable[[np.ndarray], None]]:
    """Encode BGR as browser H.264 with optional gaps on the nominal frame clock.

    When supplied, frame_slots gives the zero-based nominal slot for each image
    in write order. Unfilled interior slots retain their time without adding
    encoded images. Odd edges are padded for 4:2:0 playback.
    """
    pending = path.with_suffix(".partial.mp4")
    filters = []
    if width % 2 or height % 2:
        filters.append("pad=ceil(iw/2)*2:ceil(ih/2)*2")
    gaps = [
        f"{after - before - 1}*gte(N\\,{index})"
        for index, (before, after) in enumerate(pairwise(frame_slots), start=1)
        if after > before + 1
    ]
    timing = ["-enc_time_base", f"{rate.denominator}:{rate.numerator}"]
    if gaps:
        filters.append("setpts=N+" + "+".join(gaps))
        timing.extend(("-fps_mode", "passthrough"))
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(rate),
            "-i",
            "pipe:0",
            *(["-vf", ",".join(filters)] if filters else []),
            *timing,
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(pending),
        ],
        stdin=subprocess.PIPE,
    )
    pipe = cast(BinaryIO, process.stdin)

    def write(image: np.ndarray) -> None:
        pipe.write(image.tobytes())

    try:
        yield write
        pipe.close()
        if process.wait():
            raise OSError("FFmpeg 未完成视频编码")
        pending.replace(path)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        pipe.close()
        pending.unlink(missing_ok=True)


def decoded_frames(source: Source) -> Iterator[np.ndarray]:
    """Yield every BGR frame in presentation order at the encoded orientation."""
    with open_video(source) as cap:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame


def validate_video(path: Path, frame_count: int, rate: Fraction) -> None:
    """Require the expected CFR timeline and a complete decode before publication."""
    source = probe(path, path.name)
    if source.times != tuple(i / rate for i in range(frame_count)):
        raise ValueError(f"{path}: unexpected video timestamps")
    if sum(1 for _ in decoded_frames(source)) != frame_count:
        raise ValueError(f"{path}: incomplete video decode")
