"""Map source PTS to a shared grid and publish calibrated sampled pixels."""

import tempfile
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from pathlib import Path
from uuid import uuid4

import cv2

from ..artifacts import write_json
from ..run import Capture
from .calibration import (
    DEFAULT_DS_FOV_DEG,
    DEFAULT_DS_PITCH_DEG,
    Camera,
    rectify_camera,
)
from .media import Source, open_video, validate_video, video_writer

__all__ = ["Sample", "sampling_plan", "prepare_capture", "write_sample_videos"]


@dataclass(frozen=True)
class Sample:
    seconds: Fraction
    indices: tuple[int, ...]


def sampling_plan(
    sources: list[Source], start: Fraction, end: Fraction, rate: Fraction
) -> list[Sample]:
    """Map a half-open shared interval to nearest source PTS; ties choose earlier."""
    if len(sources) < 2:
        raise ValueError("请至少绑定两路同步视频")
    if not (
        max(s.times[0] for s in sources)
        <= start
        < end
        <= min(s.end for s in sources)
    ):
        raise ValueError("处理区间须位于各路视频的共同区间内")
    if not 0 < rate <= min(s.rate for s in sources):
        raise ValueError("处理帧率须大于零，且不超过最低源帧率")
    rows = []
    for i in range(ceil((end - start) * rate)):
        t = start + i / rate
        indices = []
        for v, source in enumerate(sources):
            j = min(bisect_left(source.times, t), len(source.times) - 1)
            if j and t - source.times[j - 1] <= source.times[j] - t:
                j -= 1
            if rows and rows[-1].indices[v] == j:
                raise ValueError(
                    f"{source.name} 在 {float(t):.4f} s 重复使用源帧 {j}，请降低帧率或调整区间"
                )
            indices.append(j)
        rows.append(Sample(t, tuple(indices)))
    return rows


def _extract(
    sources: list[Source],
    rows: list[Sample],
    folder: Path,
    progress: Callable[[str], None],
    *,
    source_cameras: list[Camera] | None,
    ds_fov_deg: float,
    ds_pitch_deg: float,
    frame_written: Callable[[int], None] | None = None,
) -> list[Camera] | None:
    """Write selected frames and return pinhole calibration for the saved pixels."""
    calibrated: list[Camera] = []
    for v, source in enumerate(sources):
        maps = None
        pad_right = pad_bottom = 0
        if source_cameras is not None:
            progress(f"准备矫正 · {source.name}")
            camera, maps = rectify_camera(
                source_cameras[v], ds_fov_deg, ds_pitch_deg
            )
            calibrated.append(camera)
            width, height = camera["size"]
            pad_right, pad_bottom = width - source.width, height - source.height
        step = "抽帧与矫正" if maps is not None else "抽帧"
        dest = folder / f"camera-{v}"
        dest.mkdir()
        with open_video(source) as cap:
            index = -1
            for i, row in enumerate(rows):
                while index < row.indices[v]:
                    index += 1
                    if not cap.grab():
                        raise ValueError(f"{source.name} 解码在源帧 {index} 中断")
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"{source.name} 无法读取源帧 {index}")
                if maps is not None:
                    image = cv2.remap(image, *maps, cv2.INTER_LINEAR)
                if pad_right or pad_bottom:
                    image = cv2.copyMakeBorder(
                        image, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT
                    )
                if not cv2.imwrite(str(dest / f"{i}.png"), image):
                    raise OSError(f"无法保存 {source.name} 源帧 {index}")
                progress(f"{step} · {source.name} · {i + 1}/{len(rows)}")
                if frame_written is not None:
                    frame_written(v * len(rows) + i + 1)
    return calibrated if source_cameras is not None else None


def write_sample_videos(
    capture: Capture,
    progress: Callable[[str], None],
    *,
    step_completed: Callable[[int], None] | None = None,
) -> None:
    """Encode each camera's sampled images on one CFR clock and verify every stream."""
    count, rate = len(capture.samples), capture.rate
    paths = capture.sampled_paths
    with tempfile.TemporaryDirectory(
        prefix=".sampled-", dir=capture.folder
    ) as temporary:
        encoded = []
        for view, name in enumerate(capture.names):
            path = Path(temporary) / f"{view}.mp4"
            first = capture.image(0, view)
            height, width = first.shape[:2]
            offset = view * (count + 1)
            with video_writer(path, rate, width, height) as write:
                for row in range(count):
                    write(first if row == 0 else capture.image(row, view))
                    progress(f"生成采样视频 · {name} · {row + 1}/{count}")
                    if step_completed is not None:
                        step_completed(offset + row + 1)
            progress(f"校验采样视频 · {name}")
            validate_video(path, count, rate)
            if step_completed is not None:
                step_completed(offset + count + 1)
            encoded.append(path)
        for path, target in zip(encoded, paths, strict=True):
            path.replace(target)


def prepare_capture(
    root: Path,
    sources: list[Source],
    rows: list[Sample],
    rate: Fraction,
    end: Fraction,
    cameras: list[Camera] | None,
    progress: Callable[[str], None],
    *,
    reference_frame: str = "calibration_reference",
    ds_fov_deg: float = DEFAULT_DS_FOV_DEG,
    ds_pitch_deg: float = DEFAULT_DS_PITCH_DEG,
    result_root: Path | None = None,
    is_demo: bool = False,
    progress_fraction: Callable[[float], None] | None = None,
) -> Capture:
    """Publish sampled pinhole pixels, matched calibration and source provenance.

    DS field of view and pitch are in degrees, with positive pitch downwards.
    The sampling rows always refer to source presentation timestamps.
    """
    total = len(sources) * (2 * len(rows) + 1) + 1

    def step_completed(count: int) -> None:
        if progress_fraction is not None:
            progress_fraction(count / total)

    root.mkdir(parents=True, exist_ok=True)
    samples = []
    for row in rows:
        pts = [
            source.times[index]
            for source, index in zip(sources, row.indices, strict=True)
        ]
        samples.append(
            {
                "time_s": str(row.seconds),
                "source_frames": list(row.indices),
                "source_times_s": [str(t) for t in pts],
                "capture_time_s": float(row.seconds),
                "capture_camera_times_s": [float(t) for t in pts],
            }
        )
    manifest = {
        "fps": str(rate),
        "range_s": [str(rows[0].seconds), str(end)],
        "sources": [
            {
                "camera": s.name,
                "video": str(s.path),
                "fps": str(s.rate),
                "size": [s.width, s.height],
            }
            for s in sources
        ],
        "source_calibration": cameras,
        "reference_frame": reference_frame,
        "samples": samples,
    }
    if is_demo:
        manifest["is_demo"] = True
    if cameras and any(
        camera.get("camera_model") == "double_sphere" for camera in cameras
    ):
        manifest["ds_rectification"] = {
            "horizontal_fov_deg": ds_fov_deg,
            "pitch_deg": ds_pitch_deg,
        }
    if result_root is not None and result_root != root:
        manifest["result_root"] = str(result_root.resolve())
    folder = root / uuid4().hex
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=root) as pending:
        manifest["calibration"] = _extract(
            sources,
            rows,
            Path(pending),
            progress,
            source_cameras=cameras,
            ds_fov_deg=ds_fov_deg,
            ds_pitch_deg=ds_pitch_deg,
            frame_written=step_completed,
        )
        capture = Capture(Path(pending), manifest)
        image_count = len(sources) * len(rows)
        write_sample_videos(
            capture,
            progress,
            step_completed=(
                None
                if progress_fraction is None
                else lambda count: step_completed(image_count + count)
            ),
        )
        write_json(capture.folder / "samples.json", manifest)
        capture.record()
        capture.folder.rename(folder)
    capture.folder = folder
    step_completed(total)
    return capture
