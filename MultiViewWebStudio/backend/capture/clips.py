"""Read synchronized MP4 streams in the order defined by their calibration."""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path

from ProjectPathManager import PROJECT_PATH_MANAGER

from .calibration import (
    DEFAULT_DS_FOV_DEG,
    DEFAULT_DS_PITCH_DEG,
    Camera,
    read_calibration,
)
from .media import Source, capture_timing_mismatches, probe

__all__ = ["CLIP_ROOT", "clip_ds_angles", "read_clip"]

CLIP_ROOT = PROJECT_PATH_MANAGER.repo_root / "MultiViewWebStudio" / ".built_in_clips"


def clip_ds_angles(name: str) -> tuple[float, float]:
    """Return the built-in clip's default horizontal FOV and downward pitch in degrees."""
    if name.startswith("ego_mocap_"):
        return 125.0, 20.0
    return DEFAULT_DS_FOV_DEG, DEFAULT_DS_PITCH_DEG


def read_clip(
    folder: Path,
    on_progress: Callable[[int, int, int, int | None], None] | None = None,
) -> tuple[list[Source], list[Camera]]:
    """Check that the packaged views share the same video timestamps.

    The optional callback receives the current zero-based view index, number of
    views, scanned frames and declared frame count for that view.
    """
    content = (folder / "calibration.json").read_bytes()
    calibration = json.loads(content)
    videos = {p.stem: p for p in folder.glob("*.mp4") if p.is_file()}
    if (
        not isinstance(calibration, dict)
        or len(calibration) < 2
        or calibration.keys() != videos.keys()
    ):
        raise ValueError(
            f"{folder}: 请提供至少两路 MP4，文件名须与标定中的相机名一一对应"
        )
    sources = [
        probe(
            videos[name],
            name,
            partial(on_progress, view, len(calibration))
            if on_progress is not None
            else None,
        )
        for view, name in enumerate(calibration)
    ]
    if any(
        capture_timing_mismatches([(s.rate, s.end - s.times[0]) for s in sources])
    ):
        raise ValueError(
            f"{folder}: 视频须使用相同帧率，且时长差须同时不超过 0.5 秒和最短视频的 5%"
        )
    if any(source.times != sources[0].times for source in sources[1:]):
        raise ValueError(f"{folder}: 各视角 MP4 的显示时间戳不一致")
    cameras = read_calibration(
        content,
        list(calibration),
        [(s.width, s.height) for s in sources],
        legacy=True,
    )
    return sources, cameras
