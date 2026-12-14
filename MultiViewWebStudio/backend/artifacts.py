"""Publish JSON and stage references on the capture filesystem."""

import json
from pathlib import Path
from uuid import uuid4

__all__ = ["HAND_NAMES", "STAGE_FILES", "camera_video_paths", "write_json"]

HAND_NAMES = ("left", "right")

STAGE_FILES = {
    "detection": "detection.h5",
    "pose": "pose.h5",
    "heatmap": "heatmap.h5",
    "selection": "results.h5",
}


def camera_video_paths(folder: Path, num_views: int) -> list[Path]:
    """Return the per-camera result paths in the capture's view order."""
    return [folder / f"camera-{view}.mp4" for view in range(num_views)]


def write_json(path: Path, value: object) -> None:
    """Publish a JSON document atomically, retaining the previous file on error."""
    pending = path.with_name(f".{path.name}-{uuid4().hex}")
    try:
        pending.write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"
        )
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
