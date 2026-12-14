"""Encode stage reports, validate their clocks and count sampled-row coverage."""

import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from fractions import Fraction
from itertools import chain
from pathlib import Path

import numpy as np

from common.utils.io.h5_store import open_h5_readonly

from ..artifacts import HAND_NAMES, STAGE_FILES, camera_video_paths, write_json
from ..capture.media import validate_video, video_writer
from ..run import Capture
from .mesh import SelectionMeshRenderer
from .observations import observation_reader, observe
from .overlays import COLORS, overlay, report_frame

__all__ = ["write_report"]


def _initial_coverage(stage: str, count: int, views: int) -> dict:
    if stage == "selection":
        return {
            "frames": count,
            "hands": dict.fromkeys(HAND_NAMES, 0),
            "both_valid": 0,
        }
    coverage = {
        "frames": count,
        "views": [dict.fromkeys(HAND_NAMES, 0) for _ in range(views)],
    }
    if stage == "pose":
        coverage["motion_edges"] = 0
    return coverage


def _count_row(coverage: dict, stage: str, obs: dict, demo: bool) -> None:
    if stage == "selection":
        valid_sides = [
            name for name in HAND_NAMES if obs["hands"][name]["xyz_m"] is not None
        ]
        for name in valid_sides:
            coverage["hands"][name] += 1
        coverage["both_valid"] += len(valid_sides) == len(HAND_NAMES)
        return
    for counts, hands in zip(coverage["views"], obs["views"], strict=True):
        for name, hand in hands.items():
            if stage == "detection":
                valid = hand["box"] is not None
            elif stage == "pose":
                valid = hand is not None
                if valid:
                    coverage["motion_edges"] += int(
                        hand["motion_valid" if demo else "pair_valid"]
                    )
            else:
                valid = hand is not None and bool(np.any(hand["confidence"]))
            counts[name] += valid


def _render_rows(
    capture: Capture,
    stage: str,
    read_row: Callable[[int], dict],
    coverage: dict,
    demo: bool,
) -> Iterator[list[np.ndarray]]:
    names = capture.names
    mesh = SelectionMeshRenderer(capture, demo) if stage == "selection" else None
    prediction_stage = stage in ("pose", "heatmap")
    boxes = None
    if prediction_stage and not demo:
        with open_h5_readonly(
            capture.outputs["detection"] / STAGE_FILES["detection"]
        ) as store:
            boxes = store.read("slots/bbox_xyxy")

    for row, sample in enumerate(capture.samples):
        obs = read_row(row)
        _count_row(coverage, stage, obs, demo)
        images = [capture.image(row, view) for view in range(len(names))]
        if mesh is not None:
            camera_frames = mesh.render(images, obs["hands"], COLORS)
        else:
            row_boxes = boxes[row] if boxes is not None else None
            if prediction_stage and demo:
                detected = observe(
                    capture.outputs["detection"],
                    "detection",
                    row,
                    len(names),
                    demo=True,
                )
                row_boxes = [
                    [hands[name]["box"] for name in HAND_NAMES]
                    for hands in detected["views"]
                ]
            camera_frames = [
                overlay(
                    image,
                    stage,
                    obs,
                    view,
                    detection_boxes=row_boxes[view]
                    if row_boxes is not None
                    else None,
                )
                for view, image in enumerate(images)
            ]
        if stage in ("selection", "detection"):
            seconds = (
                float(Fraction(sample["time_s"]))
                if demo
                else float(sample["capture_time_s"])
            )
            composite = report_frame(
                camera_frames if mesh is not None else images,
                names,
                stage,
                obs,
                row,
                seconds,
                demo=demo,
            )
            yield [composite, *camera_frames]
        else:
            yield camera_frames


def write_report(
    capture: Capture,
    stage: str,
    folder: Path,
    progress: Callable[[str], None],
    *,
    demo: bool = False,
    progress_fraction: Callable[[float], None] | None = None,
) -> None:
    """Publish per-camera videos and row coverage after checking every output stream."""
    count, views, rate = len(capture.samples), len(capture.names), capture.rate
    coverage = _initial_coverage(stage, count, views)
    with (
        tempfile.TemporaryDirectory(prefix=".report-", dir=folder) as temporary,
        observation_reader(folder, stage, views, demo=demo) as read_row,
    ):
        paths = camera_video_paths(Path(temporary), views)
        if stage in ("detection", "selection"):
            paths.insert(0, Path(temporary) / "report.mp4")
        total = count + len(paths)
        rows = _render_rows(capture, stage, read_row, coverage, demo)
        first = next(rows)
        with ExitStack() as encoders:
            writers = [
                encoders.enter_context(
                    video_writer(path, rate, frame.shape[1], frame.shape[0])
                )
                for path, frame in zip(paths, first, strict=True)
            ]
            for row, frames in enumerate(chain((first,), rows), start=1):
                for write, frame in zip(writers, frames, strict=True):
                    write(frame)
                progress(f"生成视频 · {row}/{count}")
                if progress_fraction is not None:
                    progress_fraction(row / total)
        for index, path in enumerate(paths, start=1):
            progress(f"校验视频 · {index}/{len(paths)}")
            validate_video(path, count, rate)
            if progress_fraction is not None:
                progress_fraction((count + index) / total)
        for path in paths:
            path.replace(folder / path.name)
        write_json(folder / "coverage.json", coverage)
