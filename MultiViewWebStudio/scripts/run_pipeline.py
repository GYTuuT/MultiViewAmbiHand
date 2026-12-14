"""Run the same calibrated capture stages as the web studio without a browser."""

import os
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2

sys.path.insert(0, os.getcwd())

from MultiViewWebStudio.backend.capture.clips import CLIP_ROOT, clip_ds_angles, read_clip
from MultiViewWebStudio.backend.capture.sampling import (
    prepare_capture,
    sampling_plan,
    write_sample_videos,
)
from MultiViewWebStudio.backend.run import STUDIO_RUN_ROOT, Capture
from MultiViewWebStudio.backend.stages import STAGES
from MultiViewWebStudio.backend.workflow import execute_real_stage


@dataclass(frozen=True)
class RunConfig:
    clip: str = "mobile_phone_book_subject_2"
    device: str = "cuda:0"
    start_s: Fraction = Fraction(0)
    end_s: Fraction | None = None
    fps: Fraction = Fraction(30)
    existing_run: Path | None = None
    stages: tuple[str, ...] = STAGES


def main(config: RunConfig) -> None:
    """Create a run from a built video fixture or continue an extracted run."""
    cv2.setNumThreads(2)
    if config.existing_run is None:
        clip = CLIP_ROOT / config.clip
        sources, calibration = read_clip(clip)
        fov_deg, pitch_deg = clip_ds_angles(clip.name)
        end = (
            config.end_s if config.end_s is not None else min(s.end for s in sources)
        )
        rows = sampling_plan(sources, config.start_s, end, config.fps)
        run = prepare_capture(
            STUDIO_RUN_ROOT / "runs",
            sources,
            rows,
            config.fps,
            end,
            calibration,
            lambda message: print(message, flush=True),
            reference_frame=sources[0].name,
            ds_fov_deg=fov_deg,
            ds_pitch_deg=pitch_deg,
        )
    else:
        run = Capture.open(config.existing_run)
        if any(not path.is_file() for path in run.sampled_paths):
            write_sample_videos(run, lambda message: print(message, flush=True))
    print(f"Run: {run.folder}", flush=True)
    stages = (
        stage
        for configured in config.stages
        for stage in (
            ("pose", "heatmap") if configured == "per_view" else (configured,)
        )
    )
    for stage in stages:
        execute_real_stage(
            run, stage, config.device, lambda message: print(message, flush=True)
        )
        print(f"{stage}: {run.outputs[stage]}", flush=True)


if __name__ == "__main__":
    main(RunConfig())
