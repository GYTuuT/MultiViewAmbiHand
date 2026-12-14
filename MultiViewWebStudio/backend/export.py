"""Copy a published Studio result snapshot to a server-side directory."""

from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from uuid import uuid4

from .artifacts import STAGE_FILES, camera_video_paths
from .run import Capture
from .stages import STAGES

__all__ = ["export_run"]


def export_run(run: Capture, destination: Path) -> Path:
    """Export the sampled media and four inference artifacts as one directory.

    Parameters
    ----------
    run : Capture
        Completed real run. The current stage pointers supply one snapshot even
        when the workbench also has a pending attempt.
    destination : Path
        Absolute server-side parent directory, created when necessary.

    Returns
    -------
    Path
        Newly published directory containing the sample mapping and videos,
        stage H5 files and per-camera overlays. Each export uses a fresh folder.
    """
    if not destination.is_absolute():
        raise ValueError("Enter an absolute server path")
    outputs = run.outputs
    if run.is_demo or any(stage not in outputs for stage in STAGES):
        raise ValueError("Export requires all four types of processed results")
    destination.mkdir(parents=True, exist_ok=True)
    exported = destination / f"{run.folder.name}-{uuid4().hex[:12]}"
    with TemporaryDirectory(prefix=".studio-export-", dir=destination) as pending:
        folder = Path(pending)
        sampled = folder / "sampled"
        sampled.mkdir()
        copy2(run.folder / "samples.json", sampled / "samples.json")
        for index, source in enumerate(run.sampled_paths):
            copy2(source, sampled / f"camera-{index}.mp4")
        for stage in STAGES:
            source = outputs[stage]
            target = (
                folder / "estimate" / stage
                if stage in ("pose", "heatmap")
                else folder / stage
            )
            target.mkdir(parents=True)
            for name in (STAGE_FILES[stage], "coverage.json"):
                copy2(source / name, target / name)
            for video in camera_video_paths(source, len(run.names)):
                copy2(video, target / video.name)
        folder.rename(exported)
    return exported
