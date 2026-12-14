"""Dependencies and publication rules for the four processing stages."""

from pathlib import Path

from .artifacts import STAGE_FILES
from .run import Capture

__all__ = ["STAGES", "stage_inputs", "stage_ready", "record_stage"]

STAGES = tuple(STAGE_FILES)


def stage_inputs(capture: Capture, stage: str) -> tuple[Path, ...] | None:
    if stage == "detection":
        return ()
    if stage in ("pose", "heatmap"):
        folder = capture.outputs.get("detection")
        return (folder / STAGE_FILES["detection"],) if folder else None
    pose = capture.outputs.get("pose")
    heatmap = capture.outputs.get("heatmap")
    if pose and heatmap:
        return pose / STAGE_FILES["pose"], heatmap / STAGE_FILES["heatmap"]
    legacy = capture.outputs.get("per_view")
    return (legacy / "predictions.h5",) if legacy else None


def stage_ready(capture: Capture, stage: str) -> bool:
    """Check that the currently published capture has the stage's inputs."""
    return stage_inputs(capture, stage) is not None


def record_stage(capture: Capture, stage: str, folder: Path) -> None:
    if stage == "detection":
        capture.record({stage: folder})
        return
    obsolete = (
        {"selection", "per_view"} if stage in ("pose", "heatmap") else {"selection"}
    )
    outputs = {
        key: path for key, path in capture.outputs.items() if key not in obsolete
    }
    capture.record({**outputs, stage: folder})
