"""Prepare sampled runs and publish real or demo stage outputs."""

import fcntl
import json
import shutil
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

from . import demo
from .artifacts import STAGE_FILES, write_json
from .reports.observations import observe
from .reports.report import write_report
from .run import Capture
from .stages import record_stage, stage_inputs, stage_ready

__all__ = ["execute_stage", "execute_real_stage"]
_COMPUTE_LOCK = Lock()


def _stage_root(capture: Capture, stage: str) -> Path:
    result_root = capture.manifest.get("result_root")
    if stage == "selection" and result_root:
        folder = Path(result_root) / capture.folder.name
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    return capture.folder


def execute_stage(
    run: Capture,
    stage: str,
    candidate: int,
    progress: Callable[[str], None],
    *,
    progress_fraction: Callable[[float], None] | None = None,
) -> None:
    """Dispatch the demo or the shared real stage and publish its artifacts."""
    if not run.is_demo:
        import torch

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        execute_real_stage(
            run, stage, device, progress, progress_fraction=progress_fraction
        )
        return

    cameras = run.cameras or demo.calibrations(
        [(s["size"][0], s["size"][1]) for s in run.manifest["sources"]]
    )
    if not stage_ready(run, stage):
        raise ValueError("请先完成上一步")
    if stage == "selection" and not run.calibrated:
        raise ValueError("请先关联与相机匹配的标定并抽帧")
    root = _stage_root(run, stage)
    with TemporaryDirectory(prefix=f".{stage}-", dir=root) as temporary:
        folder = Path(temporary)
        prev = None
        start = float(Fraction(run.samples[0]["time_s"]))
        count = len(run.samples)
        for i, row in enumerate(run.samples):
            t = float(Fraction(row["time_s"]))
            elapsed = t - start
            if stage == "detection":
                obs = demo.detect(t, elapsed, cameras)
            elif stage in ("pose", "heatmap"):
                current = observe(
                    run.outputs["detection"], "detection", i, len(cameras), demo=True
                )
                obs = demo.estimate(stage, t, elapsed, cameras, current, prev)
                prev = current
            else:
                heatmap_stage = "heatmap" if "heatmap" in run.outputs else "per_view"
                obs = demo.select(
                    t,
                    cameras,
                    observe(
                        run.outputs[heatmap_stage],
                        heatmap_stage,
                        i,
                        len(cameras),
                        demo=True,
                    ),
                    candidate,
                )
            (folder / f"{i}.json").write_text(json.dumps(obs))
            progress(f"计算观测 · {i + 1}/{count}")
            if progress_fraction is not None:
                progress_fraction((i + 1) / (2 * count))

        _publish_report(run, stage, folder, progress, progress_fraction, demo=True)
        final = folder.rename(root / f"{stage}-{uuid4().hex[:12]}")
    record_stage(run, stage, final)


def _publish_report(
    capture: Capture,
    stage: str,
    folder: Path,
    progress: Callable[[str], None],
    progress_fraction: Callable[[float], None] | None,
    *,
    demo: bool = False,
) -> None:
    # Inference and video generation have independent rates, so divide the
    # bar into two phases and report completed units within each phase.
    def report_fraction(fraction: float) -> None:
        if progress_fraction is not None:
            progress_fraction((1 + fraction) / 2)

    report_fraction(0.0)
    write_report(
        capture,
        stage,
        folder,
        progress,
        demo=demo,
        progress_fraction=report_fraction,
    )


def execute_real_stage(
    capture: Capture,
    stage: str,
    device: str,
    progress: Callable[[str], None],
    *,
    progress_fraction: Callable[[float], None] | None = None,
) -> None:
    """Run or resume one stage and publish it as a unit with its decoded report.

    The current upstream publication identifies downstream inputs. A failed
    attempt leaves the prior output snapshot visible. Only detection raw
    chunks and fully written stage H5 files can resume from a pending attempt.
    """

    def inference_fraction(fraction: float) -> None:
        if progress_fraction is not None:
            progress_fraction(fraction / 2)

    with (capture.folder / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        capture.refresh()
        upstream = stage_inputs(capture, stage)
        if upstream is None:
            raise ValueError("请先完成上一步")
        stage_root = _stage_root(capture, stage)
        pending = stage_root / f".{stage}-pending"
        binding = {
            "capture": capture.manifest,
            "upstream": [path.parent.name for path in upstream]
            if upstream
            else None,
            "device": device,
        }
        origin = pending / "inputs.json"
        if pending.is_dir() and (
            not origin.is_file() or json.loads(origin.read_text()) != binding
        ):
            shutil.rmtree(pending)
        pending.mkdir(exist_ok=True)
        write_json(origin, binding)
        output = pending / STAGE_FILES[stage]
        if not output.is_file():
            progress("等待推理设备")
            with _COMPUTE_LOCK:
                if stage == "detection":
                    from .inference.detection import detect

                    detect(
                        capture,
                        pending,
                        device,
                        progress,
                        progress_fraction=inference_fraction,
                    )
                elif stage in ("pose", "heatmap"):
                    from .inference.prediction import predict

                    predict(
                        capture,
                        stage,
                        upstream[0],
                        output,
                        device,
                        progress,
                        progress_fraction=inference_fraction,
                    )
                else:
                    from .inference.selection import select

                    select(
                        capture,
                        upstream[0],
                        output,
                        device,
                        progress,
                        heatmap_path=upstream[1] if len(upstream) == 2 else None,
                        progress_fraction=inference_fraction,
                    )
        _publish_report(capture, stage, pending, progress, progress_fraction)
        final = pending.rename(stage_root / f"{stage}-{uuid4().hex[:12]}")
        record_stage(capture, stage, final)
