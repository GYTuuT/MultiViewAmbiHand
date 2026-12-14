"""Tab-scoped sampling settings and asynchronous studio jobs."""

import asyncio
import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryFile

from .backend.artifacts import write_json
from .backend.capture.calibration import (
    DEFAULT_DS_FOV_DEG,
    DEFAULT_DS_PITCH_DEG,
    Camera,
    validate_ds_angles,
)
from .backend.capture.media import Source
from .backend.capture.sampling import prepare_capture, sampling_plan
from .backend.run import Capture
from .backend.workflow import execute_stage

__all__ = ["Session"]

_TASK_LABELS = {
    "input": "输入与抽帧",
    "detection": "手部检测",
    "selection": "多视角筛选",
    "pose": "估计人手位姿候选及运动增量",
    "heatmap": "估计人手关节热图",
}


@dataclass
class Session:
    """Capture draft and published run shared across reconnects of one tab."""

    root: Path
    sources: list[Source]
    calibration: list[Camera] | None
    title: str = "demo_title"
    start: str = "0"
    end: str = "4"
    fps: str = "10"
    ds_fov_deg: str = f"{DEFAULT_DS_FOV_DEG:g}"
    ds_pitch_deg: str = f"{DEFAULT_DS_PITCH_DEG:g}"
    run: Capture | None = None
    is_demo: bool = True
    clip_root: Path | None = None
    reference_frame: str = "calibration_reference"
    intermediate_root: Path | None = None
    result_root: Path | None = None
    busy: bool = False
    status: str = ""
    progress_stage: str | None = None
    progress_fraction: float = 0.0
    failed_stage: str | None = None
    revision: int = 0
    task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)

    def load_storage(self) -> None:
        try:
            settings = json.loads((self.root / "settings.json").read_text())
        except FileNotFoundError:
            return
        self.intermediate_root = Path(settings["intermediate_root"])
        self.result_root = Path(settings["result_root"])

    def save_storage(self, intermediate: str, result: str) -> None:
        """Set server-side output roots for the next extraction and persist both."""
        if self.busy:
            raise ValueError("请等待当前任务完成")
        intermediate_path = Path(intermediate.strip()).expanduser()
        result_path = Path(result.strip()).expanduser()
        if not intermediate_path.is_absolute() or not result_path.is_absolute():
            raise ValueError("请填写服务端目录的绝对路径")
        intermediate_path, result_path = (
            intermediate_path.resolve(),
            result_path.resolve(),
        )
        for path in dict.fromkeys((intermediate_path, result_path)):
            path.mkdir(parents=True, exist_ok=True)
            with TemporaryFile(dir=path):
                pass
        self.root.mkdir(parents=True, exist_ok=True)
        write_json(
            self.root / "settings.json",
            {
                "intermediate_root": str(intermediate_path),
                "result_root": str(result_path),
            },
        )
        self.intermediate_root, self.result_root = intermediate_path, result_path

    def apply_sources(
        self,
        sources: list[Source],
        calibration: list[Camera],
        title: str,
        fps: Fraction,
        *,
        reference_frame: str = "calibration_reference",
        ds_angles: tuple[float, float] = (DEFAULT_DS_FOV_DEG, DEFAULT_DS_PITCH_DEG),
    ) -> None:
        """Replace the current capture only after all selected sources have been checked."""
        self.sources, self.calibration, self.title = sources, calibration, title
        self.start = str(max(source.times[0] for source in sources))
        self.end = str(min(source.end for source in sources))
        self.fps = str(fps)
        self.reference_frame, self.is_demo = reference_frame, False
        self.run = None
        fov_deg, pitch_deg = ds_angles
        self.ds_fov_deg, self.ds_pitch_deg = f"{fov_deg:g}", f"{pitch_deg:g}"
        self.failed_stage = None

    @property
    def has_double_sphere(self) -> bool:
        return any(
            camera.get("camera_model") == "double_sphere"
            for camera in self.calibration or ()
        )

    def _ds_angles(self) -> tuple[float, float]:
        if not self.has_double_sphere:
            return DEFAULT_DS_FOV_DEG, DEFAULT_DS_PITCH_DEG
        try:
            fov_deg, pitch_deg = float(self.ds_fov_deg), float(self.ds_pitch_deg)
        except ValueError as exc:
            raise ValueError("请填写水平视场角和俯仰角") from exc
        validate_ds_angles(fov_deg, pitch_deg)
        return fov_deg, pitch_deg

    @property
    def sampling_current(self) -> bool:
        """Match draft settings to the published pixels and effective calibration."""
        if self.run is None:
            return False
        try:
            sampling = Fraction(self.fps), Fraction(self.start), Fraction(self.end)
            fov_deg, pitch_deg = self._ds_angles()
        except (ValueError, ZeroDivisionError):
            return False
        return sampling == (self.run.rate, *self.run.range_s) and (
            not self.has_double_sphere
            or self.run.manifest.get("ds_rectification")
            == {"horizontal_fov_deg": fov_deg, "pitch_deg": pitch_deg}
        )

    def progress(self, status: str) -> None:
        self.status = status

    def _report_fraction(self, fraction: float) -> None:
        self.progress_fraction = fraction

    def submit(self, stage: str) -> None:
        if self.busy:
            return
        self.busy = True
        self.failed_stage = None
        self.progress_stage = stage
        self.progress_fraction = 0.0
        self.progress("已排队")
        self.revision += 1
        self.task = asyncio.create_task(self._execute(stage))

    async def _execute(self, stage: str) -> None:
        try:
            if stage != "input" and not self.sampling_current:
                raise ValueError("抽帧或矫正设置已改变，请重新抽帧")
            if stage == "input":
                self.progress("计算采样映射")
                rate, start, end = (
                    Fraction(self.fps),
                    Fraction(self.start),
                    Fraction(self.end),
                )
                ds_fov_deg, ds_pitch_deg = self._ds_angles()
                plan = await asyncio.to_thread(
                    sampling_plan, self.sources, start, end, rate
                )
                self.run = await asyncio.to_thread(
                    prepare_capture,
                    self.intermediate_root or self.root / "runs",
                    self.sources,
                    plan,
                    rate,
                    end,
                    self.calibration,
                    self.progress,
                    reference_frame=self.reference_frame,
                    is_demo=self.is_demo,
                    ds_fov_deg=ds_fov_deg,
                    ds_pitch_deg=ds_pitch_deg,
                    result_root=self.result_root,
                    progress_fraction=self._report_fraction,
                )
            elif self.run:
                await asyncio.to_thread(
                    execute_stage,
                    self.run,
                    stage,
                    0,
                    self.progress,
                    progress_fraction=self._report_fraction,
                )
            else:
                raise ValueError("请先抽帧")
            self.progress(f"{_TASK_LABELS[stage]}已完成")
        except Exception as exc:
            self.failed_stage = self.progress_stage
            self.progress(str(exc))
        finally:
            self.busy = False
            self.progress_stage = None
            self.revision += 1
