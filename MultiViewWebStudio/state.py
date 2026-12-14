"""Tab-scoped processing state and published HTTP media for the browser workspace."""

import asyncio
import json
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

from .backend.artifacts import STAGE_FILES, camera_video_paths
from .backend.capture.calibration import Camera
from .backend.capture.media import Source
from .backend.reports.mesh import MeshSequence
from .backend.stages import stage_ready
from .session import Session
from .text import Translator

__all__ = ["WebSession", "DRAFT_FIELDS"]
DRAFT_FIELDS = ("start", "end", "fps", "ds_fov_deg", "ds_pitch_deg")


class WebSession(Session):
    """A reconnectable tab with one processing task and result-scoped media URLs."""

    def __init__(self, root: Path, sources: list[Source], cameras: list[Camera]):
        super().__init__(root, sources, cameras)
        self.sid = uuid4().hex
        self.source_id = uuid4().hex
        self.job_id: str | None = None
        self.loop = asyncio.get_running_loop()
        self.listeners: dict[asyncio.Event, bool] = {}
        self.expiry: asyncio.TimerHandle | None = None
        self.mesh: MeshSequence | None = None
        self.mesh_result: Path | None = None
        self.mesh_done: int | None = None
        self.import_scan: tuple[int, int, int, int | None] | None = None
        self.files: dict[tuple[str, str], Path] = {}
        self.views: dict[str, dict] = {}
        self.en = Translator()
        self.en.locale = "en"
        self.load_storage()
        self.publish()

    def notify(self, full: bool = False) -> None:
        for event in self.listeners:
            self.listeners[event] |= full
            event.set()

    def progress(self, status: str) -> None:
        super().progress(status)
        self.loop.call_soon_threadsafe(self.notify)

    def _report_fraction(self, fraction: float) -> None:
        super()._report_fraction(fraction)
        self.loop.call_soon_threadsafe(self.notify)

    def scan(self, view: int, views: int, scanned: int, total: int | None) -> None:
        self.import_scan = view, views, scanned, total
        self.loop.call_soon_threadsafe(self.notify)

    def activity(self) -> dict:
        return {
            "busy": self.busy,
            "job_id": self.job_id,
            "stage": self.progress_stage,
            "failed": self.failed_stage,
            "message": self.status,
            "message_en": self.en.progress(self.status)
            if not self.failed_stage
            else self.status,
            "fraction": self.progress_fraction,
            "scan": self.import_scan,
            "mesh_done": self.mesh_done,
        }

    def publish(self) -> None:
        """Expose only complete publications, retaining stable URLs until a result changes."""
        files: dict[tuple[str, str], Path] = {}
        views: dict[str, dict] = {}
        run = self.run
        outputs = run.outputs if run else {}
        if outputs.get("selection") != self.mesh_result:
            self.mesh = None
            self.mesh_result = outputs.get("selection")
            self.mesh_done = None

        def add_view(
            stage: str,
            key: str,
            paths: list[Path],
            times: list[Fraction],
            start: Fraction,
            end: Fraction,
            rate: Fraction,
        ) -> dict:
            prefix = f"/api/sessions/{self.sid}/files/{key}"
            videos = []
            for i, (src, path, pts) in enumerate(
                zip(self.sources, paths, times, strict=True)
            ):
                name = f"camera-{i}"
                files[key, name] = path
                videos.append(
                    {"name": src.name, "pts": float(pts), "url": f"{prefix}/{name}"}
                )
            item = {
                "key": key,
                "sources": videos,
                "start": float(start),
                "end": float(end),
                "rate": float(rate),
                "downloads": {},
            }
            views[stage] = item
            return item

        source_times = [src.times[0] for src in self.sources]
        add_view(
            "source",
            self.source_id,
            [s.path for s in self.sources],
            source_times,
            max(source_times),
            min(s.end for s in self.sources),
            max(s.rate for s in self.sources),
        )
        if run:
            start = run.range_s[0]
            end = start + len(run.samples) / run.rate
            for stage, folder in {"sampled": run.folder, **outputs}.items():
                if stage != "sampled" and stage not in STAGE_FILES:
                    continue
                paths = (
                    run.sampled_paths
                    if stage == "sampled"
                    else camera_video_paths(folder, len(self.sources))
                )
                key = folder.name
                item = add_view(
                    stage, key, paths, [start] * len(paths), start, end, run.rate
                )
                names = ["samples.json"] if stage == "sampled" else []
                if stage != "sampled":
                    old = self.views.get(stage, {})
                    item["coverage"] = (
                        old["coverage"]
                        if old.get("key") == key
                        else json.loads((folder / "coverage.json").read_text())
                    )
                    if not self.is_demo:
                        names.append(STAGE_FILES[stage])
                if stage == "detection":
                    names.append("report.mp4")
                for name in names:
                    files[key, name] = folder / name
                    item["downloads"][name] = (
                        f"/api/sessions/{self.sid}/files/{key}/{name}"
                    )
        self.files, self.views = files, views
        self.notify(True)

    def snapshot(self) -> dict:
        run = self.run
        return {
            "sid": self.sid,
            "title": self.title,
            "demo": self.is_demo,
            "ds": self.has_double_sphere,
            "draft": {key: getattr(self, key) for key in DRAFT_FIELDS},
            "views": self.views,
            "cameras": [
                {
                    "name": s.name,
                    "width": s.width,
                    "height": s.height,
                    "rate": str(s.rate),
                }
                for s in self.sources
            ],
            "samples": len(run.samples) if run else 0,
            "sample_range": [float(x) for x in run.range_s] if run else [],
            "sample_settings": (
                {
                    "start": str(run.range_s[0]),
                    "end": str(run.range_s[1]),
                    "fps": str(run.rate),
                    **(
                        {
                            "ds_fov_deg": run.manifest["ds_rectification"][
                                "horizontal_fov_deg"
                            ],
                            "ds_pitch_deg": run.manifest["ds_rectification"][
                                "pitch_deg"
                            ],
                        }
                        if self.has_double_sphere
                        else {}
                    ),
                }
                if run
                else None
            ),
            "ready": ["input"]
            + ([s for s in STAGE_FILES if stage_ready(run, s)] if run else []),
            "storage": {
                "intermediate": str(self.intermediate_root or self.root / "runs"),
                "result": str(
                    self.result_root or self.intermediate_root or self.root / "runs"
                ),
                "export": str(self.root / "exports"),
            },
            "activity": self.activity(),
        }

    def require_idle(self) -> None:
        if self.busy:
            raise HTTPException(409, "请等待当前任务完成")
