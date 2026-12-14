"""Local HTTP entry point for the Vue multiview hand workstation."""

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from shutil import rmtree
from subprocess import CalledProcessError
from typing import Annotated, Literal
from uuid import uuid4

sys.path.insert(0, os.getcwd())

import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from MultiViewWebStudio.backend.capture.clips import CLIP_ROOT, clip_ds_angles, read_clip
from MultiViewWebStudio.backend.capture.media import probe
from MultiViewWebStudio.backend.demo import make_demo
from MultiViewWebStudio.backend.export import export_run
from MultiViewWebStudio.backend.reports.mesh import decode_mesh_sequence
from MultiViewWebStudio.backend.run import STUDIO_RUN_ROOT
from MultiViewWebStudio.imports import read_upload
from MultiViewWebStudio.preflight import ImportDraft, VideoHeader
from MultiViewWebStudio.state import DRAFT_FIELDS, WebSession
from MultiViewWebStudio.text import Translator

__all__ = ["create_app"]
DIST = Path(__file__).resolve().parent / "frontend" / "dist"
BLOCK_FRAMES = 120


class Job(BaseModel):
    stage: Literal["input", "detection", "pose", "heatmap", "selection"]
    start: str
    end: str
    fps: str
    ds_fov_deg: str
    ds_pitch_deg: str


class Settings(BaseModel):
    intermediate: str
    result: str


class Export(BaseModel):
    directory: str


class Preflight(BaseModel):
    videos: list[dict | None]
    names: list[str]
    calibration: str | None
    locale: Literal["zh-CN", "en"]


@contextmanager
def _operation(session: WebSession):
    session.require_idle()
    session.busy = True
    session.notify()
    try:
        yield
    except (OSError, ValueError, KeyError, TypeError, CalledProcessError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        session.busy = False
        session.import_scan = None
        session.notify(True)


async def from_session(request: Request, sid: str) -> WebSession:
    session = request.app.state.sessions.get(sid)
    if session is None:
        raise HTTPException(404, "Session expired")
    return session


Tab = Annotated[WebSession, Depends(from_session)]


def create_app(root: Path) -> FastAPI:
    sessions: dict[str, WebSession] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        paths, cameras = await asyncio.to_thread(make_demo, root / "demo")
        sources = await asyncio.to_thread(
            lambda: [probe(path, path.stem) for path in paths]
        )
        app.state.demo = sources, cameras
        yield
        for session in sessions.values():
            if session.expiry:
                session.expiry.cancel()

    api = FastAPI(lifespan=lifespan)
    api.state.sessions = sessions

    def expire_later(s: WebSession):
        if s.expiry:
            s.expiry.cancel()

        def expire():
            if s.busy or s.mesh_done is not None:
                expire_later(s)
            elif not s.listeners:
                sessions.pop(s.sid, None)

        s.expiry = s.loop.call_later(1800, expire)

    @api.post("/api/sessions", status_code=201)
    async def start():
        session = WebSession(root, *api.state.demo)
        sessions[session.sid] = session
        expire_later(session)
        return {"sid": session.sid}

    @api.get("/api/sessions/{sid}")
    async def state(s: Tab):
        return s.snapshot()

    @api.get("/api/sessions/{sid}/events")
    async def events(s: Tab):
        async def stream() -> AsyncIterator[str]:
            wake = asyncio.Event()
            s.listeners[wake] = True
            wake.set()
            try:
                while True:
                    await wake.wait()
                    full = s.listeners[wake]
                    s.listeners[wake] = False
                    wake.clear()
                    kind, payload = (
                        ("snapshot", s.snapshot())
                        if full
                        else ("activity", s.activity())
                    )
                    yield f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    # Coalesce per-frame progress while keeping end-of-job publication visible.
                    await asyncio.sleep(0.08)
            finally:
                del s.listeners[wake]
                expire_later(s)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @api.post("/api/sessions/{sid}/jobs", status_code=202)
    async def submit(s: Tab, job: Job):
        s.require_idle()
        for field in DRAFT_FIELDS:
            setattr(s, field, getattr(job, field))
        s.job_id = uuid4().hex
        s.submit(job.stage)
        if s.task:
            s.task.add_done_callback(lambda _: s.publish())
        s.notify(True)
        return {"job_id": s.job_id}

    @api.get("/api/sessions/{sid}/files/{publication}/{name}")
    async def media(s: Tab, publication: str, name: str):
        path = s.files.get((publication, name))
        if path is None:
            raise HTTPException(404)
        return FileResponse(path, filename=name if "." in name else None)

    @api.put("/api/sessions/{sid}/settings")
    async def save(s: Tab, settings: Settings):
        s.require_idle()
        try:
            s.save_storage(settings.intermediate, settings.result)
        except (OSError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        s.notify(True)

    @api.post("/api/sessions/{sid}/export")
    async def export(s: Tab, data: Export):
        if s.run is None:
            raise HTTPException(409, "请先完成抽帧及四类处理结果")
        # Exports may overlap a rerun. Capture its currently published output pointers.
        published = replace(s.run)
        try:
            path = await asyncio.to_thread(
                export_run, published, Path(data.directory)
            )
        except (OSError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"directory": str(path)}

    def clips():
        return {
            p.parent.name: p.parent
            for p in sorted(CLIP_ROOT.glob("*/calibration.json"))
        }

    @api.get("/api/clips")
    async def list_clips():
        return list(clips())

    @api.post("/api/sessions/{sid}/clips/{name}")
    async def clip(s: Tab, name: str):
        path = clips().get(name)
        if path is None:
            raise HTTPException(404)
        with _operation(s):
            sources, cameras = await asyncio.to_thread(read_clip, path, s.scan)
            clock = sources[0]
            rate = min(clock.rate, 1 / max(b - a for a, b in pairwise(clock.times)))
            s.apply_sources(
                sources,
                cameras,
                f"clip.{name}",
                rate,
                reference_frame=clock.name,
                ds_angles=clip_ds_angles(name),
            )
            s.source_id = uuid4().hex
            s.publish()

    @api.post("/api/sessions/{sid}/preflight")
    async def preflight(s: Tab, data: Preflight):
        t = Translator()
        t.locale = data.locale
        try:
            draft = ImportDraft(
                [
                    VideoHeader.from_browser(item) if item else None
                    for item in data.videos
                ],
                data.names,
                data.calibration.encode() if data.calibration is not None else None,
            )
            if len(draft.names) < 2 or len(draft.names) != len(draft.headers):
                return {"ready": False, "message": t("import_invalid_names")}
            ready, message = draft.readiness(t)
            errors, _ = draft.timing_feedback(t)
        except (KeyError, ValueError, TypeError, ArithmeticError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"ready": ready, "message": message, "errors": errors}

    @api.post("/api/sessions/{sid}/imports")
    async def upload(
        request: Request,
        s: Tab,
        names: Annotated[list[str], Form()],
        calibration: Annotated[UploadFile, File()],
        videos: Annotated[list[UploadFile], File()],
        locale: Annotated[Literal["en", "zh-CN"], Form()] = "zh-CN",
    ):
        with _operation(s):
            sources, cameras, rate = await asyncio.to_thread(
                read_upload,
                s,
                [n.strip() for n in names],
                videos,
                await calibration.read(),
                locale,
            )
            if await request.is_disconnected():
                await asyncio.to_thread(rmtree, sources[0].path.parent)
                return
            s.apply_sources(sources, cameras, "custom_title", rate)
            s.source_id = uuid4().hex
            s.publish()

    @api.post("/api/sessions/{sid}/mesh/{publication}")
    async def prepare_mesh(s: Tab, publication: str):
        result, run = s.mesh_result, s.run
        if result is None or run is None or result.name != publication:
            raise HTTPException(404)
        count = len(run.samples)
        if s.mesh is None:
            if s.mesh_done is not None:
                raise HTTPException(409, "Mesh decoding in progress")
            s.mesh_done = 0
            s.notify()

            def progress(done: int) -> bool:
                if s.mesh_result != result:
                    return False
                s.mesh_done = done
                s.loop.call_soon_threadsafe(s.notify)
                return True

            try:
                sequence = await asyncio.to_thread(
                    decode_mesh_sequence, result, count, run.is_demo, progress
                )
                if sequence is None or s.mesh_result != result:
                    raise HTTPException(409, "Selection changed")
                s.mesh = sequence
            finally:
                if s.mesh_result == result:
                    s.mesh_done = None
                    s.notify()
        mesh = s.mesh
        return {
            "url": f"/api/sessions/{s.sid}/mesh/{publication}",
            "count": count,
            "rate": float(run.rate),
            "blockSize": BLOCK_FRAMES,
            "vertexCount": mesh.vertices.shape[2],
            "faces": [f.ravel().tolist() for f in mesh.faces],
            "bounds": [
                mesh.lower_reference_m.tolist(),
                mesh.upper_reference_m.tolist(),
            ],
        }

    @api.get("/api/sessions/{sid}/mesh/{publication}/{block}")
    async def mesh_block(s: Tab, publication: str, block: int):
        mesh = s.mesh
        start = block * BLOCK_FRAMES
        if (
            mesh is None
            or s.mesh_result is None
            or s.mesh_result.name != publication
            or not 0 <= start < len(mesh.vertices)
        ):
            raise HTTPException(404)
        rows = slice(start, start + BLOCK_FRAMES)
        return Response(
            mesh.vertices[rows].tobytes() + mesh.valid[rows].tobytes(),
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store"},
        )

    api.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
    return api


if __name__ == "__main__":
    uvicorn.run(create_app(STUDIO_RUN_ROOT), host="127.0.0.1", port=8096)
