"""Verify uploaded camera groups before replacing a tab's active capture."""

from fractions import Fraction
from functools import partial
from pathlib import Path
from shutil import copyfileobj, rmtree
from uuid import uuid4

from fastapi import HTTPException, UploadFile

from .backend.capture.calibration import read_calibration
from .backend.capture.media import probe
from .preflight import ImportDraft, VideoHeader
from .text import Translator

from .state import WebSession

__all__ = ["read_upload"]


def read_upload(
    session: WebSession,
    names: list[str],
    videos: list[UploadFile],
    calibration: bytes,
    locale: str,
):
    if (
        len(videos) < 2
        or len(names) != len(videos)
        or not all(names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("至少需要两路视频，每路使用唯一的非空相机名。")
    folder = session.root / "uploads" / uuid4().hex
    folder.mkdir(parents=True)
    committed = False
    try:
        sources = []
        for i, (name, video) in enumerate(zip(names, videos, strict=True)):
            path = folder / f"camera-{i}{Path(video.filename or '').suffix}"
            with path.open("wb") as target:
                copyfileobj(video.file, target)
            sources.append(probe(path, name, partial(session.scan, i, len(videos))))
        headers = [
            VideoHeader(
                video.filename or source.path.name,
                (source.width, source.height),
                (source.rate, source.end - source.times[0]),
            )
            for source, video in zip(sources, videos, strict=True)
        ]
        t = Translator()
        t.locale = locale
        draft = ImportDraft(
            headers=[*headers],
            names=names,
            no_overlap=max(s.times[0] for s in sources)
            >= min(s.end for s in sources),
        )
        errors, _ = draft.timing_feedback(t)
        if errors:
            raise HTTPException(
                422,
                {
                    "errors": errors,
                    "summaries": [
                        f"{header.filename} · {header.summary(t)}"
                        for header in headers
                    ],
                },
            )
        try:
            cameras = read_calibration(
                calibration, names, [(s.width, s.height) for s in sources]
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{t('calibration_failed')} · {exc}") from exc
        committed = True
        return sources, cameras, min(Fraction(10), sources[0].rate)
    finally:
        if not committed:
            rmtree(folder)
