"""Convert OakInk stream_release_v2 PNG frames to a cloned JPEG tree.

Run this script from the repository root:

```
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python \
    data/scripts/convert_oakink_stream_png_to_jpeg.py
```

Every ``*.png`` under ``<oakink>/image/stream_release_v2`` is re-encoded as a
``.jpg`` under ``<oakink>/image/stream_jpg`` with the directory structure
cloned from the source. Source PNG files are never modified or deleted. A run
skips targets that already exist, so an interrupted conversion resumes by
re-running the script; pass ``overwrite=True`` to re-encode existing targets.
Each JPEG is written through a same-directory temporary file and renamed into
place, so an interrupted write never leaves a truncated target that resume
would skip. Dataset readers, GroundTruth HDF5 files, and frame-name contracts
are untouched by this script.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, os.getcwd())

import cv2
from tqdm import tqdm

from common.utils.io import read_image_bgr
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG


@dataclass(frozen=True)
class OakInkStreamJpegConversionConfig:
    """Configure one OakInk stream PNG-to-JPEG conversion run.

    Attributes
    ----------
    source_dir : pathlib.Path
        PNG source tree root.
    target_dir : pathlib.Path
        JPEG destination tree root; created with the cloned structure.
    jpeg_quality : int
        OpenCV ``IMWRITE_JPEG_QUALITY`` value (1-100).
    max_workers : int
        Thread count for parallel decode/encode/IO.
    overwrite : bool
        Re-encode targets that already exist instead of skipping them.
    show_progress : bool
        Whether to render the conversion progress bar.
    """

    source_dir: Path = PATH_MNG.oakink.root / "image" / "stream_release_v2"
    target_dir: Path = PATH_MNG.oakink.root / "image" / "stream_jpg"
    jpeg_quality: int = 95
    max_workers: int = 8
    overwrite: bool = False
    show_progress: bool = True


@dataclass(frozen=True)
class ConversionSummary:
    """Summarize one completed or resumed conversion pass."""

    converted: int
    skipped_existing: int
    source_bytes: int
    target_bytes: int
    elapsed_seconds: float


def _convert_one(
    source_png: Path, target_jpg: Path, jpeg_quality: int
) -> tuple[int, int]:
    """Encode one PNG frame as a JPEG target; return (source, target) bytes."""

    image_bgr = read_image_bgr(source_png)
    encoded, buffer = cv2.imencode(
        ".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    )
    if not encoded:
        raise RuntimeError(f"JPEG encoding failed: {source_png}")
    temporary = target_jpg.with_name(target_jpg.name + ".tmp")
    temporary.write_bytes(buffer.tobytes())
    os.replace(temporary, target_jpg)
    return source_png.stat().st_size, int(buffer.nbytes)


def convert_stream_png_to_jpeg(
    config: OakInkStreamJpegConversionConfig,
) -> ConversionSummary:
    """Convert or resume one OakInk stream PNG-to-JPEG tree conversion.

    Parameters
    ----------
    config : OakInkStreamJpegConversionConfig
        Source and destination roots plus encoding and runtime settings.

    Returns
    -------
    ConversionSummary
        Counts and byte totals for the work performed by this pass.

    Side Effects
    ------------
    Walks the source tree, creates cloned destination directories, writes JPEG
    files, and atomically renames each into place. Any decode, encode, or write
    failure raises immediately, leaving already-completed targets for a
    resuming rerun.
    """

    source = Path(config.source_dir)
    target = Path(config.target_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Missing OakInk stream source directory: {source}")

    relatives = [
        os.path.relpath(os.path.join(dirpath, filename), source)
        for dirpath, dirnames, filenames in os.walk(source)
        for filename in filenames
        if filename.endswith(".png")
    ]
    relatives.sort()

    pending: list[tuple[Path, Path]] = []
    skipped_existing = 0
    for relative in relatives:
        source_png = source / relative
        target_jpg = target / Path(relative).with_suffix(".jpg")
        if target_jpg.exists() and not config.overwrite:
            skipped_existing += 1
        else:
            pending.append((source_png, target_jpg))
    for destination_dir in sorted(
        {destination.parent for _, destination in pending}
    ):
        destination_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    source_bytes = 0
    target_bytes = 0
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
        conversions = pool.map(
            lambda item: _convert_one(item[0], item[1], config.jpeg_quality), pending
        )
        progress = tqdm(
            total=len(pending),
            desc="oakink-png-to-jpeg",
            unit="frame",
            ascii=True,
            dynamic_ncols=True,
            disable=not config.show_progress,
        )
        with progress:
            for source_size, target_size in conversions:
                converted += 1
                source_bytes += source_size
                target_bytes += target_size
                progress.update(1)
    return ConversionSummary(
        converted=converted,
        skipped_existing=skipped_existing,
        source_bytes=source_bytes,
        target_bytes=target_bytes,
        elapsed_seconds=time.perf_counter() - start,
    )


def main() -> None:
    """Run the configured OakInk stream PNG-to-JPEG conversion.

    Side Effects
    ------------
    Converts every pending PNG under the configured source tree into the
    cloned JPEG destination tree and prints the pass summary.
    """

    summary = convert_stream_png_to_jpeg(OakInkStreamJpegConversionConfig())
    print(f"Converted frames: {summary.converted}")
    print(f"Skipped existing targets: {summary.skipped_existing}")
    print(
        f"Bytes written: {summary.source_bytes} -> {summary.target_bytes} "
        f"({summary.source_bytes / max(summary.target_bytes, 1):.2f}x)"
    )
    print(f"Elapsed seconds: {summary.elapsed_seconds:.1f}")


if __name__ == "__main__":
    main()
