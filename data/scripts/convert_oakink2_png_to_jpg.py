"""Convert OakInk2 PNG trees to JPEG with explicit source and destination paths.

JPEGs use quality 95, 4:4:4
sampling and optimized Huffman coding, without resizing or renumbering frames.
Annotations and shared object/program directories are copied unchanged.

Completed JPEGs are skipped on rerun. Pass overwrite=True to
regenerate them after changing the PNG source. Each new JPEG is decoded before its
temporary file replaces the destination. Run only one conversion instance per
destination tree. Source PNGs and downloaded tarballs are retained.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path

from PIL import Image
from tqdm import tqdm

__all__ = ["convert_dataset"]

METADATA_DIRECTORIES = (
    "anno_preview",
    "program",
    "object_raw",
    "object_repair",
    "object_affordance",
)


def _convert_image(source_png: Path, destination_dir: Path, overwrite: bool) -> bool:
    """Publish one decoded JPEG atomically; return whether it was converted."""
    destination = destination_dir / source_png.with_suffix(".jpg").name
    if destination.is_file() and not overwrite:
        return False

    temporary: Path | None = None
    try:
        with Image.open(source_png) as image:
            with tempfile.NamedTemporaryFile(
                dir=destination_dir,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                image.save(
                    stream, format="JPEG", quality=95, subsampling=0, optimize=True
                )
        with Image.open(temporary) as encoded:
            encoded.load()
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return True


def convert_dataset(
    source_root: Path, destination_root: Path, *, max_workers: int, overwrite: bool
) -> tuple[int, int]:
    """Convert OakInk2 RGB images and copy its annotations and shared assets.

    Parameters
    ----------
    source_root : Path
        Extracted dataset with PNGs under data/<sequence>/<camera>.
    destination_root : Path
        Dataset receiving the same tree with .jpg image extensions.
    max_workers : int
        Number of concurrent image conversions within each camera directory.
    overwrite : bool
        Replace existing JPEGs. Otherwise, reuse JPEGs completed by a previous
        run with the same source and encoding settings.

    Returns
    -------
    tuple[int, int]
        Converted and skipped image counts.

    Side Effects
    ------------
    Copies metadata directories, overwriting existing copies; writes JPEGs
    through temporary files and displays image progress. Failures propagate
    without deleting source data or replacing a JPEG with an incomplete file.
    Existing destination tarballs and other unrelated files are retained.
    """
    # Enumerate the extracted tree directly so view and frame identities survive.
    cameras = [
        (camera.relative_to(source_root), sorted(camera.glob("*.png")))
        for sequence in sorted((source_root / "data").iterdir())
        if sequence.is_dir()
        for camera in sorted(sequence.iterdir())
        if camera.is_dir()
    ]
    frame_count = sum(len(images) for _, images in cameras)
    print(f"Source: {source_root}", flush=True)
    print(f"Destination: {destination_root}", flush=True)
    print(f"Cameras: {len(cameras)}; PNG frames: {frame_count:,}", flush=True)
    print("JPEG: quality=95, sampling=4:4:4, optimize=True", flush=True)

    for name in METADATA_DIRECTORIES:
        print(f"Copying {name}...", flush=True)
        shutil.copytree(
            source_root / name, destination_root / name, dirs_exist_ok=True
        )

    converted = 0
    skipped = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        with tqdm(
            total=frame_count, desc="OakInk2 PNG to JPEG", unit="frame"
        ) as progress:
            for relative_camera, images in cameras:
                destination_dir = destination_root / relative_camera
                destination_dir.mkdir(parents=True, exist_ok=True)
                results = pool.map(
                    _convert_image,
                    images,
                    repeat(destination_dir),
                    repeat(overwrite),
                )
                for was_converted in results:
                    converted += int(was_converted)
                    skipped += int(not was_converted)
                    progress.update()
    return converted, skipped
