"""Byte-preserving JPEG copy and isolated native decoder diagnostics."""

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

__all__ = ["copy_verified_jpeg"]


def copy_verified_jpeg(
    source: Path, target: Path, size_hw: tuple[int, int]
) -> tuple[int, bool, str]:
    """Copy source bytes and report decoder availability and diagnostics.

    Parameters
    ----------
    source, target : Path
        Original JPEG and new output file; an existing target is refused.
    size_hw : tuple[int, int]
        Expected decoded height and width.

    Returns
    -------
    tuple[int, bool, str]
        Copied byte count, decoder success, and captured libjpeg diagnostics.
        Callers decide whether diagnostics exclude a frame or fail a build.

    Side Effects
    ------------
    Writes and byte-compares the target. Temporarily redirects process stderr;
    call only in isolated worker processes, without concurrent image decoding.
    """
    content = source.read_bytes()
    with target.open("xb") as handle:
        handle.write(content)
    copied = target.read_bytes()
    if copied != content:
        raise ValueError(f"Image bytes differ after copy: {target}")
    # libjpeg can return pixels after an entropy error. Its C-level stderr is
    # captured per process so another image's diagnostics cannot be attributed here.
    with tempfile.TemporaryFile() as diagnostics:
        saved_stderr = os.dup(2)
        try:
            os.dup2(diagnostics.fileno(), 2)
            image = cv2.imdecode(
                np.frombuffer(copied, dtype=np.uint8), cv2.IMREAD_COLOR
            )
        finally:
            os.dup2(saved_stderr, 2)
            os.close(saved_stderr)
        diagnostics.seek(0)
        message = diagnostics.read().decode(errors="replace").strip()
    if image is None:
        message = message or "OpenCV returned no decoded image"
    elif image.shape[:2] != size_hw:
        raise ValueError(f"JPEG dimensions disagree with declared canvas: {target}")
    return len(content), image is not None, message
