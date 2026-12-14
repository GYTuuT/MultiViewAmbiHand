"""Run resumable WiLoR inference and sequence-level fixed left/right slots."""

from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

import numpy as np

from common.utils.io.h5_store import load_h5_tree, save_h5_tree
from PerViewMethods.HandDetection.DualHandPostProc import (
    postprocess_dual_hand_detections,
)
from PerViewMethods.HandDetection.WiLoRDetector import (
    WiLoRDetections,
    WiLoRHandDetector,
)

from ..artifacts import STAGE_FILES
from ..run import Capture

__all__ = ["detect"]


def _pack(rows: list[WiLoRDetections]) -> dict[str, np.ndarray]:
    return {
        "offsets": np.r_[0, np.cumsum([len(row) for row in rows], dtype=np.int64)],
        **{
            field.name: np.concatenate([getattr(row, field.name) for row in rows])
            for field in fields(WiLoRDetections)
        },
    }


def _unpack(packed: dict[str, np.ndarray]) -> list[WiLoRDetections]:
    offsets = packed["offsets"]
    return [
        WiLoRDetections(
            **{f.name: packed[f.name][a:b] for f in fields(WiLoRDetections)}
        )
        for a, b in zip(offsets[:-1], offsets[1:], strict=True)
    ]


def detect(
    capture: Capture,
    folder: Path,
    device: str,
    progress: Callable[[str], None],
    *,
    progress_fraction: Callable[[float], None] | None = None,
) -> None:
    """Save raw candidates and dual-hand postprocessing on the sampled (T,V,2) grid."""
    t_count, v_count = len(capture.samples), len(capture.names)
    num_images = t_count * v_count
    detections: list[WiLoRDetections] = []
    detector = None
    for start in range(0, num_images, 16):
        stop = min(start + 16, num_images)
        path = folder / f"raw-{start:08d}.h5"
        if path.is_file():
            chunk = _unpack(load_h5_tree(path))
        else:
            if detector is None:
                detector = WiLoRHandDetector(device=device)
            chunk = []
            for flat in range(start, stop):
                row, view = divmod(flat, v_count)
                # Preserve near-threshold candidates for downstream association.
                chunk.append(
                    detector.predict_bgr(capture.image(row, view), confidence=0.05)
                )
            save_h5_tree(path, _pack(chunk))
        detections.extend(chunk)
        progress(f"手部检测 · {stop}/{num_images}")
        if progress_fraction is not None:
            progress_fraction(stop / (num_images + 1))
    del detector

    progress("关联左右手检测框")
    parameters, extrinsics = capture.matrices if capture.calibrated else (None, None)
    sizes = capture.image_sizes_hw
    # Common sampled indices group simultaneous cameras, even when their video FPS differ.
    keys = np.array([(0, v, t) for t in range(t_count) for v in range(v_count)])
    result = postprocess_dual_hand_detections(
        detections,
        keys,
        capture.camera_seconds.reshape(-1),
        np.tile(sizes, (t_count, 1)),
        camera_parameters=parameters,
        camera_to_reference=extrinsics,
    )
    slots = {
        field.name: value.reshape(t_count, v_count, *value.shape[1:])
        for field in fields(result)
        if isinstance(value := getattr(result, field.name), np.ndarray)
    }
    raw = _pack(detections)
    raw["handedness_vote"] = np.concatenate(result.candidate_handedness_vote)
    save_h5_tree(folder / STAGE_FILES["detection"], {"slots": slots, "raw": raw})
    for path in folder.glob("raw-*.h5"):
        path.unlink()
    if progress_fraction is not None:
        progress_fraction(1.0)
