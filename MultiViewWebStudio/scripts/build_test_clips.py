"""Build Studio clips from the native captures behind the paper videos."""

import json
import os
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from common.utils.geometry.rotation_conversions import quaternion_to_matrix
from common.utils.io import read_image_bgr
from data.CustomMultiview.dataset_reader import CustomMultiviewsDataReader
from MultiViewWebStudio.backend.capture.calibration import Camera, read_calibration
from MultiViewWebStudio.backend.capture.clips import CLIP_ROOT
from MultiViewWebStudio.backend.capture.media import (
    decoded_frames,
    probe,
    video_writer,
)
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True)
class Clip:
    name: str
    source: str
    group: str
    sequence: str
    first_frame: int
    translation_to_meter: float
    cameras: tuple[str, ...] | None = None


CLIP_SECONDS = 20
PHONE_CAMERAS = ("cam_0", "cam_1", "cam_2")
# Full-frame pixel bounds (x0, y0, x1, y1) for the two fixed rig windows.
# The edge regions cover partial faces, and the screen regions cover live previews.
_RIG_EDGE_MOSAICS = {
    "cam_0": (144, 925, 735, 1200),
    "cam_1": (1200, 0, 1870, 158),
    "cam_3": (1584, 940, 2080, 1200),
    "cam_4": (1640, 165, 2080, 675),
    "cam_7": (830, 620, 1000, 762),
}
_FACE_MOSAICS = {
    "rig_system_dual_hand": {
        **_RIG_EDGE_MOSAICS,
        "cam_5": (404, 0, 930, 388),
        "cam_6": (1230, 64, 1672, 474),
    },
    "rig_system_hoi": {
        **_RIG_EDGE_MOSAICS,
        "cam_2": (600, 0, 1070, 88),
        "cam_5": (330, 0, 1008, 525),
        "cam_6": (1225, 99, 1696, 566),
    },
}
CLIPS = (
    Clip(
        "mobile_phone_book_subject_2",
        "mobile_phone_3_views",
        "data1015",
        "book_subject_2",
        450,
        0.001,
        PHONE_CAMERAS,
    ),
    Clip(
        "mobile_phone_fruit_subject_2",
        "mobile_phone_3_views",
        "data1015",
        "fruit_subject_2",
        300,
        0.001,
        PHONE_CAMERAS,
    ),
    Clip(
        "ego_mocap_2609141353",
        "ego_mocap_6_views",
        "20260914_135145_a4659d4c",
        "recording",
        240,
        1.0,
    ),
    Clip(
        "ego_mocap_2611152055",
        "ego_mocap_6_views",
        "20261115_205533_29b29b48",
        "recording",
        600,
        1.0,
    ),
    Clip(
        "rig_system_dual_hand",
        "rig_system_8_views",
        "dual_hands",
        "recording",
        1502,
        0.001,
    ),
    Clip("rig_system_hoi", "rig_system_8_views", "hoi", "recording", 1862, 0.001),
    Clip(
        "zed_realsense_10231536",
        "zed_realsense_4_views",
        "session_20261023_153637_3640bd46",
        "recording",
        15,
        1.0,
    ),
    Clip(
        "zed_realsense_10231539",
        "zed_realsense_4_views",
        "session_20261023_153932_5940e279",
        "recording",
        675,
        1.0,
    ),
)


def _native_calibration(
    reader: CustomMultiviewsDataReader, translation_to_meter: float
) -> dict[str, Camera]:
    indices = range(reader.num_cameras)
    model: Literal["double_sphere", "pinhole"]
    if reader.data_source == "ego_mocap_6_views":
        model = "double_sphere"
        records = [
            reader.get_camera_calibration(v)["native"]["message"] for v in indices
        ]
        intrinsics = [np.asarray(record["K"]).reshape(3, 3) for record in records]
        distortion = [record["D"][4:] for record in records]
        # T_b_c uses optical-camera-to-body translation and an xyzw quaternion.
        pose = np.asarray([record["T_b_c"] for record in records], dtype=np.float64)
        transform = np.repeat(np.eye(4)[None], reader.num_cameras, axis=0)
        transform[:, :3, :3] = quaternion_to_matrix(
            torch.from_numpy(pose[:, [6, 3, 4, 5]])
        ).numpy()
        transform[:, :3, 3] = pose[:, :3]
    else:
        model = "pinhole"
        intrinsics = [
            reader.get_camera_K(v, undistort=False).astype(np.float64)
            for v in indices
        ]
        distortion = [
            reader.get_distort_coeffs(v, undistort=False).tolist() for v in indices
        ]
        transform = np.stack(
            [reader.get_camera_to_world(v) for v in indices]
        ).astype(np.float64)
    transform[:, :3, 3] *= translation_to_meter
    camera_to_reference = np.linalg.inv(transform[0]) @ transform

    crop = reader.group_info.get("image_crop_xywh")
    calibration: dict[str, Camera] = {}
    for v, camera in enumerate(reader.camera_names):
        height, width = reader.get_image_size(v)
        k = intrinsics[v]
        if crop is not None:
            # The dataset K describes the crop, while Studio keeps the full JPEG.
            k[:2, 2] += crop[:2]
            height, width = reader.group_info["source_image_size_hw"]
        calibration[camera] = {
            "camera_model": model,
            "distortion_coeffs": distortion[v],
            "size": [int(width), int(height)],
            "K": k.tolist(),
            "camera_to_reference": camera_to_reference[v].tolist(),
        }
    return calibration


def _read_clip_image(
    original: Path, mosaic_bounds: tuple[int, int, int, int] | None
) -> np.ndarray:
    image = read_image_bgr(original)
    if mosaic_bounds is not None:
        x0, y0, x1, y1 = mosaic_bounds
        region = image[y0:y1, x0:x1]
        height, width = region.shape[:2]
        blocks = (max(1, width // 64), max(1, height // 64))
        reduced = cv2.resize(region, blocks, interpolation=cv2.INTER_AREA)
        region[:] = cv2.resize(
            reduced, (width, height), interpolation=cv2.INTER_NEAREST
        )
    return image


def _encode_camera(
    path: Path,
    originals: list[Path],
    *,
    rate: Fraction,
    width: int,
    height: int,
    frame_slots: tuple[int, ...],
    mosaic_bounds: tuple[int, int, int, int] | None,
) -> float:
    with video_writer(path, rate, width, height, frame_slots=frame_slots) as write:
        for original in originals:
            image = _read_clip_image(original, mosaic_bounds)
            if image.shape[:2] != (height, width):
                raise ValueError(
                    f"{original}: image size differs from the native calibration"
                )
            write(image)
    stream = probe(path, path.stem)
    if (
        stream.times != tuple(slot / rate for slot in frame_slots)
        or stream.end != CLIP_SECONDS
        or (stream.width, stream.height) != (width, height)
    ):
        raise ValueError(
            f"{path}: encoded clock, duration or pixel extent differs from the clip"
        )
    worst = max(
        float(np.mean(cv2.absdiff(frame, _read_clip_image(original, mosaic_bounds))))
        for frame, original in zip(decoded_frames(stream), originals, strict=True)
    )
    # A large difference can indicate mismatched frame order or a bad encode.
    if worst > 8.0:
        raise ValueError(
            f"{path}: maximum mean BGR error {worst:.2f} exceeds 8 levels"
        )
    return worst


def build(
    destination: Path,
    data_dir: Path,
    *,
    name: str,
    source: str,
    group: str,
    sequence_name: str,
    first_frame: int,
    translation_to_meter: float,
    camera_names: tuple[str, ...] | None,
) -> None:
    """Publish an exact 20-second native clip after validating each camera stream.

    The source window starts at the named recording's original frame ID and
    uses its nominal frame clock. Only complete camera groups are encoded.
    """
    target = destination / name
    if target.exists():
        raise FileExistsError(target)
    reader = CustomMultiviewsDataReader(
        str(data_dir),
        data_source=source,
        group_name=group,
        camera_names=camera_names,
    )
    sequence = reader.sequence_names.index(sequence_name)
    rate = Fraction(str(reader.get_sequence_fps(sequence)))
    stop_frame = first_frame + int(CLIP_SECONDS * rate)
    rows = reader.multiview_sequence_frame_indices[sequence]
    frame_ids = reader.frame_indexmap[rows[:, 0], 2]
    window = (frame_ids >= first_frame) & (frame_ids < stop_frame)
    selected = rows[window]
    frame_slots = tuple(int(frame) - first_frame for frame in frame_ids[window])
    cameras = reader.camera_names
    calibration = _native_calibration(reader, translation_to_meter)
    calibration_json = json.dumps(calibration, ensure_ascii=False, indent=2) + "\n"
    read_calibration(
        calibration_json.encode(),
        cameras,
        [(c["size"][0], c["size"][1]) for c in calibration.values()],
    )
    source_root = Path(reader.data_dir)
    face_mosaics = _FACE_MOSAICS.get(name, {})
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=destination) as pending:
        folder = Path(pending)
        for v, camera in enumerate(cameras):
            width, height = calibration[camera]["size"]
            originals = [
                source_root / reader.get_frame_metadata(int(row))["relative_path"]
                for row in selected[:, v]
            ]
            worst = _encode_camera(
                folder / f"{camera}.mp4",
                originals,
                width=width,
                height=height,
                rate=rate,
                frame_slots=frame_slots,
                mosaic_bounds=face_mosaics.get(camera),
            )
            print(
                f"{name}/{camera}: {len(selected)} frames, mean BGR error <= {worst:.2f}",
                flush=True,
            )
        (folder / "calibration.json").write_text(calibration_json)
        folder.rename(target)


def main(clip_names: list[str]) -> None:
    """Generate all configured clips or an explicitly named subset."""
    cv2.setNumThreads(2)
    CLIP_ROOT.mkdir(parents=True, exist_ok=True)
    recipes = {clip.name: clip for clip in CLIPS}
    for clip_name in clip_names or list(recipes):
        config = recipes[clip_name]
        build(
            CLIP_ROOT,
            PROJECT_PATH_MANAGER.data_root / "CustomData",
            name=config.name,
            source=config.source,
            group=config.group,
            sequence_name=config.sequence,
            first_frame=config.first_frame,
            translation_to_meter=config.translation_to_meter,
            camera_names=config.cameras,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
