"""Crop and rotate data609 cam_1 JPEGs with matching camera calibration."""

import os
import sys

sys.path.insert(0, os.getcwd())

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.utils.io import read_image_bgr
from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["prepare_cam1_landscape", "publish_cam1_landscape"]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def prepare_cam1_landscape(group_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Prepare a replacement for data609's portrait cam_1 without publishing it.

    The recorded 1920 x 1080 canvas contains a 608 x 1080 image at x=656.
    Cropping and rotating it counterclockwise changes pixels to
    ``(u_new, v_new) = (v_old, 1263 - u_old)``. Rotating camera axes as well
    preserves a diagonal, positive-focal-length intrinsic matrix and the
    camera-to-world projection. Camera position and world units stay fixed.

    Parameters
    ----------
    group_dir : Path
        Existing data609 group containing the original portrait JPEGs.
    output_dir : Path
        Fresh staging directory for cam_1 streams and updated JSON files.

    Returns
    -------
    dict[str, Any]
        Pixel and camera-axis mappings, per-sequence counts, and relative
        replacement paths. Also saved as ``cam1_landscape_report.json``.

    Raises
    ------
    ValueError
        Source calibration or a source image is not 1080 x 1920.
    FileExistsError
        The staging directory already exists.
    OSError
        A transformed JPEG cannot be written.

    Notes
    -----
    Output JPEGs use quality 95. Numbering, FPS, and temporal correspondence
    are retained. This transformation does not estimate lens distortion.
    """
    mono_path = Path("intrinsics/cam_1.json")
    extr_path = Path("extrinsics/cameras_info.json")
    mono = json.loads((group_dir / mono_path).read_text())
    if mono["image_size"] != [1080, 1920]:
        raise ValueError(
            f"{group_dir / mono_path}: expected source size [1080, 1920]"
        )
    output_dir.mkdir(parents=True)

    source_intr = mono["intrinsic"].copy()
    intr = mono["intrinsic"]
    intr.update(
        fx=source_intr["fy"],
        fy=source_intr["fx"],
        cx=source_intr["cy"],
        cy=1263.0 - source_intr["cx"],
        p1=-source_intr["p2"],
        p2=source_intr["p1"],
    )
    mono["image_size"] = [608, 1080]
    _write_json(output_dir / mono_path, mono)

    axes_from_source = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    pixel_from_source = [[0.0, 1.0, 0.0], [-1.0, 0.0, 1263.0], [0.0, 0.0, 1.0]]
    extr = json.loads((group_dir / extr_path).read_text())
    camera = next(c for c in extr["cameras"] if c["name"] == "cam1")
    rotation = cv2.Rodrigues(np.asarray(camera["rvec"], dtype=np.float64))[0]
    # World = R_old @ camera_old + t = R_old @ Q.T @ camera_new + t.
    camera["rvec"] = cv2.Rodrigues(rotation @ axes_from_source.T)[0].ravel().tolist()
    camera["intrinsic"] = intr.copy()
    camera["image_size"] = mono["image_size"].copy()
    _write_json(output_dir / extr_path, extr)

    transform = {
        "source_image_size_hw": [1080, 1920],
        "crop_xywh": [656, 0, 608, 1080],
        "rotation_degrees_ccw": 90,
        "output_image_size_hw": [608, 1080],
        "source_to_output_pixel": pixel_from_source,
        "camera_axes_from_source": axes_from_source.tolist(),
        "jpeg_quality": 95,
    }
    group = json.loads((group_dir / "group.json").read_text())
    group.setdefault("image_transforms", {})["cam_1"] = transform
    group["pixel_space_evidence"] = (
        "cam_1 JPEG canvas cropped and rotated CCW 90 degrees with matching "
        "camera axes; other streams retain MP4 geometry; device undistortion unconfirmed"
    )
    _write_json(output_dir / "group.json", group)
    replacement_files = [str(mono_path), str(extr_path), "group.json"]
    streams = {}
    for sequence in sorted((group_dir / "sequences").glob("subject_*")):
        relative_stream = Path("sequences") / sequence.name / "cam_1"
        destination = output_dir / relative_stream
        destination.mkdir(parents=True)
        files = sorted((sequence / "cam_1").glob("*.jpg"))
        for source in files:
            image = read_image_bgr(source)
            if image.shape[:2] != (1080, 1920):
                raise ValueError(f"{source}: expected source size (1080, 1920)")
            landscape = cv2.rotate(
                image[:, 656:1264], cv2.ROTATE_90_COUNTERCLOCKWISE
            )
            target = destination / source.name
            if not cv2.imwrite(
                str(target), landscape, [cv2.IMWRITE_JPEG_QUALITY, 95]
            ):
                raise OSError(f"Could not write image: {target}")
        sequence_path = Path("sequences") / sequence.name / "sequence.json"
        metadata = json.loads((group_dir / sequence_path).read_text())
        metadata["streams"]["cam_1"]["output_image_size_hw"] = [608, 1080]
        _write_json(output_dir / sequence_path, metadata)
        replacement_files.append(str(sequence_path))
        streams[sequence.name] = {
            "relative_directory": str(relative_stream),
            "output_frame_count": len(files),
        }
    report = {
        "source_group": str(group_dir.resolve()),
        "camera": "cam_1",
        "image_transform": transform,
        "streams": streams,
        "num_images": sum(s["output_frame_count"] for s in streams.values()),
        "replacement_files": replacement_files,
        "calibration_evidence": "analytic pixel and camera-axis transformation; no refit",
    }
    _write_json(output_dir / "cam1_landscape_report.json", report)
    return report


def publish_cam1_landscape(
    group_dir: Path, prepared_dir: Path, backup_dir: Path
) -> None:
    """Publish prepared cam_1 streams while retaining portrait images and JSON.

    Parameters
    ----------
    group_dir : Path
        Existing data609 group to update after staging has been verified.
    prepared_dir : Path
        Completed output of ``prepare_cam1_landscape``.
    backup_dir : Path
        Fresh backup directory. Original cam_1 directories are moved here;
        original replaced JSON files are copied here.

    Raises
    ------
    FileExistsError
        The backup directory already exists.

    Notes
    -----
    Publication replaces several directories and files sequentially. Readers
    must be closed during publication and reopened afterward. An interrupted
    publication retains originals in the backup for manual restoration.
    """
    report = json.loads((prepared_dir / "cam1_landscape_report.json").read_text())
    backup_dir.mkdir(parents=True)
    for relative in report["replacement_files"]:
        destination = backup_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(group_dir / relative, destination)
    for stream in report["streams"].values():
        relative = Path(stream["relative_directory"])
        destination = backup_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        (group_dir / relative).rename(destination)
        (prepared_dir / relative).rename(group_dir / relative)
    for relative in report["replacement_files"]:
        (prepared_dir / relative).replace(group_dir / relative)
    report["portrait_backup"] = str(backup_dir.resolve())
    _write_json(group_dir / "cam1_landscape_report.json", report)


@dataclass
class RunConfig:
    """Select collection and staging paths for portrait-image preparation.

    Attributes
    ----------
    collection_root : Path
        Published Custom collection containing ``groups/data609``.
    output_dir : Path
        Fresh staging directory; the entry point does not publish it.
    """

    collection_root: Path = (
        PROJECT_PATH_MANAGER.data_root / "CustomData/mobile_phone_3_views"
    )
    output_dir: Path = (
        PROJECT_PATH_MANAGER.data_root
        / "CustomData_build/mobile_phone_3_views_data609_cam1_landscape"
    )


def main(config: RunConfig) -> None:
    """Prepare landscape images and calibration for verification before publishing.

    Parameters
    ----------
    config : RunConfig
        Collection and fresh staging paths.
    """
    print(f"Preparing data609/cam_1 -> {config.output_dir}", flush=True)
    report = prepare_cam1_landscape(
        config.collection_root / "groups/data609", config.output_dir
    )
    print(
        f"Prepared {report['num_images']} images; collection unchanged", flush=True
    )


if __name__ == "__main__":
    main(RunConfig())
