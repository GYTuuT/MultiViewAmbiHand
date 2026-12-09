"""Read unannotated eight-camera JPEG captures and their source clock."""

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.utils.io import read_image_rgb

from ._pinhole import camera_matrix, corrected_camera_matrix, distortion_coefficients
from ._rig_frames import read_rig_frames, recorded_time_us

__all__ = ["RigSystemIO"]


class RigSystemIO:
    """Bind source images, calibration and a camera-independent recording clock.

    Only usable JPEG rows enter frame_indexmap. Explicit decoder diagnostics in
    unusable_images.csv exclude damaged files without deleting their source bytes.
    The recording timeline uses all index rows, before camera or quality filtering.
    Source rvec/tvec are interpreted as camera-to-world in calibration units;
    the reader does not convert translation to meters.

    Parameters
    ----------
    data_dir : str
        Source root containing groups/.
    group_name : str
        Prepared recording name.
    camera_names : tuple[str, ...] or None
        Ordered public camera subset; None retains the declared device order.
    """

    default_undistort = True

    def __init__(
        self,
        data_dir: str,
        *,
        group_name: str | None,
        camera_names: tuple[str, ...] | None = None,
    ) -> None:
        if group_name is None:
            raise NotImplementedError(
                "rig_system_8_views requires a recording group"
            )
        root = Path(data_dir).absolute() / "groups" / group_name
        self.data_dir = str(root)
        self.group_info = json.loads((root / "group.json").read_text())
        self.camera_names = list(
            self.group_info["camera_names"] if camera_names is None else camera_names
        )
        self.num_cameras = len(self.camera_names)
        self.calibrated_camera_names = self.camera_names.copy()
        self.sequence_names = ["recording"]
        self.num_sequences = 1
        calibration = json.loads((root / "calib.json").read_text())
        cameras = {c["name"]: c for c in calibration["cameras"]}
        mapping = self.group_info["cameras"]
        self._calibrations = [
            cameras[mapping[c]["source_name"]] for c in self.camera_names
        ]
        rows = read_rig_frames(root / "index.csv")
        unusable = set()
        if (root / "unusable_images.csv").is_file():
            with (root / "unusable_images.csv").open(newline="") as handle:
                unusable = {
                    (int(r["frame"]), int(r["device"]))
                    for r in csv.DictReader(handle)
                }
        times: dict[int, list[int]] = {}
        for row in rows:
            times.setdefault(int(row["frame"]), []).append(recorded_time_us(row))
        self._timeline_ids = np.asarray(sorted(times), dtype=np.int32)
        t0_us = self.group_info["t0_us"]
        self._timeline_s = np.asarray(
            [
                np.median(np.asarray(times[int(f)], np.int64) - t0_us) / 1e6
                for f in self._timeline_ids
            ],
            dtype=np.float64,
        )
        self._frames: list[dict[str, Any]] = []
        indices = []
        for ci, name in enumerate(self.camera_names):
            device = mapping[name]["device"]
            stream = sorted(
                (
                    r
                    for r in rows
                    if int(r["device"]) == device
                    and (int(r["frame"]), device) not in unusable
                ),
                key=lambda r: int(r["frame"]),
            )
            self._frames.extend(stream)
            indices.extend((0, ci, int(r["frame"])) for r in stream)
        self.frame_indexmap = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
        self._corrected_k: dict[int, np.ndarray] = {}
        self._maps: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def get_sequence_fps(self, subject_idx: int) -> float:
        return [float(self.group_info["fps"])][subject_idx]

    def get_sequence_timeline(
        self, sequence_idx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return original frame IDs and median relative recorded times in seconds."""
        return [(self._timeline_ids.copy(), self._timeline_s.copy())][sequence_idx]

    def get_image_size(self, cam_idx: int) -> tuple[int, int]:
        height, width = self._calibrations[cam_idx]["image_size"]
        return int(height), int(width)

    def get_camera_calibration(self, cam_idx: int) -> dict[str, Any]:
        return self._calibrations[cam_idx]

    def get_camera_to_world(self, cam_idx: int) -> np.ndarray:
        """Return camera-to-world with native calibration translation units."""
        source = self._calibrations[cam_idx]
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = cv2.Rodrigues(np.asarray(source["rvec"], np.float64))[0]
        matrix[:3, 3] = source["tvec"]
        return matrix

    def get_camera_K(self, cam_idx: int, *, undistort: bool = True) -> np.ndarray:
        source = camera_matrix(self._calibrations[cam_idx]["intrinsic"])
        if not undistort:
            return source
        if cam_idx not in self._corrected_k:
            self._corrected_k[cam_idx] = corrected_camera_matrix(
                source,
                self.get_distort_coeffs(cam_idx, undistort=False),
                self.get_image_size(cam_idx),
            )
        return self._corrected_k[cam_idx].copy()

    def get_distort_coeffs(
        self, cam_idx: int, *, undistort: bool = True
    ) -> np.ndarray:
        return (
            np.zeros(5, dtype=np.float32)
            if undistort
            else distortion_coefficients(self._calibrations[cam_idx]["intrinsic"])
        )

    def get_frame_metadata(self, data_idx: int) -> dict[str, Any]:
        row = self._frames[data_idx]
        result = {
            "relative_path": row["path"],
            "frame_name": Path(row["path"]).name,
            "image_size_hw": self.get_image_size(
                int(self.frame_indexmap[data_idx, 1])
            ),
            "timestamp_s": (recorded_time_us(row) - self.group_info["t0_us"]) / 1e6,
            "timestamp_ns": None,
            "source_sequence_num": None,
            "source_message_index": None,
        }
        for key in ("source_start_us", "source_end_us", "source_timestamp_us"):
            if key in row:
                result[key] = row[key]
        if "image_crop_xywh" in self.group_info:
            for key in ("image_crop_xywh", "source_image_size_hw"):
                result[key] = self.group_info[key].copy()
        return result

    def load_image(self, data_idx: int, *, undistort: bool = True) -> np.ndarray:
        """Return calibrated RGB, cropping the source JPEG before undistortion.

        The supplied K already describes the crop; its principal point is not
        shifted again. Groups without a crop retain their full JPEG image.
        """
        image = read_image_rgb(
            str(Path(self.data_dir) / self._frames[data_idx]["path"])
        )
        if "image_crop_xywh" in self.group_info:
            x, y, width, height = self.group_info["image_crop_xywh"]
            image = image[y : y + height, x : x + width]
        if not undistort:
            return image
        ci = int(self.frame_indexmap[data_idx, 1])
        if ci not in self._maps:
            height, width = self.get_image_size(ci)
            self._maps[ci] = cv2.initUndistortRectifyMap(
                self.get_camera_K(ci, undistort=False),
                self.get_distort_coeffs(ci, undistort=False),
                np.eye(3),
                self.get_camera_K(ci),
                (width, height),
                cv2.CV_32FC1,
            )
        return cv2.remap(
            image, *self._maps[ci], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
