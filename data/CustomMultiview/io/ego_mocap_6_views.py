"""Read prepared DAS Ego JPEGs and their original message-time mapping."""

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy import ndarray

from common.utils.geometry.camera_models import DoubleSphereCameraNumpy
from common.utils.io import read_image_rgb

__all__ = ["EgoMocapIO"]


class EgoMocapIO:
    """Read a recording in native DS pixels or an explicit virtual pinhole view.

    The frame table preserves camera-local counters separately from the shared
    frame grid. Only decoded image rows participate in the flat image index.

    Parameters
    ----------
    data_dir : str
        Ego source root containing groups/.
    group_name : str
        One prepared recording directory.
    camera_names : tuple[str, ...] or None
        Ordered camera subset; None uses the recording's camera order.
    pinhole_fov_deg : float, default=145.0
        Horizontal field of view for explicit undistort=True reads. The virtual
        camera retains native dimensions, with square pixels
        and a centered principal point. Native DS reads remain the default.
    pinhole_pitch_deg : float, default=25.0
        Fixed downward virtual-camera pitch relative to native optical axes.
        It centers the ego workspace without changing physical view identity.
    """

    default_undistort = False

    def __init__(
        self,
        data_dir: str,
        *,
        group_name: str | None,
        camera_names: tuple[str, ...] | None = None,
        pinhole_fov_deg: float = 145.0,
        pinhole_pitch_deg: float = 25.0,
    ) -> None:
        if not 0 < pinhole_fov_deg < 180:
            raise ValueError("pinhole_fov_deg must be between 0 and 180 degrees")
        self.pinhole_fov_deg = pinhole_fov_deg
        self.pinhole_pitch_deg = pinhole_pitch_deg
        self._undistort_maps: dict[int, tuple[ndarray, ndarray]] = {}
        if group_name is None:
            raise NotImplementedError("ego_mocap_6_views requires a recording group")
        root = Path(data_dir).absolute() / "groups" / group_name
        self.data_dir = str(root)
        self.group_info = json.loads((root / "group.json").read_text())
        self.camera_names = (
            list(self.group_info["camera_names"])
            if camera_names is None
            else list(camera_names)
        )
        self.calibrated_camera_names: list[str] = []
        self.sequence_names = ["recording"]
        self.num_sequences = 1
        self.num_cameras = len(self.camera_names)
        calibrations = json.loads((root / "calibration.json").read_text())
        self._calibrations = [calibrations[name] for name in self.camera_names]
        with (root / "frames.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self._frames: list[dict[str, str]] = []
        index_rows = []
        for camera_idx, camera in enumerate(self.camera_names):
            stream = sorted(
                (
                    row
                    for row in rows
                    if row["camera_name"] == camera
                    and row["decode_status"] == "decoded"
                ),
                key=lambda row: int(row["frame_idx"]),
            )
            self._frames.extend(stream)
            index_rows.extend(
                (0, camera_idx, int(row["frame_idx"])) for row in stream
            )
        self.frame_indexmap = np.asarray(index_rows, dtype=np.int32).reshape(-1, 3)

    def get_sequence_fps(self, subject_idx: int) -> float:
        """Return the recording's nominal correspondence-grid frequency."""
        return [float(self.group_info["fps"])][subject_idx]

    def get_image_size(self, cam_idx: int) -> tuple[int, int]:
        """Return the actual decoded image dimensions in height-width order."""
        size = self.group_info["streams"][self.camera_names[cam_idx]][
            "image_size_hw"
        ]
        return int(size[0]), int(size[1])

    def get_frame_metadata(self, data_idx: int) -> dict[str, Any]:
        """Preserve integer source time before deriving relative seconds."""
        row = self._frames[data_idx]
        timestamp_ns = int(row["log_time_ns"])
        camera = int(self.frame_indexmap[data_idx, 1])
        return {
            "relative_path": row["relative_path"],
            "frame_name": Path(row["relative_path"]).name,
            "timestamp_s": (timestamp_ns - self.group_info["t0_ns"]) / 1e9,
            "timestamp_ns": timestamp_ns,
            "source_sequence_num": int(row["source_sequence_num"]),
            "source_message_index": int(row["source_message_index"]),
            "image_size_hw": self.get_image_size(camera),
        }

    def load_image(self, data_idx: int, *, undistort: bool = False) -> ndarray:
        """Read RGB in native DS pixels or the explicitly selected pinhole space.

        Rectification samples native pixels through the DS projection of virtual
        pinhole rays. It retains image dimensions and applies a fixed pitch;
        rays outside the native image receive zero RGB, without extrapolation.
        """
        image = read_image_rgb(
            str(Path(self.data_dir) / self._frames[data_idx]["relative_path"])
        )
        if not undistort:
            return image
        camera = int(self.frame_indexmap[data_idx, 1])
        if camera not in self._undistort_maps:
            h, w = self.get_image_size(camera)
            y, x = np.indices((h, w), dtype=np.float64)
            pixels = np.stack((x, y, np.ones_like(x)), -1)
            rays = pixels @ np.linalg.inv(self.get_camera_K(camera)).T
            rays = rays @ self.get_rectification_rotation(camera).T
            calibration = self.get_camera_calibration(camera)["native"]["message"]
            coordinates, valid = DoubleSphereCameraNumpy.project(
                rays, np.asarray(calibration["D"], dtype=rays.dtype)
            )
            coordinates = np.where(valid[..., None], coordinates, -1)
            self._undistort_maps[camera] = (
                coordinates[..., 0].astype(np.float32),
                coordinates[..., 1].astype(np.float32),
            )
        map_x, map_y = self._undistort_maps[camera]
        return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)

    def get_camera_calibration(self, cam_idx: int) -> dict[str, Any]:
        """Return native and resized source records without interpreting T_b_c."""
        return self._calibrations[cam_idx]

    def get_rectification_rotation(self, cam_idx: int) -> ndarray:
        """Map virtual-pinhole column vectors into the native optical frame.

        Positive configured pitch points the virtual optical axis downward
        (positive native y). Row vectors transform as P_native = P_virtual @ R.T.
        This rotation is distinct from the uninterpreted body/world extrinsics.

        Parameters
        ----------
        cam_idx : int
            Selected camera index; the configured pitch is shared by cameras.

        Returns
        -------
        ndarray
            Float64 virtual-to-native optical rotation, shape (3, 3).
        """
        angle = np.deg2rad(self.pinhole_pitch_deg)
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])

    def get_camera_K(self, cam_idx: int, *, undistort: bool = True) -> ndarray:
        """Return virtual pinhole K; native DS pixels cannot use pinhole K."""
        if not undistort:
            raise NotImplementedError(
                "Native ego DS pixels have no pinhole camera_K"
            )
        height, width = self.get_image_size(cam_idx)
        focal = width / (2 * np.tan(np.deg2rad(self.pinhole_fov_deg) / 2))
        return np.array(
            [[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]]
        )

    def get_distort_coeffs(self, cam_idx: int, *, undistort: bool = True) -> ndarray:
        """Return zero pinhole distortion only after DS rectification."""
        if not undistort:
            raise NotImplementedError(
                "Native ego DS parameters are not Brown coefficients"
            )
        return np.zeros(5, dtype=np.float64)

    def get_camera_to_world(self, cam_idx: int) -> ndarray:
        """Reject treating the unverified body transform as world pose."""
        raise NotImplementedError("ego_mocap_6_views has no fixed world extrinsics")
