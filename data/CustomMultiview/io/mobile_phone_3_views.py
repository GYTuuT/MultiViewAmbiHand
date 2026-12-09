"""Read the phone capture layout and its calibrated pinhole image spaces."""

import json
import os
import os.path as osp
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy import ndarray

from common.utils.io import read_image_rgb

from ._pinhole import camera_matrix, corrected_camera_matrix, distortion_coefficients

__all__ = ["MobilePhoneIO", "CALIBRATION_TO_METER"]

CALIBRATION_TO_METER = 0.001


class MobilePhoneIO:
    """Interpret phone directories without changing their image or camera semantics.

    Parameters
    ----------
    data_dir : str
        The phone source root, or a historical flat capture directory.
    group_name : str or None
        Group beneath groups/, or None for the historical flat layout.
    camera_names : tuple[str, ...] or None
        Ordered source camera subset; None retains all declared cameras.
    """

    default_undistort = True

    def __init__(
        self,
        data_dir: str,
        *,
        group_name: str | None = None,
        camera_names: tuple[str, ...] | None = None,
    ) -> None:
        self.group_name = group_name
        self.data_dir = osp.abspath(data_dir)
        self.group_info: dict[str, Any] = {}
        if group_name is not None:
            self.data_dir = osp.join(self.data_dir, "groups", group_name)
            with open(osp.join(self.data_dir, "group.json")) as f:
                self.group_info = json.load(f)
        sequences_dir = (
            self.data_dir
            if group_name is None
            else osp.join(self.data_dir, "sequences")
        )

        # ── camera calibration ──────────────────────────────────────────
        extrinsics_path = osp.join(self.data_dir, "extrinsics", "cameras_info.json")
        with open(extrinsics_path) as f:
            self._cameras_info: dict[str, Any] = json.load(f)

        # cameras_info.json uses "cam0" etc.; filesystem uses "cam_0" etc.
        self._extrinsics_by_name = {
            c["name"].replace("cam", "cam_", 1): c
            for c in self._cameras_info["cameras"]
        }
        source_names = (
            list(self._extrinsics_by_name)
            if group_name is None
            else sorted(self.group_info["camera_roles"])
        )
        self.camera_names: list[str] = (
            source_names if camera_names is None else list(camera_names)
        )
        self.num_cameras = len(self.camera_names)
        self.calibrated_camera_names = [
            name for name in self.camera_names if name in self._extrinsics_by_name
        ]

        intrinsics_dir = osp.join(self.data_dir, "intrinsics")
        self._intrinsics: list[dict[str, Any]] = []
        for cam_name in self.camera_names:
            path = osp.join(intrinsics_dir, f"{cam_name}.json")
            with open(path) as f:
                self._intrinsics.append(json.load(f))

        # Grouped sequences are identified by metadata, independently of names.
        self.sequence_names: list[str] = sorted(
            d
            for d in os.listdir(sequences_dir)
            if osp.isdir(osp.join(sequences_dir, d))
            and (
                osp.isfile(osp.join(sequences_dir, d, "sequence.json"))
                if group_name is not None
                else d.startswith(("subject", "subjcet"))
            )
        )
        self.num_sequences = len(self.sequence_names)
        self._sequence_fps: list[float | None] = []
        for name in self.sequence_names:
            if group_name is None:
                self._sequence_fps.append(None)
            else:
                with open(osp.join(sequences_dir, name, "sequence.json")) as f:
                    self._sequence_fps.append(float(json.load(f)["fps"]))

        # ── frame index map ─────────────────────────────────────────────
        index_rows: list[tuple[int, int, int]] = []
        self._image_paths: list[str] = []

        for subj_idx, subj_name in enumerate(self.sequence_names):
            for cam_idx in range(self.num_cameras):
                cam_dir = osp.join(
                    sequences_dir, subj_name, self.camera_names[cam_idx]
                )
                files = sorted(
                    (f for f in os.listdir(cam_dir) if f.endswith(".jpg")),
                    key=lambda name: int(osp.splitext(name)[0]),
                )
                for filename in files:
                    frame_idx = int(osp.splitext(filename)[0])
                    index_rows.append((subj_idx, cam_idx, frame_idx))
                    self._image_paths.append(osp.join(cam_dir, filename))

        self.frame_indexmap = np.asarray(index_rows, dtype=np.int32).reshape(-1, 3)

        # ── lazy caches ─────────────────────────────────────────────────
        self._camera_to_world_cache: dict[int, ndarray] = {}
        self._source_camera_K_cache: dict[int, ndarray] = {}
        self._pinhole_camera_K_cache: dict[int, ndarray] = {}
        self._undistort_maps: dict[int, tuple[ndarray, ndarray]] = {}

    def get_sequence_fps(self, subject_idx: int) -> float | None:
        """Return the decoded sequence FPS, or None for a flat source."""
        return self._sequence_fps[subject_idx]

    def _build_camera_K(self, cam_idx: int) -> ndarray:
        """Build a ``(3, 3)`` intrinsic matrix for the given camera."""
        return camera_matrix(self._intrinsics[cam_idx]["intrinsic"])

    def get_camera_K(self, cam_idx: int, *, undistort: bool = True) -> ndarray:
        """Return the intrinsics for the selected image pixel space."""
        if cam_idx not in self._source_camera_K_cache:
            self._source_camera_K_cache[cam_idx] = self._build_camera_K(cam_idx)
        if not undistort:
            return self._source_camera_K_cache[cam_idx].copy()

        if cam_idx not in self._pinhole_camera_K_cache:
            self._pinhole_camera_K_cache[cam_idx] = corrected_camera_matrix(
                self._source_camera_K_cache[cam_idx],
                self.get_distort_coeffs(cam_idx, undistort=False),
                self.get_image_size(cam_idx),
            )
        return self._pinhole_camera_K_cache[cam_idx].copy()

    def get_distort_coeffs(self, cam_idx: int, *, undistort: bool = True) -> ndarray:
        """Return zero for pinhole pixels or the source OpenCV coefficients."""
        if undistort:
            return np.zeros(5, dtype=np.float32)
        return distortion_coefficients(self._intrinsics[cam_idx]["intrinsic"])

    def _build_camera_to_world(self, cam_idx: int) -> ndarray:
        """Convert rvec/tvec from cameras_info.json to a ``(4, 4)`` homogeneous
        camera-to-world matrix."""
        cam = self._extrinsics_by_name[self.camera_names[cam_idx]]
        rvec = np.asarray(cam["rvec"], dtype=np.float64)
        tvec = np.asarray(cam["tvec"], dtype=np.float64)

        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R
        T[:3, 3] = tvec
        return T

    def get_camera_to_world(self, cam_idx: int) -> ndarray:
        """Return fixed calibration in the source translation units.

        Parameters
        ----------
        cam_idx : int
            Index into this instance's selected cameras.

        Returns
        -------
        ndarray
            ``(4, 4)`` float32 camera-to-world transform.

        Raises
        ------
        KeyError
            The named camera has no fixed extrinsics, as for ``cam_m``.
        """
        if cam_idx not in self._camera_to_world_cache:
            self._camera_to_world_cache[cam_idx] = self._build_camera_to_world(
                cam_idx
            )
        return self._camera_to_world_cache[cam_idx].copy()

    def get_image_size(self, cam_idx: int) -> tuple[int, int]:
        """Return ``(height, width)`` for the given camera."""
        sz = self._intrinsics[cam_idx]["image_size"]
        return int(sz[0]), int(sz[1])

    def load_image(self, data_idx: int, *, undistort: bool = True) -> ndarray:
        """Load RGB in the selected pixel space for a flat frame index.

        Parameters
        ----------
        data_idx : int
            Flat frame index into ``frame_indexmap``.
        undistort : bool
            Use the pinhole image space by default; ``False`` returns raw pixels.

        Returns
        -------
        ndarray
            RGB image with shape ``(H, W, 3)``, dtype ``uint8``.
        """
        image = read_image_rgb(self._image_paths[data_idx])
        cam_idx = int(self.frame_indexmap[data_idx, 1])
        height, width = self.get_image_size(cam_idx)
        if image.shape[:2] != (height, width):
            raise ValueError(
                f"{self._image_paths[data_idx]} has image size {image.shape[:2]}, "
                f"expected {(height, width)} from calibration"
            )
        if not undistort:
            return image

        if cam_idx not in self._undistort_maps:
            self._undistort_maps[cam_idx] = cv2.initUndistortRectifyMap(
                self.get_camera_K(cam_idx, undistort=False),
                self.get_distort_coeffs(cam_idx, undistort=False),
                np.eye(3),
                self.get_camera_K(cam_idx),
                (width, height),
                cv2.CV_32FC1,
            )
        map_x, map_y = self._undistort_maps[cam_idx]
        return cv2.remap(
            image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )

    def get_frame_metadata(self, data_idx: int) -> dict[str, Any]:
        """Return a native image address and the recorded sequence FPS time."""
        sequence, camera, frame = map(int, self.frame_indexmap[data_idx])
        path = Path(self._image_paths[data_idx])
        fps = self.get_sequence_fps(sequence)
        return {
            "relative_path": path.relative_to(self.data_dir).as_posix(),
            "frame_name": path.name,
            "timestamp_s": None if fps is None else frame / fps,
            "timestamp_ns": None,
            "source_sequence_num": None,
            "source_message_index": None,
            "image_size_hw": self.get_image_size(camera),
        }

    def get_camera_calibration(self, cam_idx: int) -> dict[str, Any]:
        """Return the phone's original per-camera JSON calibration."""
        return self._intrinsics[cam_idx]
