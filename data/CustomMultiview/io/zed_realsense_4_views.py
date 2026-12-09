"""Read four-view JPEGs whose correspondence was frozen during migration."""

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.utils.io import read_image_rgb

from ._pinhole import corrected_camera_matrix

__all__ = ["ZedRealSenseIO"]


class ZedRealSenseIO:
    """Bind prepared images to ZED anchor IDs, host times and metric calibration.

    Each prepared frame has all four physical views. Camera selection changes
    only their order/subset; the reader never pairs source timestamps.

    Parameters
    ----------
    data_dir : str
        Source directory containing groups/.
    group_name : str
        Migrated session name.
    camera_names : tuple[str, ...] or None
        Ordered subset; None selects the four declared views.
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
                "zed_realsense_4_views requires a session group"
            )
        root = Path(data_dir).absolute() / "groups" / group_name
        self.data_dir = str(root)
        self.group_info = json.loads((root / "group.json").read_text())
        self.camera_names = list(
            self.group_info["camera_names"] if camera_names is None else camera_names
        )
        self.num_cameras = len(self.camera_names)
        self.sequence_names = ["recording"]
        self.num_sequences = 1
        intrinsic = json.loads((root / "calibration/intrinsics.json").read_text())
        self._calibrations = [intrinsic["cameras"][c] for c in self.camera_names]
        binding = self.group_info["joint_calibration"]
        self._extrinsics = (
            {}
            if binding is None
            else json.loads((root / binding).read_text())["extrinsics"]
        )
        self.calibrated_camera_names = [
            c for c in self.camera_names if c in self._extrinsics
        ]
        with (root / "frames.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        anchors = {
            int(r["frame_idx"]): int(r["anchor_host_monotonic_ns"]) for r in rows
        }
        self._timeline_ids = np.asarray(sorted(anchors), dtype=np.int32)
        self._timeline_s = np.asarray(
            [
                (anchors[int(f)] - self.group_info["t0_ns"]) / 1e9
                for f in self._timeline_ids
            ],
            dtype=np.float64,
        )
        self._frames: list[dict[str, str]] = []
        indices = []
        for ci, camera in enumerate(self.camera_names):
            stream = sorted(
                (r for r in rows if r["camera_name"] == camera),
                key=lambda r: int(r["frame_idx"]),
            )
            self._frames.extend(stream)
            indices.extend((0, ci, int(r["frame_idx"])) for r in stream)
        self.frame_indexmap = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
        self._corrected_k: dict[int, np.ndarray] = {}
        self._maps: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def get_sequence_fps(self, subject_idx: int) -> float:
        """Return nominal acquisition FPS; elapsed time comes from the frame table.

        Parameters
        ----------
        subject_idx : int
            Logical recording index, zero.

        Returns
        -------
        float
            Nominal FPS, independent of rejected anchor groups.
        """
        return [float(self.group_info["fps"])][subject_idx]

    def get_sequence_timeline(
        self, sequence_idx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return retained anchor IDs and common host-relative seconds.

        Parameters
        ----------
        sequence_idx : int
            Logical recording index, zero.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Int32 frame IDs and float64 seconds, each shape (T,). Missing
            anchors retain their original ID and elapsed-time gaps.
        """
        return [(self._timeline_ids.copy(), self._timeline_s.copy())][sequence_idx]

    def get_image_size(self, cam_idx: int) -> tuple[int, int]:
        """Return calibrated height and width for a selected camera.

        Parameters
        ----------
        cam_idx : int
            Index in the selected camera order.

        Returns
        -------
        tuple[int, int]
            Height and width in pixels, unchanged by undistortion.
        """
        source = self._calibrations[cam_idx]
        return int(source["height"]), int(source["width"])

    def get_camera_calibration(self, cam_idx: int) -> dict[str, Any]:
        """Return the archived raw-pixel intrinsic record without coefficient loss.

        Parameters
        ----------
        cam_idx : int
            Index in the selected camera order.

        Returns
        -------
        dict[str, Any]
            Original K, distortion model, coefficients and source metadata.
        """
        return self._calibrations[cam_idx]

    def get_camera_K(self, cam_idx: int, *, undistort: bool = True) -> np.ndarray:
        """Return intrinsics matching native or corrected image pixels.

        Parameters
        ----------
        cam_idx : int
            Index in the selected camera order.
        undistort : bool
            Select full-field corrected pixels when True, native pixels otherwise.

        Returns
        -------
        np.ndarray
            Float64 native or float32 corrected K, shape (3, 3).
        """
        source = np.asarray(self._calibrations[cam_idx]["camera_matrix"], np.float64)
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
        """Return eight OpenCV rational coefficients in the selected pixel space.

        Parameters
        ----------
        cam_idx : int
            Index in the selected camera order.
        undistort : bool
            Return zeros for corrected pixels when True.

        Returns
        -------
        np.ndarray
            Float64 (8,) in k1,k2,p1,p2,k3,k4,k5,k6 order. The current RS
            zero-distortion records are padded with zero denominator terms.
        """
        result = np.zeros(8, dtype=np.float64)
        if not undistort:
            values = self._calibrations[cam_idx]["distortion_coefficients"]
            result[: len(values)] = values
        return result

    def get_camera_to_world(self, cam_idx: int) -> np.ndarray:
        """Invert reference-to-camera calibration into the common ZED frame.

        Parameters
        ----------
        cam_idx : int
            Index in the selected camera order.

        Returns
        -------
        np.ndarray
            Float64 (4, 4) camera-to-zed_left transform, translation in meters.
            An unbound calibration raises the named camera's KeyError.
        """
        source = self._extrinsics[self.camera_names[cam_idx]]
        return np.linalg.inv(np.asarray(source["matrix_4x4"], dtype=np.float64))

    def get_frame_metadata(self, data_idx: int) -> dict[str, Any]:
        """Expose frozen anchor time separately from each source receive time.

        Parameters
        ----------
        data_idx : int
            Row in frame_indexmap.

        Returns
        -------
        dict[str, Any]
            Image address, common timestamp_s, integer host/source identity,
            device-clock strings and receive-time offset. timestamp_ns is None:
            host perf-counter time is not an absolute or exposure timestamp.
        """
        row = self._frames[data_idx]
        anchor = int(row["anchor_host_monotonic_ns"])
        host = int(row["host_monotonic_ns"])
        return {
            "relative_path": row["relative_path"],
            "frame_name": Path(row["relative_path"]).name,
            "image_size_hw": self.get_image_size(
                int(self.frame_indexmap[data_idx, 1])
            ),
            "timestamp_s": (anchor - self.group_info["t0_ns"]) / 1e9,
            "timestamp_ns": None,
            "source_sequence_num": None,
            "source_message_index": None,
            "source_frame_id": int(row["source_frame_id"]),
            "source_relative_path": row["source_relative_path"],
            "source_capture_frame_id": int(row["capture_frame_id"]),
            "source_host_monotonic_ns": host,
            "anchor_host_monotonic_ns": anchor,
            "offset_to_anchor_ns": host - anchor,
            "device_timestamp_ms": row["device_timestamp_ms"],
            "timestamp_domain": row["timestamp_domain"],
            "device_frame_number": row["device_frame_number"],
            "device_gap": int(row["device_gap"]),
        }

    def load_image(self, data_idx: int, *, undistort: bool = True) -> np.ndarray:
        """Load RGB with optional per-camera undistortion and unchanged axes.

        Parameters
        ----------
        data_idx : int
            Row in frame_indexmap.
        undistort : bool
            Select the cached full-field pinhole remap when True.

        Returns
        -------
        np.ndarray
            Uint8 RGB pixels, shape (H, W, 3). Native files remain unchanged.
        """
        image = read_image_rgb(
            str(Path(self.data_dir) / self._frames[data_idx]["relative_path"])
        )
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
