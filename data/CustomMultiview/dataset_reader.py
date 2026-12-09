"""Unified image access for phone, ego, rig and paired ZED/RealSense recordings."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy import ndarray

from .io.ego_mocap_6_views import EgoMocapIO
from .io.mobile_phone_3_views import CALIBRATION_TO_METER, MobilePhoneIO
from .io.rig_system_8_views import RigSystemIO
from .io.zed_realsense_4_views import ZedRealSenseIO

__all__ = ["CustomMultiviewsDataReader", "CALIBRATION_TO_METER"]


class CustomMultiviewsDataReader:
    """Select a source IO while sharing sequence and multiview iteration.

    Parameters
    ----------
    data_dir : str
        CustomData collection root when data_source is explicit. Without it,
        the historical flat or grouped phone layout is read directly.
    data_source : str or None
        mobile_phone_3_views, ego_mocap_6_views, rig_system_8_views or
        zed_realsense_4_views.
        None retains the historical phone-directory interpretation and canonical phone source identity.
    group_name : str or None
        Capture group, required for non-phone recordings.
    camera_names : tuple[str, ...] or None
        Ordered subset; None retains the source's declared cameras.
    ego_pinhole_fov_deg : float, default=145.0
        Virtual horizontal field of view for explicit ego undistort=True reads.
        It does not affect native ego reads or phone geometry.
    ego_pinhole_pitch_deg : float, default=25.0
        Fixed downward virtual-camera pitch for rectified ego reads.
    """

    def __init__(
        self,
        data_dir: str,
        *,
        data_source: str | None = None,
        group_name: str | None = None,
        camera_names: tuple[str, ...] | None = None,
        ego_pinhole_fov_deg: float = 145.0,
        ego_pinhole_pitch_deg: float = 25.0,
    ) -> None:
        root = Path(data_dir)
        self.data_source = (
            "mobile_phone_3_views" if data_source is None else data_source
        )
        if data_source is not None:
            root = root / data_source
        if self.data_source == "mobile_phone_3_views":
            self._io: MobilePhoneIO | EgoMocapIO | RigSystemIO | ZedRealSenseIO = (
                MobilePhoneIO(
                    str(root), group_name=group_name, camera_names=camera_names
                )
            )
        elif self.data_source == "ego_mocap_6_views":
            self._io = EgoMocapIO(
                str(root),
                group_name=group_name,
                camera_names=camera_names,
                pinhole_fov_deg=ego_pinhole_fov_deg,
                pinhole_pitch_deg=ego_pinhole_pitch_deg,
            )
        elif self.data_source == "rig_system_8_views":
            self._io = RigSystemIO(
                str(root), group_name=group_name, camera_names=camera_names
            )
        elif self.data_source == "zed_realsense_4_views":
            self._io = ZedRealSenseIO(
                str(root), group_name=group_name, camera_names=camera_names
            )
        else:
            raise NotImplementedError(
                f"Unsupported CustomData source: {self.data_source}"
            )
        self.group_name = group_name
        self.data_dir = self._io.data_dir
        self.group_info = self._io.group_info
        self.sequence_names = self._io.sequence_names
        self.num_sequences = self._io.num_sequences
        self.camera_names = self._io.camera_names
        self.num_cameras = self._io.num_cameras
        self.calibrated_camera_names = self._io.calibrated_camera_names
        self.frame_indexmap = self._io.frame_indexmap

    @property
    def subject_names(self) -> list[str]:
        """Historical alias for sequence_names."""
        return self.sequence_names

    @property
    def num_subjects(self) -> int:
        """Historical alias for num_sequences."""
        return self.num_sequences

    def __len__(self) -> int:
        return len(self.frame_indexmap)

    @staticmethod
    def list_data_sources(data_dir: str) -> list[str]:
        """List supported source directories present beneath a collection root."""
        return [
            name
            for name in (
                "ego_mocap_6_views",
                "mobile_phone_3_views",
                "rig_system_8_views",
                "zed_realsense_4_views",
            )
            if (Path(data_dir) / name / "groups").is_dir()
        ]

    @staticmethod
    def list_groups(data_dir: str, *, data_source: str | None = None) -> list[str]:
        """List groups below an explicit source or a historical phone root."""
        root = (
            Path(data_dir) if data_source is None else Path(data_dir) / data_source
        )
        return sorted(
            path.name for path in (root / "groups").iterdir() if path.is_dir()
        )

    def get_sequence_fps(self, subject_idx: int) -> float | None:
        """Return sequence FPS, nominal rig FPS or ego correspondence frequency."""
        return self._io.get_sequence_fps(subject_idx)

    def get_sequence_timeline(self, sequence_idx: int) -> tuple[ndarray, ndarray]:
        """Return original frame IDs and common relative time for one sequence.

        Rig timelines use all source devices before camera selection. Phone and
        ego retain their existing selected-camera frame union and time meaning.
        ZED/RealSense returns migrated anchor IDs and their common host time.
        This provides missing-image slots without inventing image index rows.

        Parameters
        ----------
        sequence_idx : int
            Index into sequence_names.

        Returns
        -------
        tuple[ndarray, ndarray]
            Sorted int32 frame IDs and float64 seconds, both shape (T,).
            Legacy phone sources without time metadata return NaN seconds.
        """
        if isinstance(self._io, (RigSystemIO, ZedRealSenseIO)):
            return self._io.get_sequence_timeline(sequence_idx)
        rows = np.flatnonzero(self.frame_indexmap[:, 0] == sequence_idx)
        frame_ids = np.unique(self.frame_indexmap[rows, 2])
        if isinstance(self._io, MobilePhoneIO):
            fps = self.get_sequence_fps(sequence_idx)
            seconds = (
                np.full(len(frame_ids), np.nan)
                if fps is None
                else frame_ids.astype(np.float64) / fps
            )
        else:
            times: dict[int, list[float]] = {}
            for row in rows:
                frame = int(self.frame_indexmap[row, 2])
                times.setdefault(frame, []).append(
                    self.get_frame_metadata(int(row))["timestamp_s"]
                )
            seconds = np.asarray([np.median(times[int(f)]) for f in frame_ids])
        return frame_ids, seconds

    def get_image_size(self, cam_idx: int) -> tuple[int, int]:
        """Return image height and width for a selected camera."""
        return self._io.get_image_size(cam_idx)

    def get_camera_K(self, cam_idx: int, *, undistort: bool = True) -> ndarray:
        """Return pinhole-source or rectified ego intrinsics in the requested space."""
        return self._io.get_camera_K(cam_idx, undistort=undistort)

    def get_distort_coeffs(self, cam_idx: int, *, undistort: bool = True) -> ndarray:
        """Return source coefficients or zeros for corrected pinhole pixels."""
        return self._io.get_distort_coeffs(cam_idx, undistort=undistort)

    def get_camera_calibration(self, cam_idx: int) -> dict[str, Any]:
        """Return source calibration records without interpreting ego body pose.

        Parameters
        ----------
        cam_idx : int
            Index in the reader's selected camera order.

        Returns
        -------
        dict[str, Any]
            Source-owned calibration, including separate native/resize records
            for ego. This is independent of the selected image pixel space.
        """
        return self._io.get_camera_calibration(cam_idx)

    def get_rectification_rotation(self, cam_idx: int) -> ndarray:
        """Map corrected camera vectors into the native optical camera frame.

        Phone undistortion preserves its optical frame. Ego uses the dataset's
        fixed virtual-camera pitch; column vectors transform as p_native=R@p.

        Parameters
        ----------
        cam_idx : int
            Index in the reader's selected camera order.

        Returns
        -------
        ndarray
            Float64 virtual-to-native optical rotation, shape (3, 3). Phone
            returns identity. It does not establish body or world extrinsics.
        """
        return (
            self._io.get_rectification_rotation(cam_idx)
            if isinstance(self._io, EgoMocapIO)
            else np.eye(3)
        )

    def get_camera_to_world(self, cam_idx: int) -> ndarray:
        """Return fixed phone/rig extrinsics in source units; ego has no world pose."""
        return self._io.get_camera_to_world(cam_idx)

    def get_frame_metadata(self, data_idx: int) -> dict[str, Any]:
        """Read geometry-independent frame identity, image address and time.

        Parameters
        ----------
        data_idx : int
            Row in frame_indexmap.

        Returns
        -------
        dict[str, Any]
            Source, group, sequence, camera, frame, group-relative path,
            image_size_hw and timestamp_s. Ego rows additionally preserve
            timestamp_ns, source_sequence_num and source_message_index;
            these three values are None for phone/rig images. Rig rows preserve
            source_start_us/source_end_us or source_timestamp_us in the
            acquisition clock. Cropped rig JPEGs also expose source_image_size_hw
            and image_crop_xywh; image_size_hw describes the returned image.
            ZED/RealSense preserves source frame IDs/paths, integer host and anchor
            times, receive-time offset and device-clock strings separately.
        """
        sequence, camera, frame = map(int, self.frame_indexmap[data_idx])
        return {
            "data_source": self.data_source,
            "group_name": self.group_name,
            "sequence_idx": sequence,
            "sequence_name": self.sequence_names[sequence],
            "subject_idx": sequence,
            "subject_name": self.sequence_names[sequence],
            "cam_idx": camera,
            "cam_name": self.camera_names[camera],
            "frame_idx": frame,
            **self._io.get_frame_metadata(data_idx),
        }

    def load_image(self, data_idx: int, *, undistort: bool | None = None) -> ndarray:
        """Read RGB; None selects corrected pinhole-source or native ego pixels."""
        corrected = self._io.default_undistort if undistort is None else undistort
        return self._io.load_image(data_idx, undistort=corrected)

    def fetch_frame_data(
        self, data_idx: int, get_img: bool = True, *, undistort: bool | None = None
    ) -> dict[str, Any]:
        """Return frame metadata, source calibration and optionally RGB pixels.

        Parameters
        ----------
        data_idx : int
            Row in frame_indexmap.
        get_img : bool
            Include img when True.
        undistort : bool or None
            None retains the source default: corrected pinhole sources, native ego.
            True selects the ego virtual pinhole image and matching intrinsics.

        Returns
        -------
        dict[str, Any]
            Metadata and camera_model/calibration. Pinhole-source camera_K and
            distort_coeffs describe the selected image space. Native ego K and
            coefficients are None; rectified ego has K and zero coefficients.
            Ego camera_to_world remains None in either space.
        """
        result = self.get_frame_metadata(data_idx)
        camera = result["cam_idx"]
        corrected = self._io.default_undistort if undistort is None else undistort
        if isinstance(self._io, (MobilePhoneIO, RigSystemIO, ZedRealSenseIO)):
            result.update(
                camera_model="pinhole",
                camera_K=self.get_camera_K(camera, undistort=corrected),
                distort_coeffs=self.get_distort_coeffs(camera, undistort=corrected),
                camera_to_world=(
                    self.get_camera_to_world(camera)
                    if self.camera_names[camera] in self.calibrated_camera_names
                    else None
                ),
            )
        else:
            result.update(
                camera_model="pinhole" if corrected else "ds",
                camera_K=self.get_camera_K(camera) if corrected else None,
                distort_coeffs=self.get_distort_coeffs(camera)
                if corrected
                else None,
                camera_to_world=None,
            )
            result["pinhole_to_native_rotation"] = (
                self.get_rectification_rotation(camera) if corrected else None
            )
        result["calibration"] = self.get_camera_calibration(camera)
        if get_img:
            result["img"] = self.load_image(data_idx, undistort=corrected)
        return result

    # ── multiview indices ───────────────────────────────────────────────

    def sequence_frame_indices(self) -> list[ndarray]:
        """Get frame indices grouped by ``(subject, camera)``.

        Returns
        -------
        list[ndarray]
            One ``int32`` array per ``(subject, camera)`` group.  Each array
            has shape ``(sequence_length,)`` storing flat frame indices in
            temporal order.
        """
        groups: dict[tuple[int, int], list[int]] = {
            (subject_idx, cam_idx): []
            for subject_idx in range(self.num_subjects)
            for cam_idx in range(self.num_cameras)
        }
        for data_idx, (subject_idx, cam_idx, _) in enumerate(self.frame_indexmap):
            groups[(int(subject_idx), int(cam_idx))].append(data_idx)
        return [np.asarray(indices, dtype=np.int32) for indices in groups.values()]

    def iter_view_sequence(
        self, subject_idx: int, cam_idx: int, *, undistort: bool | None = None
    ) -> Iterator[dict[str, Any]]:
        """Yield RGB frames for one sequence and camera in native frame order."""
        if not 0 <= subject_idx < self.num_subjects:
            raise IndexError(f"subject_idx out of range: {subject_idx}")
        if not 0 <= cam_idx < self.num_cameras:
            raise IndexError(f"cam_idx out of range: {cam_idx}")
        for data_idx, (row_subject, row_cam, _) in enumerate(self.frame_indexmap):
            if row_subject == subject_idx and row_cam == cam_idx:
                yield self.fetch_frame_data(data_idx, undistort=undistort)

    @property
    def multiview_frame_indices(self) -> ndarray:
        """Get frame indices organized by subject frame and camera view.

        Only frames present in **all** cameras are included, ensuring a
        rectangular ``(num_frames, num_views)`` matrix.

        Returns
        -------
        ndarray
            Integer matrix with shape ``(num_multiview_frames, num_cameras)``.
            Each row holds all views for one ``(subject, frame)`` pair, sorted
            by camera index.
        """
        frame_groups: dict[tuple[int, int], list[int]] = {}
        for data_idx in range(len(self.frame_indexmap)):
            subj_idx, _cam_idx, frame_idx = self.frame_indexmap[data_idx]
            key = (int(subj_idx), int(frame_idx))
            if key not in frame_groups:
                frame_groups[key] = []
            frame_groups[key].append(data_idx)

        rows: list[ndarray] = []
        for key in sorted(frame_groups.keys()):
            indices = sorted(
                frame_groups[key], key=lambda idx: int(self.frame_indexmap[idx][1])
            )
            if len(indices) == self.num_cameras:
                rows.append(np.asarray(indices, dtype=np.int32))

        if len(rows) == 0:
            return np.empty((0, self.num_cameras), dtype=np.int32)

        return np.stack(rows, axis=0)

    @property
    def multiview_sequence_frame_indices(self) -> list[ndarray]:
        """Get frame indices organized by subject, frame, and camera view.

        Returns
        -------
        list[ndarray]
            One ``int32`` array per subject with shape
            ``(sequence_length, num_cameras)``.  Only frames present in all
            cameras are included.
        """
        seq_groups: dict[int, dict[int, list[int]]] = {}
        for data_idx in range(len(self.frame_indexmap)):
            subj_idx, _cam_idx, frame_idx = self.frame_indexmap[data_idx]
            subj_idx = int(subj_idx)
            frame_idx = int(frame_idx)
            if subj_idx not in seq_groups:
                seq_groups[subj_idx] = {}
            if frame_idx not in seq_groups[subj_idx]:
                seq_groups[subj_idx][frame_idx] = []
            seq_groups[subj_idx][frame_idx].append(data_idx)

        result: list[ndarray] = []
        for subj_idx in sorted(seq_groups.keys()):
            fg = seq_groups[subj_idx]
            rows: list[ndarray] = []
            for frame_idx in sorted(fg.keys()):
                indices = sorted(
                    fg[frame_idx], key=lambda idx: int(self.frame_indexmap[idx][1])
                )
                if len(indices) == self.num_cameras:
                    rows.append(np.asarray(indices, dtype=np.int32))

            if len(rows) > 0:
                result.append(np.stack(rows, axis=0))

        return result

    def iter_multiview_sequence(
        self, subject_idx: int, *, undistort: bool | None = None
    ) -> Iterator[tuple[dict[str, Any], ...]]:
        """Yield complete frames as camera-ordered RGB and source metadata tuples."""
        if not 0 <= subject_idx < self.num_subjects:
            raise IndexError(f"subject_idx out of range: {subject_idx}")
        for indices in self.multiview_frame_indices:
            if self.frame_indexmap[indices[0], 0] == subject_idx:
                yield tuple(
                    self.fetch_frame_data(int(data_idx), undistort=undistort)
                    for data_idx in indices
                )
