"""Contact4D packed annotation codec and global JPEG-row reader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from common.utils.geometry.rotation_conversions import RotationCvt
from common.utils.io.cross_filesystem import read_image_rgb
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin
from common.utils.io.h5_store import open_h5_readonly

from .._base.index import freeze_bool, freeze_int64, read_string_table
from .frame_ops import crop_calibration

__all__ = ["Contact4DGroundTruthReader", "open_contact4d_ground_truth_reader"]
PACKED_NAME = "Contact4D_GroundTruth_packed.h5"
PENDING_CROP_FILENAME = ".exo_image_crops.pending.json"
HAND_SIDES = {"left": 0, "right": 1}
type CropBox = tuple[int, int, int, int]
type ImageSize = tuple[int, int]


class _CameraGroundTruth(TypedDict):
    intrinsics: NDArray[np.float32]
    source_intrinsics: NDArray[np.float32]
    image_size: tuple[int, int]
    image_crop_xyxy: CropBox
    distortion: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


class _HandGroundTruth(TypedDict):
    is_right: bool
    joint3d: NDArray[np.float32]
    mano_fit_rot_mats: NDArray[np.float32]
    mano_shape: NDArray[np.float32]
    mano_model_trans: NDArray[np.float32]
    mano_pose: NDArray[np.float32]
    mano_trans: NDArray[np.float32]


class _FrameGroundTruth(TypedDict):
    camera: _CameraGroundTruth
    hand_left: _HandGroundTruth | None
    hand_right: _HandGroundTruth | None
    hand_crop_valid: NDArray[np.bool_]


def pack_camera(intrinsics, camera_to_world) -> NDArray[np.float32]:
    """Pack eight fisheye parameters and the per-frame pose into 24 floats."""
    return np.concatenate(
        (intrinsics, camera_to_world.reshape(16)), dtype=np.float32
    )


def pack_hand(is_right, joints_cam, fit_rot_mats_cam, betas, model_trans_cam):
    """Pack 221 floats with source MANO geometry expressed in the camera."""
    return np.concatenate(
        (
            [is_right],
            joints_cam.reshape(63),
            fit_rot_mats_cam.reshape(144),
            betas.reshape(10),
            model_trans_cam.reshape(3),
        ),
        dtype=np.float32,
    )


def fisheye_parameters(parameters: NDArray[np.floating]):
    fx, fy, cx, cy = parameters[:4]
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    return intrinsics, np.asarray(parameters[4:8], dtype=np.float32)


def _unpack_hand(payload: NDArray[np.float32]) -> _HandGroundTruth:
    joints_cam = payload[1:64].reshape(21, 3)
    fit_rot_mats = payload[64:208].reshape(16, 3, 3)
    left, _, right_t = np.linalg.svd(fit_rot_mats)
    left[:, :, -1] *= np.linalg.det(left @ right_t)[:, None].round()
    rotations = left @ right_t
    return {
        "is_right": bool(payload[0]),
        "joint3d": joints_cam,
        "mano_fit_rot_mats": fit_rot_mats,
        "mano_shape": payload[208:218],
        "mano_model_trans": payload[218:221],
        "mano_pose": RotationCvt.rmt_2_rvc(rotations).reshape(48),
        "mano_trans": joints_cam[0].copy(),
    }


class Contact4DGroundTruthReader(ProcessLocalH5HandleMixin):
    """Read every JPEG row and its independent native left and right fits.

    Canonical JPEG paths and qualification tables are loaded at construction.
    Payloads use a lazy process-local handle and retain fits outside the JPEG.

    Parameters
    ----------
    annotation_h5_path, dataset_root : str or Path
        Packed ground truth and the root of its relative source JPEG paths.

    Attributes
    ----------
    image_size : numpy.ndarray
        Original image width and height in pixels. Each camera payload also
        provides the dimensions and intrinsics of the installed JPEG.
    """

    def __init__(
        self, annotation_h5_path: str | Path, dataset_root: str | Path
    ) -> None:
        super().__init__(annotation_h5_path)
        self.dataset_root = Path(dataset_root)
        pending = self.dataset_root / PENDING_CROP_FILENAME
        if pending.exists():
            raise RuntimeError(f"Contact4D JPEG crop in progress: {pending}")
        self._image_sizes = None
        with open_h5_readonly(self.annotation_h5_path) as store:
            self.frame_names = read_string_table(store, "metadata/frame_names")
            self.image_size = freeze_int64(store.read("metadata/image_size"))
            self.frame_hand_crop_valid = freeze_bool(
                store.read("metadata/frame_hand_crop_valid")
            )
            if "metadata/frame_image_sizes_wh" in store:
                self._image_sizes = freeze_int64(
                    store.read("metadata/frame_image_sizes_wh")
                )
                self._image_crops = freeze_int64(
                    store.read("metadata/frame_image_crops_xyxy")
                )
                self._source_intrinsics = store.read(
                    "metadata/frame_source_intrinsics"
                )
        self._source_wh = (int(self.image_size[0]), int(self.image_size[1]))
        self._legacy_crops = None
        if self._image_sizes is None:
            crop_path = self.dataset_root / "exo_image_crops.json"
            if crop_path.is_file():
                installed = json.loads(crop_path.read_text(encoding="utf-8"))
                if tuple(installed["source_image_wh"]) != self._source_wh:
                    raise ValueError(
                        f"{crop_path}: expected source dimensions {self._source_wh}"
                    )
                self._legacy_crops = installed["crops"]

    def __len__(self) -> int:
        return len(self.frame_names)

    def frame_name(self, annotation_idx: int) -> str:
        """Resolve a nonnegative global row to its root-relative JPEG key."""
        if not 0 <= annotation_idx < len(self):
            raise IndexError(
                f"Contact4D annotation row out of range: {annotation_idx}"
            )
        return self.frame_names[annotation_idx]

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve the original JPEG path of a global annotation row."""
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read installed HWC uint8 RGB pixels in the returned camera coordinates."""
        name = self.frame_name(annotation_idx)
        path = self.dataset_root / name
        image = read_image_rgb(path)
        image_wh = self._image_size(annotation_idx, name)
        if (image.shape[1], image.shape[0]) != image_wh:
            raise ValueError(
                f"{path}: JPEG dimensions disagree with installed crop {image_wh}"
            )
        return image

    def _image_region(self, row: int, name: str) -> CropBox:
        if self._image_sizes is not None:
            left, top, right, bottom = map(int, self._image_crops[row])
            return left, top, right, bottom
        if self._legacy_crops is None:
            return (0, 0, *self._source_wh)
        session, _, _, view, _, _ = name.split("/")
        left, top, right, bottom = self._legacy_crops[session][view]
        return left, top, right, bottom

    def _image_size(self, row: int, name: str) -> ImageSize:
        if self._image_sizes is not None:
            width, height = map(int, self._image_sizes[row])
            return width, height
        left, top, right, bottom = self._image_region(row, name)
        return right - left, bottom - top

    def read_ground_truth(self, annotation_idx: int) -> _FrameGroundTruth:
        """Decode camera, source MANO geometry and qualifications of one row.

        Parameters
        ----------
        annotation_idx : int
            Global JPEG row, independent of any local dataset selection.

        Returns
        -------
        dict
            Installed and source fisheye calibration, named hand slots, and
            geometric crop eligibility ordered [left, right]. Each present hand
            includes camera-space source joints and fit parameters in metres.
            Training pose is the full axis-angle SO(3) projection of the fit.
        """
        name = self.frame_name(annotation_idx)
        store = self.h5_handle
        payload = store.read(f"{name}/camera")
        intrinsics, distortion = fisheye_parameters(payload)
        image_crop_xyxy = self._image_region(annotation_idx, name)
        if self._image_sizes is None:
            source_intrinsics = intrinsics
            intrinsics, _ = crop_calibration(source_intrinsics, image_crop_xyxy)
        else:
            source_intrinsics, _ = fisheye_parameters(
                self._source_intrinsics[annotation_idx]
            )
        image_size = self._image_size(annotation_idx, name)
        left_path, right_path = f"{name}/hand_left", f"{name}/hand_right"
        left = _unpack_hand(store.read(left_path)) if left_path in store else None
        right = _unpack_hand(store.read(right_path)) if right_path in store else None
        return {
            "camera": {
                "intrinsics": intrinsics,
                "source_intrinsics": source_intrinsics,
                "image_size": image_size,
                "image_crop_xyxy": image_crop_xyxy,
                "distortion": distortion,
                "camera_to_world": payload[8:24].reshape(4, 4),
            },
            "hand_left": left,
            "hand_right": right,
            "hand_crop_valid": self.frame_hand_crop_valid[annotation_idx],
        }


def open_contact4d_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> Contact4DGroundTruthReader:
    """Open global Contact4D rows with lazy payload and RGB access.

    Parameters
    ----------
    annotation_h5_path, dataset_root : str or Path
        Packed H5 path and base for its root-relative JPEG keys.

    Returns
    -------
    Contact4DGroundTruthReader
        Reader backed by a read-only HDF5 handle per worker process.
    """
    return Contact4DGroundTruthReader(annotation_h5_path, dataset_root)
