"""Read installed WildValidation RGB and packed offline MANO estimates."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from ProjectPathManager import PROJECT_PATH_MANAGER
from common.utils.io import open_h5_readonly, read_image_rgb
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin

from .._base.index import read_string_table

__all__ = ["WildValidationPseudoLabelReader"]

_ANNOTATION = "H5Annotation/WildValidation_PseudoLabels_packed.h5"
type HandName = Literal["left", "right"]


class WildValidationPseudoLabelReader(ProcessLocalH5HandleMixin):
    """Resolve global RGB rows to clip cameras and native named-hand estimates.

    The reader uses the installation's own files and process-local HDF5
    handles. The same global row addresses both hands in one camera image.

    Parameters
    ----------
    data_dir : str or pathlib.Path or None
        Installed dataset root. None uses the project path manager.
    annotation_h5_path : str or pathlib.Path or None
        Override the packed artifact path for a staged installation.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        annotation_h5_path: str | Path | None = None,
    ) -> None:
        self.dataset_root = (
            PROJECT_PATH_MANAGER.wild_validation.root
            if data_dir is None
            else Path(data_dir)
        )
        path = (
            self.dataset_root / _ANNOTATION
            if annotation_h5_path is None
            else Path(annotation_h5_path)
        )
        super().__init__(path)
        with open_h5_readonly(path) as store:
            self.frame_names = read_string_table(store, "metadata/frame_names")
            self._rows_by_name = {
                name: index for index, name in enumerate(self.frame_names)
            }
            self._camera_indices = store.read("metadata/camera_indices")
            self._camera_K = store.read("cameras/intrinsics")
            self._camera_to_reference = store.read("cameras/camera_to_reference")
            self._support = store.read("metadata/joint_support").astype(np.bool_)

    def __len__(self) -> int:
        """Return the number of annotated JPEGs."""
        return len(self.frame_names)

    def annotation_index(self, frame_name: str) -> int:
        """Look up the global row for a dataset-relative JPEG key."""
        return self._rows_by_name[frame_name]

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Decode the row's fixed-crop RGB image as uint8 HWC."""
        return read_image_rgb(self.dataset_root / self.frame_names[annotation_idx])

    def read_camera(self, annotation_idx: int) -> dict[str, NDArray[np.float32]]:
        """Read cropped pinhole K and optical-camera-to-reference extrinsics."""
        camera_row = self._camera_indices[annotation_idx]
        return {
            "intrinsics": self._camera_K[camera_row].copy(),
            "camera_to_reference": self._camera_to_reference[camera_row].copy(),
        }

    def read_hand(self, annotation_idx: int, hand_type: HandName) -> dict[str, Any]:
        """Decode a native hand without changing the camera frame or side.

        Parameters
        ----------
        annotation_idx : int
            Global row in metadata/frame_names.
        hand_type : {"left", "right"}
            Native MANO side.

        Returns
        -------
        dict
            Natural-order joint3d (21,3) and wrist mano_trans (3,) in camera
            metres. Full axis-angle mano_pose (48,) in radians, mano_shape
            (10,), native is_right, and joint_support (21,) in the crop.
        """
        side = {"left": 0, "right": 1}[hand_type]
        payload = self.h5_handle.read(f"hands/{hand_type}", np.s_[annotation_idx])
        return {
            "is_right": bool(payload[0]),
            "joint3d": payload[1:64].reshape(21, 3),
            "mano_pose": payload[64:112],
            "mano_shape": payload[112:122],
            "mano_trans": payload[122:125],
            "joint_support": self._support[annotation_idx, side].copy(),
        }

    def read_pseudo_labels(self, annotation_idx: int) -> dict[str, Any]:
        """Return both hand estimates, the camera, and traceable source identity.

        Parameters
        ----------
        annotation_idx : int
            Global JPEG row.

        Returns
        -------
        dict
            Camera and named hands, common timestamp_s, per-view timestamp,
            relative source image path, capture and result row provenance.
        """
        store = self.h5_handle
        row = np.s_[annotation_idx]
        return {
            "camera": self.read_camera(annotation_idx),
            "hand_left": self.read_hand(annotation_idx, "left"),
            "hand_right": self.read_hand(annotation_idx, "right"),
            "timestamp_s": float(store.read("metadata/frame_timestamps", row)),
            "view_timestamp_s": float(store.read("metadata/view_timestamps", row)),
            "source_image": store.read("metadata/source_images", row, asstr=True),
            "capture_row": int(store.read("metadata/capture_rows", row)),
            "result_row": int(store.read("metadata/result_rows", row)),
        }
