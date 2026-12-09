"""Adapt cropped WildValidation images to the standard named-hand sample."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from common.utils.geometry.camera_models import PinholeCameraNumpy

from .._base.frame import (
    _FrameDatasetBase,
    build_frame_pipeline,
    validate_frame_settings,
)
from .dataset_index import WildValidationDatasetIndex
from .dataset_reader_h5 import HandName, WildValidationPseudoLabelReader

__all__ = ["WildValidationFrameDataset"]


class WildValidationFrameDataset(_FrameDatasetBase[WildValidationDatasetIndex]):
    """Provide deterministic model inputs for one native hand at a time.

    The installed square already frames both hands and their interaction.
    Model samples use the shared single-hand crop on top of that square.

    Parameters
    ----------
    data_dir : str or pathlib.Path or None
        Installed dataset root. None uses the project path manager.
    hand_type : {"left", "right"}
        Native MANO side. Left mirroring preserves this side for decoding.
    mode : {"test"}
        The sole installed split.
    resolution, bbox_expansion : int, float
        Model square size and expansion of the named-hand crop.
    flip_left_hand : bool
        Mirror the left-hand model input and labels.
    num_hypotheses : int
        Repeat the final estimate over the standard hypothesis axis.
    annotation_h5_path : str or pathlib.Path or None
        Override the packed annotation path.
    """

    _LABEL = "WildValidation"
    _FLIP_MARKS_RIGHT = False

    def __init__(
        self,
        data_dir: str | Path | None = None,
        hand_type: HandName = "right",
        mode: Literal["test"] = "test",
        resolution: int = 256,
        bbox_expansion: float = 1.5,
        flip_left_hand: bool = False,
        num_hypotheses: int = 1,
        annotation_h5_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        if mode != "test":
            raise ValueError("WildValidation is a test-only dataset")
        validate_frame_settings(mode, resolution, num_hypotheses, None)
        self._hand_column = {"left": 0, "right": 1}[hand_type]
        self.reader = WildValidationPseudoLabelReader(data_dir, annotation_h5_path)
        self.data_dir = self.reader.dataset_root
        self.index = WildValidationDatasetIndex.all(self.reader.annotation_h5_path)
        self.hand_type = hand_type
        self.mode = mode
        self.resolution = resolution
        self.bbox_expansion = bbox_expansion
        self.flip_left_hand = flip_left_hand
        self.num_hypotheses = num_hypotheses
        self.frame_augment_pipeline = build_frame_pipeline(
            mode, resolution, bbox_expansion, (), self._LABEL
        )

    def fetch_frame_data(
        self, sample_idx: int, get_img: bool = True
    ) -> dict[str, Any]:
        """Read one local row before the model's additional single-hand crop.

        Parameters
        ----------
        sample_idx : int
            Local frame row.
        get_img : bool
            Read the (512,512,3) uint8 RGB when true.

        Returns
        -------
        dict
            Cropped pinhole pixels and K, camera-space MANO in metres, native
            side, and saved per-joint pixel support.
        """
        annotation_idx = self.index.annotation_index(sample_idx)
        hand = self.reader.read_hand(annotation_idx, self.hand_type)
        camera = self.reader.read_camera(annotation_idx)
        joint2d, _ = PinholeCameraNumpy.project(
            hand["joint3d"], camera["intrinsics"]
        )
        frame = {
            "is_right": hand["is_right"],
            "joint3d": hand["joint3d"],
            "joint2d": joint2d.astype(np.float32),
            "source_image_joint_support": hand["joint_support"],
            "dataset_hand_usable": bool(
                self.index.frame_hand_valid[sample_idx, self._hand_column]
            ),
            "mano_rvc": hand["mano_pose"].reshape(16, 3),
            "mano_shape": hand["mano_shape"],
            "mano_trans": hand["mano_trans"],
            "camera_K": camera["intrinsics"],
            "camera_to_reference": camera["camera_to_reference"],
        }
        if get_img:
            frame["img"] = self.reader.read_image(annotation_idx)
        return frame
