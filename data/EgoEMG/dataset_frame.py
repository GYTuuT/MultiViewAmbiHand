"""Prepare one qualified EgoEMG hand in a same-axis local pinhole image."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .._base.frame import (
    _FrameDatasetBase,
    build_frame_pipeline,
    validate_frame_settings,
)
from .dataset_index import EgoEMGDatasetIndex
from .dataset_reader_h5 import (
    PACKED_NAME,
    EgoEMGGroundTruthReader,
    open_egoemg_ground_truth_reader,
)
from .frame_ops import crop_support, local_pinhole, rectify_image

__all__ = ["EgoEMGFrameDataset"]


class EgoEMGFrameDataset(_FrameDatasetBase[EgoEMGDatasetIndex]):
    """Rectify lens distortion before shared cropping, jitter, and mirroring.

    Parameters
    ----------
    data_dir : str or Path
        Prepared EgoEMG root containing the RGB sequences.
    hand_type : {"left", "right"}, default="right"
        Independently qualified native hand slot.
    mode : {"train"}, default="train"
        The prepared clips form one selectable training collection.
    resolution : int, default=256
        Output crop side length in pixels.
    flip_left_hand : bool, default=False
        Mirror left-hand samples into the canonical right MANO convention.
    num_hypotheses : int, default=100
        Number of repeated ground-truth pose hypotheses.
    decimation : int, optional
        Keep every n-th selected target instant before hand qualification.
    bbox_expansion : float, default=1.5
        Expansion of the hand crop.
    augment_pipeline : sequence of str
        Shared augmentation operations. Empty gives a fixed crop.
    annotation_h5_path : str or Path, optional
        Override the packed annotation beneath ``data_dir``.
    index : EgoEMGDatasetIndex, optional
        Candidate observation subset with its original annotation path.
    """

    _LABEL = "EgoEMG"
    _FLIP_MARKS_RIGHT = True
    reader: EgoEMGGroundTruthReader

    def __init__(
        self,
        data_dir: str | Path,
        hand_type: Literal["left", "right"] = "right",
        mode: Literal["train"] = "train",
        *,
        resolution: int = 256,
        flip_left_hand: bool = False,
        num_hypotheses: int = 100,
        decimation: int | None = None,
        bbox_expansion: float = 1.5,
        augment_pipeline: Sequence[str] = ("geometric", "color", "noise"),
        annotation_h5_path: str | Path | None = None,
        index: EgoEMGDatasetIndex | None = None,
    ) -> None:
        super().__init__()
        if mode != "train":
            raise ValueError("EgoEMG only supports mode='train'")
        validate_frame_settings(mode, resolution, num_hypotheses, decimation)
        self.data_dir = Path(data_dir)
        if index is None:
            path = annotation_h5_path or self.data_dir / "H5Annotation" / PACKED_NAME
            index = EgoEMGDatasetIndex.all(path)
        elif (
            annotation_h5_path is not None
            and Path(annotation_h5_path).resolve()
            != index.annotation_h5_path.resolve()
        ):
            raise ValueError(
                "EgoEMG index and annotation path refer to different files"
            )
        candidates = index.decimate(decimation) if decimation is not None else index
        self.index = candidates.select_valid_hand(hand_type)
        self.reader = open_egoemg_ground_truth_reader(
            index.annotation_h5_path, self.data_dir
        )
        self.hand_type = hand_type
        self.mode = mode
        self.resolution = resolution
        self.flip_left_hand = flip_left_hand
        self.num_hypotheses = num_hypotheses
        self.bbox_expansion = bbox_expansion
        self.frame_augment_pipeline = build_frame_pipeline(
            mode, resolution, bbox_expansion, augment_pipeline, self._LABEL
        )

    def fetch_frame_data(
        self, sample_idx: int, get_img: bool = True
    ) -> dict[str, Any]:
        """Read pre-augmentation metre joints, local pinhole pixels and MANO.

        ``sample_idx`` is local to the qualified single-hand index.
        ``get_img=False`` preserves geometry while avoiding JPEG and remap I/O.
        """
        row = self.index.annotation_index(sample_idx)
        truth = self.reader.read_ground_truth(row)
        hand = truth[f"hand_{self.hand_type}"]
        camera = truth["camera"]
        joints_cam = hand["joint3d"]
        rays, support, _ = crop_support(
            joints_cam, hand["joint2d"], camera["image_size_wh"]
        )
        projected = (joints_cam[:, 2] > 0) & np.isfinite(rays).all(axis=-1)
        rays[~projected] = rays[support].mean(axis=0)
        size = min(1024, max(512, 2 * self.resolution))
        joint2d, local_intrinsics = local_pinhole(rays, size, self.bbox_expansion)
        frame = {
            "is_right": hand["is_right"],
            "joint3d": joints_cam,
            "joint2d": joint2d,
            "source_image_joint_support": support,
            "mano_rvc": hand["mano_pose"].reshape(16, 3),
            "mano_shape": hand["mano_shape"],
            "mano_trans": hand["mano_trans"],
            "camera_K": local_intrinsics,
            "camera_to_world": camera["camera_to_world"],
            "ori_ind": row,
        }
        if get_img:
            frame["img"] = rectify_image(
                self.reader.read_image(row),
                camera["intrinsics"],
                camera["distortion"],
                camera["distortion_model"],
                local_intrinsics,
                size,
            )
        return frame
