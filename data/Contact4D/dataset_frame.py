"""Prepare one eligible Contact4D hand in a local pinhole camera."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from .._base.frame import (
    _FrameDatasetBase,
    build_frame_pipeline,
    validate_frame_settings,
)
from .dataset_index import Contact4DDatasetIndex
from .dataset_reader_h5 import (
    PACKED_NAME,
    Contact4DGroundTruthReader,
    open_contact4d_ground_truth_reader,
)
from .frame_ops import (
    crop_calibration,
    image_support,
    local_pinhole,
    project_source_hand,
    rectify_image,
)

__all__ = ["Contact4DFrameDataset"]


class Contact4DFrameDataset(_FrameDatasetBase[Contact4DDatasetIndex]):
    """Read qualified observations of a selected hand as training tensors.

    The Exo fisheye rectifies into a same-axis local pinhole image before the
    shared spatial augmentation. A mirrored left sample keeps its native MANO
    asset side because the original left shape basis is used.

    Parameters
    ----------
    data_dir : str or Path
        Contact4D root containing the installed Exo JPEGs.
    hand_type : {"left", "right"}, default="right"
        One named hand slot with geometric crop eligibility.
    mode : {"train"}, default="train"
        The installed Exo collection serves as a single training set.
    resolution : int, default=256
        Square output image size.
    flip_left_hand : bool, default=False
        Mirror left image and pose to right-oriented coordinates.
    num_hypotheses : int, default=100
        Number of repeated full ground-truth pose hypotheses.
    decimation : int, optional
        Retain every n-th source instant per sequence before hand selection.
    bbox_expansion : float, default=1.5
        Expansion of the final hand crop.
    augment_pipeline : sequence of str
        Shared augmentation operations. An empty sequence gives a fixed crop.
    annotation_h5_path : str or Path, optional
        Override the default packed annotation file.
    index : Contact4DDatasetIndex, optional
        Candidate observation subset and its annotation path.
    """

    _LABEL = "Contact4D"
    _FLIP_MARKS_RIGHT = False
    reader: Contact4DGroundTruthReader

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
        index: Contact4DDatasetIndex | None = None,
    ) -> None:
        super().__init__()
        if mode != "train":
            raise ValueError("Contact4D only supports mode='train'")
        validate_frame_settings(mode, resolution, num_hypotheses, decimation)
        self.data_dir = Path(data_dir)
        if index is None:
            path = annotation_h5_path or self.data_dir / "H5Annotation" / PACKED_NAME
            index = Contact4DDatasetIndex.all(path)
        elif (
            annotation_h5_path is not None
            and Path(annotation_h5_path).resolve()
            != index.annotation_h5_path.resolve()
        ):
            raise ValueError(
                "Contact4D index and annotation path refer to different files"
            )
        candidates = index.decimate(decimation) if decimation is not None else index
        self.index = candidates.select_valid_hand(hand_type)
        self.reader = open_contact4d_ground_truth_reader(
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
        """Fetch one local row before augmentation and optional mirroring.

        Parameters
        ----------
        sample_idx : int
            Local row of the qualified, selected-hand index.
        get_img : bool, default=True
            Read and rectify JPEG pixels. Calibration and joints are identical
            for geometry-only calls.

        Returns
        -------
        dict
            Pinhole pixels, camera-space metre joints, MANO, camera calibration
            and installed-image support. ``img`` contains uint8 HWC when requested.
        """
        row = self.index.annotation_index(sample_idx)
        truth = self.reader.read_ground_truth(row)
        hand = (
            truth["hand_left"] if self.hand_type == "left" else truth["hand_right"]
        )
        camera = truth["camera"]
        if hand is None:
            raise ValueError(
                f"Qualified Contact4D row {row} has no {self.hand_type} fit"
            )
        # Evaluate support in the retained region before pixel-center resizing.
        support_K, support_wh = crop_calibration(
            camera["source_intrinsics"], camera["image_crop_xyxy"]
        )
        rays, source_uv_px = project_source_hand(
            hand["joint3d"], support_K, camera["distortion"]
        )
        support = image_support(hand["joint3d"], source_uv_px, support_wh)
        size = min(1024, max(512, 2 * self.resolution))
        joint2d, local_intrinsics = local_pinhole(rays, size, self.bbox_expansion)
        frame = {
            "is_right": hand["is_right"],
            "joint3d": hand["joint3d"],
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
                local_intrinsics,
                size,
            )
        return frame
