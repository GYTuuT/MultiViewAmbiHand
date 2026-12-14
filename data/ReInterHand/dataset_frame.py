"""Provide model-ready single-hand ReInterHand frames from one artifact."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from .._base.frame import (
    _FrameDatasetBase,
    build_frame_pipeline,
    validate_frame_settings,
)
from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .dataset_index import ReInterHandDatasetIndex
from .dataset_reader_h5 import (
    MANO_POSE_DIM,
    ReInterHandGroundTruth,
    ReInterHandGroundTruthReader,
    ReInterHandHandGroundTruth,
    open_reinterhand_ground_truth_reader,
)

Split = Literal["train", "val", "test"]
HandType = Literal["left", "right"]

__all__ = ["ReInterHandFrameDataset"]


class ReInterHandFrameDataset(_FrameDatasetBase[ReInterHandDatasetIndex]):
    """Expose one named hand of each bimanual ReInterHand frame as a sample.

    Every 5-fps capture moment keeps twenty camera views in one artifact;
    ``hand_type`` picks the named hand every sample exposes, matching the
    Arctic, H2O3D, and InterHand-expand single-hand consumption of bimanual
    sources. The crop uses only the selected hand's joints because the
    stored bbox covers both hands.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        ReInterHand root containing ``m--*`` captures and ``H5Annotation``.
    hand_type : {"left", "right"}, default="right"
        Named hand every sample exposes.
    mode : {"train", "val", "test"}, default="train"
        External split selected from the split directory. ReInterHand
        installs only ``train`` and ``test`` lists.
    resolution : int, default=256
        Square model-input resolution in pixels.
    flip_left_hand : bool, default=False
        Mirror left-hand rows into a right-hand image and MANO convention.
    num_hypotheses : int, default=100
        Number of repeated complete ground-truth hypotheses.
    decimation : int or None, default=None
        Optional physical-time stride that retains all selected views.
    bbox_expansion : float, default=1.5
        Expansion applied to the selected hand's joint crop extent.
    augment_pipeline : collections.abc.Sequence[str]
        Train-only ``geometric``, ``color``, and ``noise`` operations.
    annotation_h5_path : str or pathlib.Path or None, default=None
        Exact packed HDF5. ``None`` selects packed.
    split_dir : str or pathlib.Path or None, default=None
        Directory containing ``train`` and ``test`` frame lists.
    include_proximity_field : bool, default=False
        Add normalized contact targets for the selected native hand.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Complete-contact and no-contact distances in metres.

    Notes
    -----
    Joints are MANO-derived ground truth in metres and OpenCV camera
    coordinates. ``joint_supervision_valid`` combines annotation and image support.
    """

    _LABEL: ClassVar[str] = "ReInterHand"
    _FLIP_MARKS_RIGHT: ClassVar[bool] = True

    reader: ReInterHandGroundTruthReader

    def __init__(
        self,
        data_dir: str | Path,
        hand_type: HandType = "right",
        mode: Split = "train",
        resolution: int = 256,
        flip_left_hand: bool = False,
        num_hypotheses: int = 100,
        decimation: int | None = None,
        bbox_expansion: float = 1.5,
        augment_pipeline: Sequence[str] = ("geometric", "color", "noise"),
        annotation_h5_path: str | Path | None = None,
        split_dir: str | Path | None = None,
        *,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        super().__init__()
        if hand_type not in {"left", "right"}:
            raise ValueError(f"hand_type must be left or right, got {hand_type!r}")
        validate_frame_settings(mode, resolution, num_hypotheses, decimation)
        self.data_dir = Path(data_dir)
        annotation_path = (
            Path(annotation_h5_path)
            if annotation_h5_path is not None
            else self.data_dir / "H5Annotation" / "ReInterHand_GroundTruth_packed.h5"
        )
        split_root = (
            Path(split_dir)
            if split_dir is not None
            else annotation_path.parent / "splits"
        )
        self.reader = open_reinterhand_ground_truth_reader(
            annotation_path, self.data_dir
        )
        self._configure_interaction_proximity(
            include_proximity_field,
            proximity_thresholds_m,
            annotation_path,
            "ReInterHand_ProximityField.h5",
            f"hand_{hand_type}",
        )
        index = ReInterHandDatasetIndex.from_split(
            annotation_path, split_root / f"{mode}.txt", split=mode
        )
        self.index = index.decimate(decimation) if decimation is not None else index
        self.mode = mode
        self.hand_type = hand_type
        self.resolution = resolution
        self.flip_left_hand = flip_left_hand
        self.num_hypotheses = num_hypotheses
        self.frame_augment_pipeline = build_frame_pipeline(
            mode, resolution, bbox_expansion, augment_pipeline, self._LABEL
        )

    def fetch_frame_data(self, sample_idx: int) -> dict[str, Any]:
        """Assemble the selected named hand of one bimanual frame."""
        annotation_idx = self.index.annotation_index(sample_idx)
        ground_truth = self.reader.read_ground_truth(annotation_idx)
        hand = (
            ground_truth["hand_left"]
            if self.hand_type == "left"
            else ground_truth["hand_right"]
        )
        return _assemble_hand_frame_data(
            ground_truth, hand, self.reader.read_image(annotation_idx)
        )


def _assemble_hand_frame_data(
    ground_truth: ReInterHandGroundTruth,
    hand: ReInterHandHandGroundTruth,
    image: NDArray[np.uint8],
) -> dict[str, Any]:
    camera = ground_truth["camera"]
    return {
        "img": image,
        "is_right": hand["is_right"],
        "mano_rvc": hand["mano_pose"].reshape(MANO_POSE_DIM, 3).copy(),
        "mano_shape": hand["mano_shape"].copy(),
        "mano_trans": hand["mano_trans"].copy(),
        "joint3d": hand["joint3d"].copy(),
        "joint2d": hand["joint2d"].copy(),
        "source_joint_annotation_valid": hand["joint_valid"].copy(),
        "camera_K": camera["intrinsics"].copy(),
        "camera_to_world": camera["camera_to_world"].copy(),
        "source_hand_annotation_valid": ground_truth["hand_type_valid"],
    }
