"""Provide model-ready single-hand HOT3D frames from one artifact."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from common.utils.geometry import RotationCvt

from .._base.frame import (
    _FrameDatasetBase,
    build_frame_pipeline,
    validate_frame_settings,
)
from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.joint_supervision import joints_inside_image
from .dataset_index import HOT3DDatasetIndex
from .dataset_reader_h5 import (
    MANO_POSE_DIM,
    HOT3DGroundTruth,
    HOT3DGroundTruthReader,
    HOT3DHandGroundTruth,
    open_hot3d_ground_truth_reader,
)
from .frame_ops import build_fisheye624_crop_map, crop_camera_intrinsics

Split = Literal["train", "val", "test"]
HandType = Literal["left", "right"]

__all__ = ["HOT3DFrameDataset"]


class HOT3DFrameDataset(_FrameDatasetBase[HOT3DDatasetIndex]):
    """Expose one named hand of each bimanual HOT3D stream frame as a sample.

    Every exported Aria moment keeps its physical FISHEYE624 stream cameras
    in one artifact; ``hand_type`` picks the named hand every sample exposes,
    matching the Arctic, H2O3D, InterHand-expand, and ReInterHand single-hand
    consumption of bimanual sources. Samples only form on rows where the
    official export emitted that hand's virtual crop camera. Raw fisheye
    images are resampled through the GT-conditioned crop pinhole before the
    standard pinhole augmentation pipeline runs, so fisheye geometry never
    enters the pinhole-only warp augmentation.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        HOT3D root containing ``train_aria`` clips and ``H5Annotation``.
    hand_type : {"left", "right"}, default="right"
        Named hand every sample exposes.
    mode : {"train", "val", "test"}, default="train"
        External split selected from the split directory. HOT3D installs
        only the ``train`` list; this dataset is a training-only source.
    resolution : int, default=256
        Square model-input resolution in pixels.
    flip_left_hand : bool, default=False
        Mirror left-hand rows into a right-hand image and MANO convention.
    num_hypotheses : int, default=100
        Number of repeated complete ground-truth hypotheses.
    decimation : int or None, default=None
        Optional physical-time stride that retains all selected streams.
    bbox_expansion : float, default=1.5
        Expansion applied to the selected hand's joint crop extent.
    augment_pipeline : collections.abc.Sequence[str]
        Train-only ``geometric``, ``color``, and ``noise`` operations.
    annotation_h5_path : str or pathlib.Path or None, default=None
        Exact packed HDF5. ``None`` selects packed.
    split_dir : str or pathlib.Path or None, default=None
        Directory containing the ``train`` frame list.
    include_proximity_field : bool, default=False
        Add normalized contact targets in native MANO vertex order.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Complete-contact and no-contact distances in metres.

    Notes
    -----
    Stored joints are MANO-derived ground truth in metres and the physical
    stream camera's OpenCV coordinates; each sample re-expresses them in its
    hand's virtual crop camera before augmentation. The model sample's
    ``joint_supervision_valid`` combines annotation and image support.
    """

    _LABEL: ClassVar[str] = "HOT3D"
    _FLIP_MARKS_RIGHT: ClassVar[bool] = True

    reader: HOT3DGroundTruthReader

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
            else self.data_dir / "H5Annotation" / "HOT3D_GroundTruth_packed.h5"
        )
        split_root = (
            Path(split_dir)
            if split_dir is not None
            else annotation_path.parent / "splits"
        )
        self.reader = open_hot3d_ground_truth_reader(annotation_path, self.data_dir)
        self._configure_interaction_proximity(
            include_proximity_field,
            proximity_thresholds_m,
            annotation_path,
            "HOT3D_ProximityField.h5",
            f"hand_{hand_type}",
        )
        index = HOT3DDatasetIndex.from_split(
            annotation_path, split_root / f"{mode}.txt", split=mode
        ).select_valid_hand(hand_type)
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
        """Assemble the selected named hand of one stream frame.

        The fisheye source image is resampled into the hand's virtual crop
        camera at ``resolution`` and every stored physical-camera value is
        re-expressed in that crop camera, so later pinhole augmentation sees
        one consistent camera frame.
        """
        annotation_idx = self.index.annotation_index(sample_idx)
        ground_truth = self.reader.read_ground_truth(annotation_idx)
        hand = (
            ground_truth["hand_left"]
            if self.hand_type == "left"
            else ground_truth["hand_right"]
        )
        return _assemble_hand_frame_data(
            ground_truth,
            hand,
            self.reader.read_image(annotation_idx),
            self.resolution,
        )


def _assemble_hand_frame_data(
    ground_truth: HOT3DGroundTruth,
    hand: HOT3DHandGroundTruth,
    image: NDArray[np.uint8],
    resolution: int,
) -> dict[str, Any]:
    if not hand["crop_valid"]:
        raise ValueError("HOT3D samples require the selected hand's crop camera")
    camera = ground_truth["camera"]
    crop_camera_to_world = hand["crop_camera"]["camera_to_world"]
    fov = hand["crop_camera"]["fov"]
    map_x, map_y = build_fisheye624_crop_map(
        camera["projection_params"],
        camera["camera_to_world"],
        crop_camera_to_world,
        fov,
        resolution,
    )
    crop_image = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR)

    # Physical-camera values -> world -> crop camera (col-vector convention)
    source_to_world = np.asarray(camera["camera_to_world"], dtype=np.float64)
    crop_to_world = np.asarray(crop_camera_to_world, dtype=np.float64)
    joints_world = (
        np.asarray(hand["joint3d"], dtype=np.float64) @ source_to_world[:3, :3].T
        + source_to_world[:3, 3][None, :]
    )
    joints_crop = (joints_world - crop_to_world[:3, 3][None, :]) @ crop_to_world[
        :3, :3
    ]
    crop_intrinsics = crop_camera_intrinsics(fov, resolution)
    joint2d_crop = _project_pinhole(joints_crop, crop_intrinsics)

    mano_rvc = hand["mano_pose"].reshape(MANO_POSE_DIM, 3).copy()
    root_rotation = (
        crop_to_world[:3, :3].T
        @ source_to_world[:3, :3]
        @ np.asarray(RotationCvt.rvc_2_rmt(mano_rvc[0]), dtype=np.float64)
    )
    mano_rvc[0] = np.asarray(RotationCvt.rmt_2_rvc(root_rotation), dtype=np.float32)
    return {
        "img": crop_image,
        "is_right": hand["is_right"],
        "mano_rvc": mano_rvc,
        "mano_shape": hand["mano_shape"].copy(),
        "mano_trans": hand["mano_trans"].copy(),
        "joint3d": np.asarray(joints_crop, dtype=np.float32),
        "joint2d": joint2d_crop,
        "source_joint_annotation_valid": hand["joint_valid"].copy(),
        "source_image_joint_support": joints_inside_image(
            hand["joint2d"], image.shape[:2]
        ),
        "camera_K": crop_intrinsics,
        "camera_to_world": crop_camera_to_world.copy(),
        "source_hand_annotation_valid": ground_truth["hand_type_valid"],
    }


def _project_pinhole(
    points_camera: NDArray[np.floating], intrinsics: NDArray[np.floating]
) -> NDArray[np.float32]:
    points = np.asarray(points_camera, dtype=np.float64).reshape(-1, 3)
    camera_matrix = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)
    projected = points @ camera_matrix.T
    return np.asarray(projected[:, :2] / projected[:, 2:3], dtype=np.float32)
