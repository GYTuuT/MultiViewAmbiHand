"""Provide model-ready interacting-hand InterHand frames."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from common.training import SingleWarpAugmentState
from common.utils.geometry import RotationCvt

from .._base.frame import (
    build_frame_pipeline,
    assemble_hand_targets,
    validate_frame_settings,
)
from .._base.interaction_proximity import (
    DEFAULT_PROXIMITY_THRESHOLDS_M,
    InteractionProximityReader,
)
from .._base.joint_supervision import (
    joints_inside_image,
    uncropped_joint_image_support,
)
from .dataset_frame import Split
from .dataset_index import InterHandDatasetIndex
from .dataset_reader_h5 import (
    MANO_POSE_DIM,
    InterHandGroundTruthReader,
    InterHandHandGroundTruth,
    InterHandInteractGroundTruth,
    open_interhand_interact_ground_truth_reader,
)
from .frame_ops import bbox_xywh_to_corners

__all__ = ["InterHandInteractFrameDataset"]


class InterHandInteractFrameDataset(Dataset[dict[str, Any]]):
    """Load and jointly transform both hands from one interacting image.

    Both named hands share one image warp and one output intrinsic matrix. The
    spatial root delta sampled through the left-hand root is also applied to
    the right root, after which each root translation is independently
    reconstructed from its transformed pixel and original depth.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        InterHand2.6M root containing images and ``H5Annotation``.
    mode : {"train", "val", "test"}, default="train"
        External split selected from the interacting split directory.
    resolution : int, default=256
        Square model-input resolution in pixels.
    num_hypotheses : int, default=100
        Number of repeated complete ground-truth hypotheses per hand.
    decimation : int or None, default=None
        Optional physical-time stride that retains all selected views.
    bbox_expansion : float, default=1.5
        Expansion applied to the common bbox-and-42-joints crop extent.
    augment_pipeline : collections.abc.Sequence[str]
        Train-only ``geometric``, ``color``, and ``noise`` operations.
    annotation_h5_path : str or pathlib.Path or None, default=None
        Exact interact packed HDF5. ``None`` selects packed.
    split_dir : str or pathlib.Path or None, default=None
        Directory containing interact ``train``, ``val``, and ``test`` lists.
    include_proximity_field : bool, default=False
        Add normalized contact targets inside each named hand's output.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Complete-contact and no-contact distances in metres.
    """

    def __init__(
        self,
        data_dir: str | Path,
        mode: Split = "train",
        resolution: int = 256,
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
        validate_frame_settings(mode, resolution, num_hypotheses, decimation)
        self.data_dir = Path(data_dir)
        annotation_path = (
            Path(annotation_h5_path)
            if annotation_h5_path is not None
            else self.data_dir
            / "H5Annotation"
            / "InterHand_Interact_GroundTruth_packed.h5"
        )
        split_root = (
            Path(split_dir)
            if split_dir is not None
            else annotation_path.parent / "splits" / "interact"
        )
        self.reader: InterHandGroundTruthReader = (
            open_interhand_interact_ground_truth_reader(
                annotation_path, self.data_dir
            )
        )
        self.interaction_proximity_reader = (
            InteractionProximityReader(
                annotation_path.with_name("InterHand_ProximityField.h5"),
                annotation_path,
                proximity_thresholds_m,
            )
            if include_proximity_field
            else None
        )
        index = InterHandDatasetIndex.from_split(
            annotation_path, split_root / f"{mode}.txt", split=mode
        )
        self.index = index.decimate(decimation) if decimation is not None else index
        self.mode = mode
        self.resolution = resolution
        self.num_hypotheses = num_hypotheses
        self.frame_augment_pipeline = build_frame_pipeline(
            mode, resolution, bbox_expansion, augment_pipeline, "InterHand"
        )

    def __len__(self) -> int:
        """Return the number of split-local interacting image rows."""
        return len(self.index)

    def __getitem__(self, sample_idx: int) -> dict[str, Any]:
        """Return one jointly transformed image with two named hand samples."""
        frame_data = self.apply_transform_pipeline(self.fetch_frame_data(sample_idx))
        proj_K = torch.from_numpy(frame_data["proj_K"]).to(dtype=torch.float32)
        sample = {
            "image": torch.from_numpy(frame_data["img"])
            .permute(2, 0, 1)
            .to(dtype=torch.float32)
            / 255.0,
            "hand_type_valid": torch.tensor(
                frame_data["hand_type_valid"], dtype=torch.bool
            ),
            "hand_left": assemble_hand_targets(
                frame_data["hand_left"],
                frame_data["hand_left"],
                self.num_hypotheses,
                proj_K,
            ),
            "hand_right": assemble_hand_targets(
                frame_data["hand_right"],
                frame_data["hand_right"],
                self.num_hypotheses,
                proj_K,
            ),
            "proj_K": proj_K,
            "image_size": torch.tensor(
                [self.resolution, self.resolution], dtype=torch.float32
            ),
        }
        if self.interaction_proximity_reader is not None:
            annotation_idx = self.index.annotation_index(sample_idx)
            for hand_slot in ("hand_left", "hand_right"):
                sample[hand_slot].update(
                    self.interaction_proximity_reader.read_interaction_proximity_field(
                        annotation_idx, hand_slot
                    )
                )
        return sample

    def fetch_frame_data(self, sample_idx: int) -> dict[str, Any]:
        """Assemble one native interacting frame before the common warp."""
        annotation_idx = self.index.annotation_index(sample_idx)
        ground_truth = self.reader.read_ground_truth(annotation_idx)
        if "hand_left" not in ground_truth or "hand_right" not in ground_truth:
            raise ValueError("Interact reader returned a single-hand row")
        return _assemble_interact_frame_data(
            ground_truth, self.reader.read_image(annotation_idx)
        )

    def apply_transform_pipeline(self, frame_data: dict[str, Any]) -> dict[str, Any]:
        """Apply one image warp and preserve both independent MANO roots.

        Side Effects
        ------------
        Mutates and returns ``frame_data``. Both named hands share image and
        intrinsic transforms but retain their own root position and depth.
        """
        left = frame_data["hand_left"]
        right = frame_data["hand_right"]
        source_hw = frame_data["img"].shape[:2]
        source_support = tuple(
            uncropped_joint_image_support(hand, source_hw) for hand in (left, right)
        )
        crop_points = np.concatenate(
            (
                bbox_xywh_to_corners(frame_data["bbox"]),
                left["joint2d"],
                right["joint2d"],
            ),
            axis=0,
        )
        points3d = np.concatenate((left["joint3d"], right["joint3d"]), axis=0)
        left_root_before = RotationCvt.rvc_2_rmt(left["mano_rvc"][0])
        right_root_before = RotationCvt.rvc_2_rmt(right["mano_rvc"][0])
        transformed = self.frame_augment_pipeline.run(
            SingleWarpAugmentState(
                image=frame_data["img"],
                pts2d=crop_points,
                pts3d=points3d,
                cam_K=frame_data["camera_K"],
                global_rotation=left_root_before,
            )
        )
        if transformed.pts2d is None or transformed.pts3d is None:
            raise ValueError("InterHand augmentation must preserve both hands")
        if transformed.cam_K is None or transformed.global_rotation is None:
            raise ValueError("InterHand augmentation must preserve camera and roots")
        frame_data["img"] = transformed.image
        frame_data["proj_K"] = transformed.cam_K
        left["joint2d"] = transformed.pts2d[4:25]
        right["joint2d"] = transformed.pts2d[25:46]
        left["joint3d"] = transformed.pts3d[:21]
        right["joint3d"] = transformed.pts3d[21:]
        left_root_after = transformed.global_rotation
        root_delta = left_root_after @ left_root_before.T
        left["mano_rvc"][0] = RotationCvt.rmt_2_rvc(left_root_after)
        right["mano_rvc"][0] = RotationCvt.rmt_2_rvc(root_delta @ right_root_before)
        for hand, support in zip((left, right), source_support, strict=True):
            hand["joint_image_support"] = support & joints_inside_image(
                hand["joint2d"], transformed.image.shape[:2]
            )
        return frame_data

    def sequence_frame_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return split-local rows grouped by sequence and camera view."""
        return self.index.sequence_view_sample_indices


def _assemble_interact_frame_data(
    ground_truth: InterHandInteractGroundTruth, image: NDArray[np.uint8]
) -> dict[str, Any]:
    camera = ground_truth["camera"]
    return {
        "img": image,
        "bbox": ground_truth["bbox"].copy(),
        "camera_K": camera["intrinsics"].copy(),
        "camera_to_world": camera["camera_to_world"].copy(),
        "hand_type_valid": ground_truth["hand_type_valid"],
        "hand_left": _assemble_named_hand(
            ground_truth["hand_left"], ground_truth["hand_type_valid"]
        ),
        "hand_right": _assemble_named_hand(
            ground_truth["hand_right"], ground_truth["hand_type_valid"]
        ),
    }


def _assemble_named_hand(
    hand: InterHandHandGroundTruth, hand_type_valid: bool
) -> dict[str, Any]:
    return {
        "is_right": hand["is_right"],
        "mano_rvc": hand["mano_pose"].reshape(MANO_POSE_DIM, 3).copy(),
        "mano_shape": hand["mano_shape"].copy(),
        "mano_trans": hand["mano_trans"].copy(),
        "joint3d": hand["joint3d"].copy(),
        "joint2d": hand["joint2d"].copy(),
        "source_joint_annotation_valid": hand["joint_valid"].copy(),
        "source_hand_annotation_valid": hand_type_valid,
    }
