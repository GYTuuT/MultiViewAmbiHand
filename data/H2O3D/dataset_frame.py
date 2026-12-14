"""Provide model-ready H2O3D frames from readers and index views."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from common.training import (
    SingleWarpAugmentPipeline,
    SingleWarpAugmentState,
    SingleWarpSpatialOp,
)

from .._base.frame import _FrameDatasetBase, build_frame_pipeline
from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .._base.joint_supervision import (
    complete_hand_annotation_valid,
    joints_inside_image,
    build_hand_and_joint_masks,
    uncropped_joint_image_support,
)
from .dataset_index import H2O3DDatasetIndex
from .dataset_reader_h5 import (
    MANO_POSE_DIM,
    H2O3DAnnotationSplit,
    H2O3DGroundTruth,
    H2O3DGroundTruthReader,
    open_h2o3d_ground_truth_reader,
)
from .frame_ops import project_camera_points

__all__ = [
    "H2O3DBaseFrameDataset",
    "H2O3DTrainFrameDataset",
    "H2O3DEvalFrameDataset",
]

HandType = Literal["left", "right"]


class H2O3DBaseFrameDataset(_FrameDatasetBase[H2O3DDatasetIndex]):
    """Compose a global reader and a split-local H2O3D index.

    Parameters
    ----------
    reader : H2O3DGroundTruthReader
        Global layout-independent GroundTruth reader.
    index : H2O3DDatasetIndex
        Split-local metadata view over the same HDF5.
    mode : {"train", "evaluation"}
        Owner required for every frame in ``index``.
    resolution : int
        Square model-input resolution in pixels.
    bbox_expansion : float
        Keypoint or bounding-box expansion used during crop and resize.
    hand_type : {"left", "right"}
        Named hand every sample exposes.
    include_proximity_field : bool, default=False
        Add normalized contact targets in native MANO vertex order.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Complete-contact and no-contact distances in metres.
    """

    reader: H2O3DGroundTruthReader

    def __init__(
        self,
        reader: H2O3DGroundTruthReader,
        index: H2O3DDatasetIndex,
        mode: Literal["train", "evaluation"],
        resolution: int,
        bbox_expansion: float,
        hand_type: HandType,
        *,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        super().__init__()
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if hand_type not in {"left", "right"}:
            raise ValueError(f"hand_type must be left or right, got {hand_type!r}")
        if reader.annotation_h5_path.resolve() != index.annotation_h5_path.resolve():
            raise ValueError("H2O3D reader and index must reference the same HDF5")
        unexpected_owners = {
            owner for owner in index.annotation_splits if owner != mode
        }
        if unexpected_owners:
            raise ValueError(
                f"{mode!r} frame wrapper received owners {sorted(unexpected_owners)!r}"
            )

        self.reader = reader
        self.index = index
        self._configure_interaction_proximity(
            include_proximity_field,
            proximity_thresholds_m,
            reader.annotation_h5_path,
            "H2O3D_ProximityField.h5",
            f"hand_{hand_type}",
        )
        self.mode: H2O3DAnnotationSplit = mode
        self.resolution = resolution
        self.bbox_expansion = bbox_expansion
        self.hand_type: HandType = hand_type

    def fetch_frame_data(
        self, sample_idx: int, get_img: bool = True
    ) -> dict[str, Any]:
        """Assemble one split-local frame before crop and augmentation."""
        annotation_idx = self.index.annotation_index(sample_idx)
        ground_truth = self.reader.read_ground_truth(annotation_idx)
        image = self.reader.read_image(annotation_idx) if get_img else None
        return _assemble_frame_data(ground_truth, self.hand_type, image)


class H2O3DTrainFrameDataset(H2O3DBaseFrameDataset):
    """Load, augment, and tensorize official-train H2O3D frames.

    Each source image carries both named hands; one sample exposes the hand
    selected by ``hand_type``. Official per-joint and per-pose validity masks
    feed ``hand_supervision_valid``. The final joint masks also require source
    joint annotation validity.

    ``include_proximity_field`` adds normalized contact targets for the
    selected native hand. ``proximity_thresholds_m`` defaults to
    ``(0.0, 0.025)`` metres in complete-contact, no-contact order.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        H2O3D root containing images and the default ``H5Annotation`` folder.
    hand_type : {"left", "right"}, default="right"
        Named hand exposed by every sample.
    resolution : int, default=256
        Square model-input resolution in pixels.
    flip_left_hand : bool, default=False
        Whether left-hand samples are mirrored into right-hand geometry.
        ``is_right`` flips to true together with the mirroring because the
        official left-hand annotations already follow the fixed-left-shapedirs
        convention, making the flipped sample right-MANO-consistent.
    num_hypotheses : int, default=100
        Number of pose and repeated root-depth hypotheses.
    decimation : int or None, default=None
        Optional temporal stride applied independently to every sequence-view
        clip.
    bbox_expansion : float, default=1.5
        Hand bounding-box expansion used during crop and resize.
    augment_pipeline : sequence of str, default=("geometric", "color", "noise")
        Enabled augmentation blocks in application order.
    annotation_h5_path : str or pathlib.Path or None, default=None
        Exact packed GroundTruth file. ``None`` selects packed.
    split_dir : str or pathlib.Path or None, default=None
        Folder containing official ``train.txt`` and ``evaluation.txt`` files.
    """

    _LABEL: ClassVar[str] = "H2O3D"
    _FLIP_MARKS_RIGHT: ClassVar[bool] = True

    def __init__(
        self,
        data_dir: str | Path,
        hand_type: HandType = "right",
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
        if num_hypotheses <= 0:
            raise ValueError(
                f"num_hypotheses must be positive, got {num_hypotheses}"
            )
        reader, index = _open_frame_access(
            data_dir=data_dir,
            mode="train",
            hand_type=hand_type,
            annotation_h5_path=annotation_h5_path,
            split_dir=split_dir,
            decimation=decimation,
        )
        super().__init__(
            reader,
            index,
            "train",
            resolution,
            bbox_expansion,
            hand_type,
            include_proximity_field=include_proximity_field,
            proximity_thresholds_m=proximity_thresholds_m,
        )

        self.flip_left_hand = flip_left_hand
        self.num_hypotheses = num_hypotheses
        self.frame_augment_pipeline = build_frame_pipeline(
            "train", resolution, bbox_expansion, augment_pipeline, self._LABEL
        )


class H2O3DEvalFrameDataset(H2O3DBaseFrameDataset):
    """Load and tensorize official-evaluation H2O3D frames.

    Evaluation frames publish only the per-hand root position and bounding
    box. The crop is determined by the official bounding-box corners while
    the sample itself carries root-level fields only; no MANO, full-joint, or
    hypothesis fields are synthesized. The transform pipeline performs
    deterministic crop and resize without stochastic augmentation.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        H2O3D root containing images and the default ``H5Annotation`` folder.
    hand_type : {"left", "right"}, default="right"
        Named hand exposed by every sample.
    resolution : int, default=256
        Square model-input resolution in pixels.
    decimation : int or None, default=None
        Optional temporal stride applied independently to every sequence-view
        clip.
    bbox_expansion : float, default=1.5
        Hand bounding-box expansion used during crop and resize.
    annotation_h5_path : str or pathlib.Path or None, default=None
        Exact packed GroundTruth file. ``None`` selects packed.
    split_dir : str or pathlib.Path or None, default=None
        Folder containing official ``train.txt`` and ``evaluation.txt`` files.
    include_proximity_field : bool, default=False
        Include zero-filled targets with false validity for root-only rows.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Complete-contact and no-contact distances in metres.
    """

    def __init__(
        self,
        data_dir: str | Path,
        hand_type: HandType = "right",
        resolution: int = 256,
        decimation: int | None = None,
        bbox_expansion: float = 1.5,
        annotation_h5_path: str | Path | None = None,
        split_dir: str | Path | None = None,
        *,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        reader, index = _open_frame_access(
            data_dir=data_dir,
            mode="evaluation",
            hand_type=hand_type,
            annotation_h5_path=annotation_h5_path,
            split_dir=split_dir,
            decimation=decimation,
        )
        super().__init__(
            reader,
            index,
            "evaluation",
            resolution,
            bbox_expansion,
            hand_type,
            include_proximity_field=include_proximity_field,
            proximity_thresholds_m=proximity_thresholds_m,
        )
        self.frame_transform_pipeline = SingleWarpAugmentPipeline(
            [
                SingleWarpSpatialOp(
                    target_size=(self.resolution, self.resolution),
                    bbox_expansion=self.bbox_expansion,
                    geometric_probability=0.0,
                )
            ]
        )

    def __getitem__(self, sample_idx: int) -> dict[str, Tensor]:
        """Return one official-evaluation root-level model sample."""
        frame_data = self.apply_transform_pipeline(self.fetch_frame_data(sample_idx))
        image = (
            torch.from_numpy(frame_data["img"])
            .permute(2, 0, 1)
            .to(dtype=torch.float32)
            / 255.0
        )
        sample = {
            "image": image,
            "is_right": torch.tensor(frame_data["is_right"], dtype=torch.bool),
            "hand_trans": torch.from_numpy(frame_data["joint3d"][0]).to(
                dtype=torch.float32
            ),
            "root_depth": torch.from_numpy(frame_data["joint3d"][0, 2:]).to(
                dtype=torch.float32
            ),
            "joint3d": torch.from_numpy(frame_data["joint3d"]).to(
                dtype=torch.float32
            ),
            "joint2d": torch.from_numpy(frame_data["joint2d"]).to(
                dtype=torch.float32
            ),
            "proj_K": torch.from_numpy(frame_data["proj_K"]).to(dtype=torch.float32),
            "image_size": torch.tensor(
                [self.resolution, self.resolution], dtype=torch.float32
            ),
        }
        sample.update(
            build_hand_and_joint_masks(
                sample,
                frame_data,
                sample["proj_K"],
                frame_data["joint_image_support"],
            )
        )
        sample.update(self._read_sample_interaction_proximity_targets(sample_idx))
        return sample

    def apply_transform_pipeline(
        self, frame_data: dict[str, Any], *, flip_left_hand: bool | None = None
    ) -> dict[str, Any]:
        """Apply the official-bbox crop and resize without changing 3D geometry.

        ``flip_left_hand`` is accepted for the shared interface; evaluation
        never mirrors.

        Side Effects
        ------------
        Mutates and returns ``frame_data``.
        """
        frame_state = SingleWarpAugmentState(
            image=frame_data["img"],
            pts2d=frame_data["crop_points2d"],
            cam_K=frame_data["camera_K"],
        )
        transformed = self.frame_transform_pipeline.run(frame_state)
        if transformed.pts2d is None or transformed.cam_K is None:
            raise ValueError(
                "H2O3D evaluation transform must preserve points and intrinsics"
            )
        if transformed.extras.get("geometric_transform") is not None:
            raise ValueError(
                "Geometric augmentation is not allowed for H2O3D evaluation"
            )

        source_support = uncropped_joint_image_support(
            frame_data, frame_data["img"].shape[:2]
        )
        frame_data["img"] = transformed.image
        frame_data["joint2d"] = transformed.pts2d[2:].copy()
        frame_data["proj_K"] = transformed.cam_K
        crop_support = joints_inside_image(
            frame_data["joint2d"], transformed.image.shape[:2]
        )
        frame_data["joint_image_support"] = source_support & crop_support
        frame_data["dataset_hand_usable"] = bool(crop_support.all())
        return frame_data


def _open_frame_access(
    *,
    data_dir: str | Path,
    mode: Literal["train", "evaluation"],
    hand_type: HandType,
    annotation_h5_path: str | Path | None,
    split_dir: str | Path | None,
    decimation: int | None = None,
) -> tuple[H2O3DGroundTruthReader, H2O3DDatasetIndex]:
    if decimation is not None and decimation <= 0:
        raise ValueError(f"decimation must be positive, got {decimation}")
    data_root = Path(data_dir)
    annotation_path = (
        Path(annotation_h5_path)
        if annotation_h5_path is not None
        else data_root / "H5Annotation" / "H2O3D_GroundTruth_packed.h5"
    )
    split_root = (
        Path(split_dir)
        if split_dir is not None
        else annotation_path.parent / "splits" / "official"
    )

    reader = open_h2o3d_ground_truth_reader(annotation_path, data_root)
    index = H2O3DDatasetIndex.from_split(
        annotation_path, split_root / f"{mode}.txt", split=mode
    )
    if decimation is not None and decimation > 1:
        selected = np.sort(
            np.concatenate(
                tuple(
                    group[::decimation]
                    for group in index.sequence_view_sample_indices
                )
            )
        )
        index = index.select(selected)
    return reader, index


def _assemble_frame_data(
    ground_truth: H2O3DGroundTruth,
    hand_type: HandType,
    image: NDArray[np.uint8] | None,
) -> dict[str, Any]:
    camera = ground_truth["camera"]
    if ground_truth["annotation_split"] == "train":
        hand = (
            ground_truth["hand_left"]
            if hand_type == "left"
            else ground_truth["hand_right"]
        )
        joint3d = hand["joint3d"].copy()
        joint2d = project_camera_points(joint3d, camera["intrinsics"])
        frame_data: dict[str, Any] = {
            "is_right": hand["is_right"],
            "joint3d": joint3d,
            "joint2d": joint2d,
            "camera_K": camera["intrinsics"].copy(),
            "camera_to_world": camera["camera_to_world"].copy(),
            "mano_rvc": hand["mano_pose"].reshape(MANO_POSE_DIM, 3).copy(),
            "mano_shape": hand["mano_shape"].copy(),
            "mano_trans": hand["mano_trans"].copy(),
            "pose_valid": hand["pose_valid"].copy(),
            "source_joint_annotation_valid": hand["joint_valid"].copy(),
            "source_hand_annotation_valid": complete_hand_annotation_valid(
                hand["joint_valid"], hand["pose_valid"]
            ),
        }
        if image is not None:
            frame_data["img"] = image
        return frame_data

    hand = (
        ground_truth["hand_left"]
        if hand_type == "left"
        else ground_truth["hand_right"]
    )
    joint3d = hand["joint3d"].copy()
    joint2d = project_camera_points(joint3d, camera["intrinsics"])
    frame_data = {
        "is_right": hand["is_right"],
        "joint3d": joint3d,
        "joint2d": joint2d,
        "camera_K": camera["intrinsics"].copy(),
        "camera_to_world": camera["camera_to_world"].copy(),
    }
    # The official bounding-box corners drive the crop; the projected root
    # keeps the crop anchored to the published root evidence.
    frame_data["crop_points2d"] = np.concatenate(
        (hand["bbox"].reshape(2, 2), joint2d.reshape(1, 2)), axis=0
    )
    if image is not None:
        frame_data["img"] = image
    return frame_data
