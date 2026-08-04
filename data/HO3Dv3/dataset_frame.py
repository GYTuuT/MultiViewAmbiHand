"""Provide model-ready HO3Dv3 frames from readers and index views."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset, get_worker_info

from common.training import (
    AugmentPipeline,
    AugmentState,
    ColorOp,
    CropResizeOp,
    GeometricOp,
    NoiseOp,
)
from common.training.dataprocessing.augmentation import AugmentOp
from common.utils import RotationCvt, inverse_perspective_projection

from .dataset_index import Ho3dv3DatasetIndex
from .dataset_reader_h5 import (
    MANO_POSE_DIM,
    Ho3dv3EvaluationGroundTruth,
    Ho3dv3GroundTruth,
    Ho3dv3GroundTruthReader,
    Ho3dv3TrainGroundTruth,
    open_ho3dv3_ground_truth_reader,
)
from .frame_ops import (
    compute_joint_validity,
    project_camera_points,
    sample_ambihand_hand_rvc,
    transform_object_vertices,
)

__all__ = [
    "Ho3dv3BaseFrameDataset",
    "Ho3dv3TrainFrameDataset",
    "Ho3dv3EvalFrameDataset",
]


class Ho3dv3BaseFrameDataset(Dataset[dict[str, torch.Tensor]], ABC):
    """Compose a global reader and a split-local HO3Dv3 index.

    Parameters
    ----------
    reader : Ho3dv3GroundTruthReader
        Global layout-independent GroundTruth reader.
    index : Ho3dv3DatasetIndex
        Split-local metadata view over the same HDF5.
    mode : {"train", "evaluation"}
        Owner required for every frame in ``index``.
    resolution : int
        Square model-input resolution in pixels.
    bbox_expansion : float
        Hand bounding-box expansion used during crop and resize.
    """

    def __init__(
        self,
        reader: Ho3dv3GroundTruthReader,
        index: Ho3dv3DatasetIndex,
        mode: Literal["train", "evaluation"],
        resolution: int,
        bbox_expansion: float,
    ) -> None:
        super().__init__()
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if reader.annotation_h5_path.resolve() != index.annotation_h5_path.resolve():
            raise ValueError("HO3Dv3 reader and index must reference the same HDF5")
        unexpected_owners = {
            owner for owner in index.annotation_splits if owner != mode
        }
        if unexpected_owners:
            raise ValueError(
                f"{mode!r} frame wrapper received owners "
                f"{sorted(unexpected_owners)!r}"
            )

        self.reader = reader
        self.index = index
        self.mode = mode
        self.resolution = resolution
        self.bbox_expansion = bbox_expansion

    def __len__(self) -> int:
        """Return the number of split-local samples."""
        return len(self.index)

    @abstractmethod
    def __getitem__(self, sample_idx: int) -> dict[str, torch.Tensor]:
        """Load and tensorize one split-local sample."""

    @abstractmethod
    def apply_transform_pipeline(self, frame_data: dict[str, Any]) -> dict[str, Any]:
        """Apply the owner-specific image and geometry transform pipeline."""

    def fetch_frame_data(
        self, sample_idx: int, get_img: bool = True, get_obj: bool = False
    ) -> dict[str, Any]:
        """Assemble one split-local frame before crop and augmentation.

        ``sample_idx`` is first mapped to a global ``annotation_idx``. Ground
        truth and RGB are then read independently; image-space joints and masks
        are derived by this wrapper. ``img`` and image-bound ``joint_valid`` are
        present only when ``get_img`` is true.
        """
        annotation_idx = self.index.annotation_index(sample_idx)
        ground_truth = self.reader.read_ground_truth(annotation_idx)
        image = self.reader.read_image(annotation_idx) if get_img else None
        frame_data = _assemble_frame_data(ground_truth, image)
        if get_obj:
            obj = ground_truth["obj"]
            ycb_model = self.reader.read_ycb_model(int(obj["ycb_ids"][0]))
            frame_data["obj_verts"] = transform_object_vertices(
                ycb_model["verts"], obj["transforms"][0]
            )
            frame_data["obj_faces"] = ycb_model["faces"].copy()
        return frame_data

    def sequence_frame_indices(
        self, max_frames_per_seq: int | None = None
    ) -> tuple[NDArray[np.int64], ...]:
        """Return split-local sequence-view groups in temporal order."""
        return self.index.sequence_sample_indices(max_frames_per_seq)


class Ho3dv3TrainFrameDataset(Ho3dv3BaseFrameDataset):
    """Load, augment, and tensorize official-train HO3Dv3 frames.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        HO3Dv3 root containing images and the default ``H5Annotation`` folder.
    mode : str, default="train"
        Must be ``"train"``.
    resolution : int, default=256
        Square model-input resolution in pixels.
    num_hypotheses : int, default=100
        Number of pose and repeated root-depth hypotheses.
    ambihand_mode : {"none", "visibility", "pose"}, default="none"
        AmbiHand data demand. ``"none"`` skips AmbiHand and repeats GT pose,
        ``"visibility"`` additionally returns joint visibility, and ``"pose"``
        also samples per-finger pose banks.
    hypothesis_seed : int or None, default=None
        Optional base seed for process- and worker-local AmbiHand sampling.
    decimation : int or None, default=None
        Optional flat stride applied to the official split view.
    annotation_h5_path : str or pathlib.Path or None, default=None
        Exact compact or packed GroundTruth file. ``None`` selects packed.
    split_dir : str or pathlib.Path or None, default=None
        Folder containing official ``train.txt`` and ``evaluation.txt`` files.
    """

    def __init__(
        self,
        data_dir: str | Path,
        mode: str = "train",
        resolution: int = 256,
        num_hypotheses: int = 100,
        bbox_expansion: float = 1.5,
        augment_pipeline: Sequence[str] = ("geometric", "color", "noise"),
        ambihand_mode: Literal["none", "visibility", "pose"] = "none",
        hypothesis_seed: int | None = None,
        decimation: int | None = None,
        annotation_h5_path: str | Path | None = None,
        split_dir: str | Path | None = None,
    ) -> None:
        if mode != "train":
            raise ValueError(f"mode must be 'train', got {mode!r}")
        if num_hypotheses <= 0:
            raise ValueError(
                f"num_hypotheses must be positive, got {num_hypotheses}"
            )
        if ambihand_mode not in {"none", "visibility", "pose"}:
            raise ValueError(
                "ambihand_mode must be 'none', 'visibility', or 'pose', "
                f"got {ambihand_mode!r}"
            )
        reader, index = _open_frame_access(
            data_dir=data_dir,
            mode="train",
            annotation_h5_path=annotation_h5_path,
            split_dir=split_dir,
            decimation=decimation,
        )
        super().__init__(reader, index, "train", resolution, bbox_expansion)

        self.num_hypotheses = num_hypotheses
        self.ambihand_mode = ambihand_mode
        self.hypothesis_seed = hypothesis_seed
        self._hypothesis_rng: np.random.Generator | None = None
        self._hypothesis_rng_owner: tuple[int, int] | None = None

        augment_ops: list[AugmentOp[Any]] = [
            CropResizeOp((self.resolution, self.resolution), self.bbox_expansion)
        ]
        for operation_name in augment_pipeline:
            if operation_name == "geometric":
                augment_ops.append(GeometricOp(probability=0.50))
            elif operation_name == "color":
                augment_ops.append(ColorOp(probability=0.50))
            elif operation_name == "noise":
                augment_ops.append(NoiseOp(probability=0.25))
            else:
                raise ValueError(
                    f"Unknown HO3Dv3 augmentation operation: {operation_name}"
                )
        self.frame_augment_pipeline = AugmentPipeline(augment_ops)

    def _get_hypothesis_rng(self) -> np.random.Generator:
        """Return the lazy random generator owned by the current worker."""
        worker_info = get_worker_info()
        if worker_info is None:
            seed = (
                self.hypothesis_seed
                if self.hypothesis_seed is not None
                else torch.initial_seed()
            )
        else:
            seed = (
                self.hypothesis_seed + worker_info.id
                if self.hypothesis_seed is not None
                else worker_info.seed
            )
        owner = (os.getpid(), int(seed))
        if self._hypothesis_rng is None or self._hypothesis_rng_owner != owner:
            self._hypothesis_rng = np.random.default_rng(seed)
            self._hypothesis_rng_owner = owner
        return self._hypothesis_rng

    def __getitem__(self, sample_idx: int) -> dict[str, torch.Tensor]:
        """Return one official-train model sample.

        ``joint_vis`` is present only when ``ambihand_mode`` is ``"visibility"``
        or ``"pose"``. Pose hypotheses repeat transformed GT unless the mode is
        ``"pose"``.
        """
        frame_data = self.fetch_frame_data(sample_idx)
        if self.ambihand_mode == "pose":
            frame_data["hand_multi_rvc"] = sample_ambihand_hand_rvc(
                frame_data["amb_finger_pose"],
                num_hypotheses=self.num_hypotheses,
                rng=self._get_hypothesis_rng(),
            )
        frame_data = self.apply_transform_pipeline(frame_data)

        mano_rmt = RotationCvt.rvc_2_rmt(
            torch.from_numpy(frame_data["mano_rvc"])
        ).to(dtype=torch.float32)
        if self.ambihand_mode != "pose":
            multi_rvc = np.repeat(
                frame_data["mano_rvc"][None], self.num_hypotheses, axis=0
            )
        else:
            multi_root_rvc = np.repeat(
                frame_data["mano_rvc"][None, :1], self.num_hypotheses, axis=0
            )
            multi_rvc = np.concatenate(
                (multi_root_rvc, frame_data["hand_multi_rvc"]), axis=1
            )
        multi_rmt = RotationCvt.rvc_2_rmt(torch.from_numpy(multi_rvc)).reshape(
            self.num_hypotheses, MANO_POSE_DIM, 3, 3
        )
        multi_depth = np.repeat(
            frame_data["joint3d"][None, 0, 2:], self.num_hypotheses, axis=0
        )

        image = (
            torch.from_numpy(frame_data["img"])
            .permute(2, 0, 1)
            .to(dtype=torch.float32)
            / 255.0
        )
        sample = {
            "image": image,
            "is_right": torch.tensor(frame_data["is_right"], dtype=torch.bool),
            "joint_valid": torch.from_numpy(frame_data["joint_valid"]).to(
                dtype=torch.bool
            ),
            "hand_valid": torch.tensor(True, dtype=torch.bool),
            "root_rmt": mano_rmt[:1],
            "hand_rmt": mano_rmt[1:],
            "multi_rmt": multi_rmt.to(dtype=torch.float32),
            "multi_depth": torch.from_numpy(multi_depth).to(dtype=torch.float32),
            "hand_shape": torch.from_numpy(frame_data["mano_shape"]).to(
                dtype=torch.float32
            ),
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
        if self.ambihand_mode != "none":
            sample["joint_vis"] = torch.from_numpy(frame_data["joint_vis"]).to(
                dtype=torch.bool
            )
        return sample

    def fetch_frame_data(
        self, sample_idx: int, get_img: bool = True, get_obj: bool = False
    ) -> dict[str, Any]:
        """Assemble native train data and attach only requested AmbiHand fields.

        Parameters
        ----------
        sample_idx : int
            Split-local sample index.
        get_img : bool, default=True
            Whether to read the source RGB image.
        get_obj : bool, default=False
            Whether to attach the transformed canonical object mesh.

        Returns
        -------
        dict[str, Any]
            Pre-transform frame data. ``joint_vis`` and ``amb_finger_pose`` are
            present according to ``ambihand_mode``. ``img`` and ``joint_valid``
            are present only when ``get_img`` is true.
        """
        frame_data = super().fetch_frame_data(sample_idx, get_img, get_obj)
        annotation_idx = self.index.annotation_index(sample_idx)
        if self.ambihand_mode != "none":
            frame_data["joint_vis"] = self.reader.read_joint_visibility(
                annotation_idx
            )
        if self.ambihand_mode == "pose":
            frame_data["amb_finger_pose"] = self.reader.read_amb_finger_pose(
                annotation_idx
            )
        return frame_data

    def apply_transform_pipeline(self, frame_data: dict[str, Any]) -> dict[str, Any]:
        """Apply train crop and augmentation while preserving projection geometry.

        Side Effects
        ------------
        Mutates and returns ``frame_data``.
        """
        frame_state = AugmentState(
            image=frame_data["img"],
            pts2d=frame_data["joint2d"],
            pts3d=frame_data["joint3d"],
            cam_K=frame_data["camera_K"],
            global_rotation=RotationCvt.rvc_2_rmt(frame_data["mano_rvc"][0]),
        )
        transformed = self.frame_augment_pipeline.run(frame_state)
        if transformed.pts2d is None or transformed.pts3d is None:
            raise ValueError("HO3Dv3 augmentation must preserve 2D and 3D joints")
        if transformed.cam_K is None or transformed.global_rotation is None:
            raise ValueError(
                "HO3Dv3 augmentation must preserve intrinsics and root rotation"
            )

        frame_data["img"] = transformed.image
        frame_data["joint2d"] = transformed.pts2d
        frame_data["joint3d"] = transformed.pts3d
        frame_data["proj_K"] = transformed.cam_K
        frame_data["mano_rvc"][0] = RotationCvt.rmt_2_rvc(
            transformed.global_rotation
        )

        if transformed.extras.get("geometric_transform") is not None:
            root_uv = frame_data["joint2d"][0].reshape(1, 1, 2)
            root_depth = frame_data["joint3d"][0, 2].reshape(1, 1, 1)
            intrinsics = frame_data["proj_K"].reshape(1, 3, 3)
            root_3d = inverse_perspective_projection(
                root_uv, root_depth, intrinsics
            ).reshape(1, 3)
            frame_data["joint3d"] = (
                frame_data["joint3d"] - frame_data["joint3d"][:1] + root_3d
            )

        frame_data["joint_valid"] = compute_joint_validity(
            frame_data["joint3d"], frame_data["joint2d"], frame_data["img"].shape[:2]
        )
        return frame_data


class Ho3dv3EvalFrameDataset(Ho3dv3BaseFrameDataset):
    """Load and tensorize official-evaluation HO3Dv3 frames.

    Evaluation frames contain joints and vertices but no MANO parameters or
    AmbiHand extension. The transform pipeline performs crop and resize only.
    """

    def __init__(
        self,
        data_dir: str | Path,
        mode: str = "evaluation",
        resolution: int = 256,
        bbox_expansion: float = 1.5,
        decimation: int | None = None,
        annotation_h5_path: str | Path | None = None,
        split_dir: str | Path | None = None,
    ) -> None:
        if mode != "evaluation":
            raise ValueError(f"mode must be 'evaluation', got {mode!r}")
        reader, index = _open_frame_access(
            data_dir=data_dir,
            mode="evaluation",
            annotation_h5_path=annotation_h5_path,
            split_dir=split_dir,
            decimation=decimation,
        )
        super().__init__(reader, index, "evaluation", resolution, bbox_expansion)
        self.frame_transform_pipeline = AugmentPipeline(
            [CropResizeOp((self.resolution, self.resolution), self.bbox_expansion)]
        )

    def __getitem__(self, sample_idx: int) -> dict[str, torch.Tensor]:
        """Return one official-evaluation model sample."""
        frame_data = self.apply_transform_pipeline(self.fetch_frame_data(sample_idx))
        image = (
            torch.from_numpy(frame_data["img"])
            .permute(2, 0, 1)
            .to(dtype=torch.float32)
            / 255.0
        )
        return {
            "image": image,
            "is_right": torch.tensor(frame_data["is_right"], dtype=torch.bool),
            "joint_valid": torch.from_numpy(frame_data["joint_valid"]).to(
                dtype=torch.bool
            ),
            "hand_valid": torch.tensor(True, dtype=torch.bool),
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
            "vert3d": torch.from_numpy(frame_data["vert3d"]).to(dtype=torch.float32),
            "proj_K": torch.from_numpy(frame_data["proj_K"]).to(dtype=torch.float32),
            "image_size": torch.tensor(
                [self.resolution, self.resolution], dtype=torch.float32
            ),
        }

    def apply_transform_pipeline(self, frame_data: dict[str, Any]) -> dict[str, Any]:
        """Apply evaluation crop and resize without changing 3D geometry.

        Side Effects
        ------------
        Mutates and returns ``frame_data``.
        """
        frame_state = AugmentState(
            image=frame_data["img"],
            pts2d=frame_data["joint2d"],
            cam_K=frame_data["camera_K"],
        )
        transformed = self.frame_transform_pipeline.run(frame_state)
        if transformed.pts2d is None or transformed.cam_K is None:
            raise ValueError(
                "HO3Dv3 evaluation transform must preserve joints and intrinsics"
            )
        if transformed.extras.get("geometric_transform") is not None:
            raise ValueError(
                "Geometric augmentation is not allowed for HO3Dv3 evaluation"
            )

        frame_data["img"] = transformed.image
        frame_data["joint2d"] = transformed.pts2d
        frame_data["proj_K"] = transformed.cam_K
        frame_data["joint_valid"] = compute_joint_validity(
            frame_data["joint3d"], frame_data["joint2d"], frame_data["img"].shape[:2]
        )
        return frame_data


def _open_frame_access(
    *,
    data_dir: str | Path,
    mode: Literal["train", "evaluation"],
    annotation_h5_path: str | Path | None,
    split_dir: str | Path | None,
    decimation: int | None,
) -> tuple[Ho3dv3GroundTruthReader, Ho3dv3DatasetIndex]:
    data_root = Path(data_dir)
    annotation_path = (
        Path(annotation_h5_path)
        if annotation_h5_path is not None
        else data_root / "H5Annotation" / "HO3Dv3_GroundTruth_packed.h5"
    )
    split_root = (
        Path(split_dir)
        if split_dir is not None
        else annotation_path.parent / "splits" / "official"
    )
    if decimation is not None and decimation <= 0:
        raise ValueError(f"decimation must be positive, got {decimation}")

    reader = open_ho3dv3_ground_truth_reader(annotation_path, data_root)
    index = Ho3dv3DatasetIndex.from_split(
        annotation_path, split_root / f"{mode}.txt", split=mode
    )
    if decimation is not None and decimation > 1:
        index = index.select(np.arange(0, len(index), decimation, dtype=np.int64))
    return reader, index


def _assemble_frame_data(
    ground_truth: Ho3dv3GroundTruth, image: NDArray[np.uint8] | None
) -> dict[str, Any]:
    if ground_truth["annotation_split"] == "train":
        return _assemble_train_frame_data(ground_truth, image)
    return _assemble_evaluation_frame_data(ground_truth, image)


def _assemble_train_frame_data(
    ground_truth: Ho3dv3TrainGroundTruth, image: NDArray[np.uint8] | None
) -> dict[str, Any]:
    hand = ground_truth["hand"]
    camera = ground_truth["camera"]
    joint3d = hand["joint3d"].copy()
    joint2d = project_camera_points(joint3d, camera["intrinsics"])
    frame_data: dict[str, Any] = {
        "is_right": hand["is_right"],
        "mano_rvc": hand["mano_pose"].reshape(MANO_POSE_DIM, 3).copy(),
        "mano_shape": hand["mano_shape"].copy(),
        "mano_trans": hand["mano_trans"].copy(),
        "joint3d": joint3d,
        "joint2d": joint2d,
        "camera_K": camera["intrinsics"].copy(),
        "camera_to_world": camera["camera_to_world"].copy(),
    }
    if image is not None:
        frame_data["img"] = image
        frame_data["joint_valid"] = compute_joint_validity(
            joint3d, joint2d, image.shape[:2]
        )
    return frame_data


def _assemble_evaluation_frame_data(
    ground_truth: Ho3dv3EvaluationGroundTruth, image: NDArray[np.uint8] | None
) -> dict[str, Any]:
    hand = ground_truth["hand"]
    camera = ground_truth["camera"]
    joint3d = hand["joint3d"].copy()
    joint2d = project_camera_points(joint3d, camera["intrinsics"])
    frame_data: dict[str, Any] = {
        "is_right": hand["is_right"],
        "joint3d": joint3d,
        "joint2d": joint2d,
        "vert3d": hand["vert3d"].copy(),
        "camera_K": camera["intrinsics"].copy(),
        "camera_to_world": camera["camera_to_world"].copy(),
    }
    if image is not None:
        frame_data["img"] = image
        frame_data["joint_valid"] = compute_joint_validity(
            joint3d, joint2d, image.shape[:2]
        )
    return frame_data
