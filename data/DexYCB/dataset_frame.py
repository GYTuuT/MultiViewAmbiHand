"""Provide model-ready DexYCB frames from a reader and an index view."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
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

from .dataset_index import DexycbDatasetIndex
from .dataset_reader_h5 import (
    MANO_POSE_DIM,
    DexycbGroundTruth,
    DexycbGroundTruthReader,
    open_dexycb_ground_truth_reader,
)
from .frame_ops import compute_joint_validity, sample_ambihand_hand_rvc

__all__ = ["DexycbFrameDataset"]


class DexycbFrameDataset(Dataset[dict[str, torch.Tensor]]):
    """Load, augment, and tensorize one split-local DexYCB frame.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        DexYCB root containing RGB images and the default ``H5Annotation`` folder.
    mode : str
        External split name: ``"train"``, ``"val"``, or ``"test"``.
    resolution : int, default=256
        Square model-input resolution in pixels.
    flip_left_hand : bool, default=True
        Mirror left-hand samples into the model's right-hand coordinate convention.
    num_hypotheses : int, default=100
        Number of pose and repeated root-depth targets.
    ambihand_mode : {"none", "visibility", "pose"}, default="none"
        AmbiHand data demand. ``"none"`` skips AmbiHand and repeats GT pose,
        ``"visibility"`` additionally returns joint visibility, and ``"pose"``
        also samples per-finger pose banks.
    hypothesis_seed : int or None, default=None
        Optional base seed for worker-local AmbiHand sampling.
    decimation : int | None, default=None
        Optional flat stride applied to the split-local index view.
    bbox_expansion : float, default=1.5
        Bounding-box expansion used by crop and resize.
    augment_pipeline : collections.abc.Sequence[str], default=(...)
        Training-only stochastic operations after crop and resize.
    annotation_h5_path : str or pathlib.Path or None, default=None
        Exact compact or packed GroundTruth HDF5. ``None`` selects the packed file.
    split_dir : str or pathlib.Path or None, default=None
        External split-list folder. ``None`` selects ``H5Annotation/splits``.

    Attributes
    ----------
    reader : DexycbGroundTruthReader
        Global GroundTruth and image reader.
    index : DexycbDatasetIndex
        Split-local metadata view mapping samples to global annotation rows.
    """

    def __init__(
        self,
        data_dir: str | Path,
        mode: str,
        resolution: int = 256,
        flip_left_hand: bool = True,
        num_hypotheses: int = 100,
        ambihand_mode: Literal["none", "visibility", "pose"] = "none",
        hypothesis_seed: int | None = None,
        decimation: int | None = None,
        bbox_expansion: float = 1.5,
        augment_pipeline: Sequence[str] = ("geometric", "color", "noise"),
        annotation_h5_path: str | Path | None = None,
        split_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        if mode not in {"train", "val", "test"}:
            raise ValueError(f"mode must be train, val, or test, got {mode!r}")
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if num_hypotheses <= 0:
            raise ValueError(
                f"num_hypotheses must be positive, got {num_hypotheses}"
            )
        if ambihand_mode not in {"none", "visibility", "pose"}:
            raise ValueError(
                "ambihand_mode must be 'none', 'visibility', or 'pose', "
                f"got {ambihand_mode!r}"
            )
        if decimation is not None and decimation <= 0:
            raise ValueError(f"decimation must be positive, got {decimation}")

        self.data_dir = Path(data_dir)
        annotation_path = (
            Path(annotation_h5_path)
            if annotation_h5_path is not None
            else self.data_dir / "H5Annotation" / "DexYCB_GroundTruth_packed.h5"
        )
        split_root = (
            Path(split_dir)
            if split_dir is not None
            else annotation_path.parent / "splits"
        )

        self.reader: DexycbGroundTruthReader = open_dexycb_ground_truth_reader(
            annotation_h5_path=annotation_path, dataset_root=self.data_dir
        )
        dataset_index = DexycbDatasetIndex.from_split(
            annotation_path, split_root / f"{mode}.txt", split=mode
        )
        if decimation is not None and decimation > 1:
            dataset_index = dataset_index.select(
                np.arange(0, len(dataset_index), decimation, dtype=np.int64)
            )
        self.index = dataset_index

        self.mode = mode
        self.resolution = resolution
        self.flip_left_hand = flip_left_hand
        self.num_hypotheses = num_hypotheses
        self.ambihand_mode = ambihand_mode
        self.hypothesis_seed = hypothesis_seed
        self._hypothesis_rng: np.random.Generator | None = None
        self._hypothesis_rng_owner: tuple[int, int] | None = None
        self.bbox_expansion = bbox_expansion

        augment_ops: list[AugmentOp[Any]] = [
            CropResizeOp((self.resolution, self.resolution), self.bbox_expansion)
        ]
        enabled_augmentations = augment_pipeline if mode == "train" else ()
        for operation_name in enabled_augmentations:
            if operation_name == "geometric":
                augment_ops.append(GeometricOp(probability=0.50))
            elif operation_name == "color":
                augment_ops.append(ColorOp(probability=0.50))
            elif operation_name == "noise":
                augment_ops.append(NoiseOp(probability=0.25))
            else:
                raise ValueError(
                    f"Unknown DexYCB augmentation operation: {operation_name}"
                )
        self.frame_augment_pipeline = AugmentPipeline(augment_ops)

    def __len__(self) -> int:
        """Return the number of split-local samples."""
        return len(self.index)

    def _get_hypothesis_rng(self) -> np.random.Generator:
        """Return the lazy random generator owned by the current worker process."""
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
        """Load and transform one split-local model sample.

        Returns
        -------
        dict[str, torch.Tensor]
            RGB image ``(3, H, W)``, MANO rotation matrices, camera-space joints,
            output-image joints, projection matrix, and validity masks.
            ``joint_vis`` is present only when ``ambihand_mode`` is
            ``"visibility"`` or ``"pose"``.
        """
        frame_data = self.fetch_frame_data(sample_idx)
        if self.ambihand_mode == "pose":
            frame_data["hand_multi_rvc"] = sample_ambihand_hand_rvc(
                frame_data["amb_finger_pose"],
                num_hypotheses=self.num_hypotheses,
                rng=self._get_hypothesis_rng(),
            )
        frame_data = self.apply_transform_pipeline(
            frame_data, flip_left_hand=self.flip_left_hand
        )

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

    def fetch_frame_data(self, sample_idx: int) -> dict[str, Any]:
        """Assemble one split-local frame before crop and augmentation.

        The method maps ``sample_idx`` to a global ``annotation_idx``, reads GT and
        RGB independently, and derives source-image joint validity.
        """
        annotation_idx = self.index.annotation_index(sample_idx)
        ground_truth = self.reader.read_ground_truth(annotation_idx)
        image = self.reader.read_image(annotation_idx)
        frame_data = _assemble_frame_data(ground_truth, image)
        if self.ambihand_mode != "none":
            frame_data["joint_vis"] = self.reader.read_joint_visibility(
                annotation_idx
            )
        if self.ambihand_mode == "pose":
            frame_data["amb_finger_pose"] = self.reader.read_amb_finger_pose(
                annotation_idx
            )
        return frame_data

    def apply_transform_pipeline(
        self, frame_data: dict[str, Any], flip_left_hand: bool = False
    ) -> dict[str, Any]:
        """Apply crop, augmentation, and an optional left-hand mirror.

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
            raise ValueError("DexYCB augmentation must preserve 2D and 3D joints")
        if transformed.cam_K is None or transformed.global_rotation is None:
            raise ValueError(
                "DexYCB augmentation must preserve intrinsics and root rotation"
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

        if flip_left_hand and not frame_data["is_right"]:
            image_width = frame_data["img"].shape[1]
            frame_data["img"] = cv2.flip(frame_data["img"], 1)
            frame_data["joint2d"][:, 0] = (
                image_width - 1 - frame_data["joint2d"][:, 0]
            )
            frame_data["joint3d"][:, 0] = -frame_data["joint3d"][:, 0]
            frame_data["mano_rvc"][..., 1:] *= -1
            if "hand_multi_rvc" in frame_data:
                frame_data["hand_multi_rvc"][..., 1:] *= -1
            frame_data["proj_K"][0, 2] = image_width - 1 - frame_data["proj_K"][0, 2]

        frame_data["joint_valid"] = compute_joint_validity(
            frame_data["joint3d"], frame_data["joint2d"], frame_data["img"].shape[:2]
        )
        return frame_data

    def sequence_frame_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return split-local sample indices grouped by sequence and camera view."""
        return self.index.sequence_view_sample_indices


def _assemble_frame_data(
    ground_truth: DexycbGroundTruth, image: NDArray[np.uint8]
) -> dict[str, Any]:
    hand = ground_truth["hand"]
    camera = ground_truth["camera"]
    joint3d = hand["joint3d"].copy()
    joint2d = hand["joint2d"].copy()
    return {
        "img": image,
        "is_right": hand["is_right"],
        "mano_rvc": hand["mano_pose"].reshape(MANO_POSE_DIM, 3).copy(),
        "mano_shape": hand["mano_shape"].copy(),
        "mano_trans": hand["mano_trans"].copy(),
        "joint3d": joint3d,
        "joint2d": joint2d,
        "joint_valid": compute_joint_validity(joint3d, joint2d, image.shape[:2]),
        "camera_K": camera["intrinsics"].copy(),
        "camera_to_world": camera["camera_to_world"].copy(),
        "hand_valid": True,
    }
