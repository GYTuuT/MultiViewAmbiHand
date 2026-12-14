"""Share the per-frame model-sample flow across single-hand frame datasets.

Single-hand frame datasets follow one template: fetch native frame data,
optionally sample AmbiHand pose hypotheses, run the single-warp crop and
augmentation pipeline (mirroring left hands when configured), and tensorize
the standard frame schema. This module owns that template so each
``data/<Dataset>/dataset_frame.py`` only owns what genuinely differs:
construction (reader, split-local index view, hand and protocol selection)
and native frame assembly.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, TypedDict, cast

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset, get_worker_info

from common.training import (
    SingleWarpAugmentOp,
    SingleWarpAugmentPipeline,
    SingleWarpAugmentState,
    SingleWarpColorOp,
    SingleWarpIlluminationOp,
    SingleWarpJpegOp,
    SingleWarpNoiseOp,
    SingleWarpSpatialOp,
)
from common.utils.geometry import RotationCvt

from .interaction_proximity import InteractionProximityReader
from .joint_supervision import (
    build_hand_and_joint_masks,
    joints_inside_image,
    uncropped_joint_image_support,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from .index import _DatasetIndexBase

__all__: list[str] = []


class _CroppedHand(TypedDict):
    """Aligned crop pixels, camera-space metre joints and MANO parameter-order poses."""

    img: NDArray[np.uint8]
    joint2d: NDArray[np.float32]
    joint3d: NDArray[np.float32]
    proj_K: NDArray[np.float32]
    mano_rvc: NDArray[np.float32]
    hand_multi_rvc: NDArray[np.float32] | None
    is_right: bool
    joint_image_support: NDArray[np.bool_]


class _FrameDatasetBase[IndexT: _DatasetIndexBase](Dataset[dict[str, Tensor]]):
    """Build standard single-hand samples from dataset-specific pre-warp observations.

    Each source owns local row addressing, image preparation and native annotations.
    Its training sample carries the crop geometry and the MANO side used for decoding.
    Sources using corrected left shapedirs mark mirrored hands as right. Other
    sources keep their native side even when they mirror the image and targets.
    """

    _LABEL: ClassVar[str]
    _FLIP_MARKS_RIGHT: ClassVar[bool] = False

    reader: Any
    index: IndexT
    resolution: int
    num_hypotheses: int
    flip_left_hand: bool
    frame_augment_pipeline: SingleWarpAugmentPipeline
    hypothesis_seed: int | None
    _hypothesis_rng: np.random.Generator | None
    _hypothesis_rng_owner: tuple[int, int] | None
    interaction_proximity_reader: InteractionProximityReader | None = None
    _interaction_proximity_hand_slot: str

    def _configure_interaction_proximity(
        self,
        include_proximity_field: bool,
        proximity_thresholds_m: tuple[float, float],
        annotation_path: Path,
        proximity_file_name: str,
        hand_slot: str = "hand",
        *,
        source_frame_names: tuple[str, ...] | None = None,
    ) -> None:
        if include_proximity_field:
            self.interaction_proximity_reader = InteractionProximityReader(
                annotation_path.with_name(proximity_file_name),
                annotation_path,
                proximity_thresholds_m,
                source_frame_names=source_frame_names,
            )
            self._interaction_proximity_hand_slot = hand_slot

    def _interaction_proximity_identity(
        self, sample_idx: int
    ) -> tuple[int | str, str]:
        """Resolve a local sample to an image and hand slot in the proximity source."""
        return self.index.annotation_index(
            sample_idx
        ), self._interaction_proximity_hand_slot

    def _read_sample_interaction_proximity_targets(
        self, sample_idx: int
    ) -> dict[str, Tensor]:
        """Read normalized targets for a model sample's original image and hand."""
        if self.interaction_proximity_reader is None:
            return {}
        return self.read_interaction_proximity_targets(
            *self._interaction_proximity_identity(sample_idx)
        )

    def read_interaction_proximity_targets(
        self, annotation_idx: int | str, hand_slot: str | None = None
    ) -> dict[str, Tensor]:
        """Read a row or full native image key in the proximity source."""
        if self.interaction_proximity_reader is None:
            return {}
        if hand_slot is None:
            hand_slot = self._interaction_proximity_hand_slot
        return self.interaction_proximity_reader.read_interaction_proximity_field(
            annotation_idx, hand_slot
        )

    def __len__(self) -> int:
        """Return the number of split-local samples."""
        return len(self.index)

    def sequence_frame_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return split-local rows grouped by sequence and camera view."""
        return self.index.sequence_view_sample_indices

    def __getitem__(self, sample_idx: int) -> dict[str, Tensor]:
        """Return one transformed sample with final supervision masks."""
        source = self.fetch_frame_data(sample_idx)
        finger_hypotheses = self._sample_finger_pose_hypotheses(source)
        cropped = self.crop_and_augment_hand(source, finger_hypotheses)
        sample = assemble_single_hand_sample(
            source, cropped, self.resolution, self.num_hypotheses
        )
        sample.update(self._read_sample_interaction_proximity_targets(sample_idx))
        return sample

    def fetch_frame_data(self, sample_idx: int) -> dict[str, Any]:
        """Read one local hand observation in the input canvas of the shared warp."""
        raise NotImplementedError

    def _sample_finger_pose_hypotheses(
        self, source: dict[str, Any]
    ) -> NDArray[np.float32] | None:
        """Return sampled MANO finger rotation vectors when the source supplies a pose bank."""
        return None

    def _crop_points_and_joint_slice(
        self, source: dict[str, Any]
    ) -> tuple[NDArray[np.float32], slice]:
        """Identify crop-defining pixels and the supervised joints within them."""
        return source["joint2d"], slice(None)

    def crop_and_augment_hand(
        self,
        source: dict[str, Any],
        finger_hypotheses: NDArray[np.float32] | None = None,
        *,
        flip_left_hand: bool | None = None,
        rng: np.random.Generator | None = None,
    ) -> _CroppedHand:
        """Warp a single training hand and return its crop geometry.

        Earlier sensor-domain support and warp-input support constrain the final
        crop. Optional mirroring applies to the whole MANO pose and sampled
        fingers. Source observations and caller-supplied candidates retain their
        pre-warp coordinates. A supplied generator controls warp sampling.
        """
        source_support = uncropped_joint_image_support(
            source, source["img"].shape[:2]
        )
        crop_points, joint_slice = self._crop_points_and_joint_slice(source)
        state = SingleWarpAugmentState(
            image=source["img"],
            pts2d=crop_points,
            pts3d=source["joint3d"],
            cam_K=source["camera_K"],
            global_rotation=RotationCvt.rvc_2_rmt(source["mano_rvc"][0]),
            rng=np.random.default_rng() if rng is None else rng,
        )
        warped = self.frame_augment_pipeline.run(state)
        if warped.pts2d is None or warped.pts3d is None:
            raise ValueError(
                f"{self._LABEL} augmentation must preserve 2D and 3D joints"
            )
        if warped.cam_K is None or warped.global_rotation is None:
            raise ValueError(
                f"{self._LABEL} augmentation must preserve intrinsics and root rotation"
            )

        image = warped.image
        joint2d = warped.pts2d[joint_slice]
        joint3d = warped.pts3d
        crop_K = warped.cam_K
        pose = source["mano_rvc"].copy()
        pose[0] = RotationCvt.rmt_2_rvc(warped.global_rotation)
        is_right = source["is_right"]
        flip = self.flip_left_hand if flip_left_hand is None else flip_left_hand
        if flip and not is_right:
            image = cast(NDArray[np.uint8], cv2.flip(image, 1))
            width = image.shape[1]
            joint2d = joint2d.copy()
            joint2d[:, 0] = width - 1 - joint2d[:, 0]
            joint3d = joint3d.copy()
            joint3d[:, 0] *= -1
            crop_K = crop_K.copy()
            crop_K[0, 2] = width - 1 - crop_K[0, 2]
            pose[..., 1:] *= -1
            if finger_hypotheses is not None:
                finger_hypotheses = finger_hypotheses.copy()
                finger_hypotheses[..., 1:] *= -1
            is_right = self._FLIP_MARKS_RIGHT
        return {
            "img": image,
            "joint2d": joint2d,
            "joint3d": joint3d,
            "proj_K": crop_K,
            "mano_rvc": pose,
            "hand_multi_rvc": finger_hypotheses,
            "is_right": is_right,
            "joint_image_support": source_support
            & joints_inside_image(joint2d, image.shape[:2]),
        }

    def _get_hypothesis_rng(self) -> np.random.Generator:
        """Return the lazy AmbiHand generator owned by this worker process."""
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
        owner = os.getpid(), int(seed)
        if self._hypothesis_rng is None or self._hypothesis_rng_owner != owner:
            self._hypothesis_rng = np.random.default_rng(seed)
            self._hypothesis_rng_owner = owner
        return self._hypothesis_rng


def assemble_single_hand_sample(
    source: Mapping[str, Any],
    cropped: _CroppedHand,
    resolution: int,
    num_hypotheses: int,
) -> dict[str, Tensor]:
    """Return the standard model sample for one frame.

    ``joint_vis`` joins the schema when the dataset fetched it (AmbiHand
    visibility or pose mode).
    """
    image = (
        torch.from_numpy(cropped["img"]).permute(2, 0, 1).to(dtype=torch.float32)
        / 255.0
    )
    proj_K = torch.from_numpy(cropped["proj_K"]).to(dtype=torch.float32)
    sample = {
        "image": image,
        "proj_K": proj_K,
        **assemble_hand_targets(source, cropped, num_hypotheses, proj_K),
    }
    sample["image_size"] = torch.tensor(
        [resolution, resolution], dtype=torch.float32
    )
    if "joint_vis" in source:
        sample["joint_vis"] = torch.from_numpy(source["joint_vis"]).to(
            dtype=torch.bool
        )
    return sample


def assemble_hand_targets(
    source: Mapping[str, Any],
    cropped: Mapping[str, Any],
    num_hypotheses: int,
    proj_K: Tensor,
) -> dict[str, Tensor]:
    """Assemble one hand from crop geometry and source evidence, also used for each interacting hand."""
    mano_rmt = RotationCvt.rvc_2_rmt(torch.from_numpy(cropped["mano_rvc"])).to(
        dtype=torch.float32
    )
    if (finger_hypotheses := cropped.get("hand_multi_rvc")) is not None:
        multi_root_rvc = np.repeat(
            cropped["mano_rvc"][None, :1], num_hypotheses, axis=0
        )
        multi_rvc = np.concatenate((multi_root_rvc, finger_hypotheses), axis=1)
    else:
        multi_rvc = np.repeat(cropped["mano_rvc"][None], num_hypotheses, axis=0)
    multi_rmt = RotationCvt.rvc_2_rmt(torch.from_numpy(multi_rvc)).reshape(
        num_hypotheses, -1, 3, 3
    )
    multi_depth = np.repeat(cropped["joint3d"][None, 0, 2:], num_hypotheses, axis=0)
    sample = {
        "is_right": torch.tensor(cropped["is_right"], dtype=torch.bool),
        "root_rmt": mano_rmt[:1],
        "hand_rmt": mano_rmt[1:],
        "multi_rmt": multi_rmt.to(dtype=torch.float32),
        "multi_depth": torch.from_numpy(multi_depth).to(dtype=torch.float32),
        "hand_shape": torch.from_numpy(source["mano_shape"]).to(dtype=torch.float32),
        "hand_trans": torch.from_numpy(cropped["joint3d"][0]).to(
            dtype=torch.float32
        ),
        "root_depth": torch.from_numpy(cropped["joint3d"][0, 2:]).to(
            dtype=torch.float32
        ),
        "joint3d": torch.from_numpy(cropped["joint3d"]).to(dtype=torch.float32),
        "joint2d": torch.from_numpy(cropped["joint2d"]).to(dtype=torch.float32),
    }
    sample.update(
        build_hand_and_joint_masks(
            sample, source, proj_K, cropped["joint_image_support"]
        )
    )
    return sample


def validate_frame_settings(
    mode: str, resolution: int, num_hypotheses: int, decimation: int | None
) -> None:
    """Raise when a standard frame-dataset setting is unsupported."""
    if mode not in {"train", "val", "test"}:
        raise ValueError(f"mode must be train, val, or test, got {mode!r}")
    if resolution <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")
    if num_hypotheses <= 0:
        raise ValueError(f"num_hypotheses must be positive, got {num_hypotheses}")
    if decimation is not None and decimation <= 0:
        raise ValueError(f"decimation must be positive, got {decimation}")


def build_frame_pipeline(
    mode: str,
    resolution: int,
    bbox_expansion: float,
    augment_pipeline: Sequence[str],
    label: str,
) -> SingleWarpAugmentPipeline:
    """Build the standard single-warp crop/augmentation pipeline."""
    operation_names = augment_pipeline if mode == "train" else ()
    geometric_probability = 0.0
    for operation_name in operation_names:
        if operation_name == "geometric":
            geometric_probability = 0.5
        elif operation_name not in {"jpeg", "illumination", "color", "noise"}:
            raise ValueError(
                f"Unknown {label} augmentation operation: {operation_name}"
            )
    operations: list[SingleWarpAugmentOp[Any]] = [
        SingleWarpSpatialOp(
            target_size=(resolution, resolution),
            bbox_expansion=bbox_expansion,
            geometric_probability=geometric_probability,
        )
    ]
    for operation_name in operation_names:
        if operation_name == "jpeg":
            operations.append(SingleWarpJpegOp(probability=0.10))
        elif operation_name == "illumination":
            operations.append(SingleWarpIlluminationOp())
        elif operation_name == "color":
            operations.append(SingleWarpColorOp(probability=0.5))
        elif operation_name == "noise":
            operations.append(SingleWarpNoiseOp(probability=0.25))
    return SingleWarpAugmentPipeline(operations)
