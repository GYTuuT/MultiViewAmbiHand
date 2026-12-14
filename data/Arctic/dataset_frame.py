"""Provide model-ready ARCTIC frames from a global reader and local index."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from .._base.frame import _FrameDatasetBase, build_frame_pipeline
from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .dataset_index import ArcticDatasetIndex
from .dataset_reader_h5 import (
    MANO_POSE_DIM,
    ArcticGroundTruth,
    ArcticGroundTruthReader,
    HandType,
    open_arctic_ground_truth_reader,
)
from .frame_ops import (
    sample_ambihand_hand_rvc,
    transform_articulated_object_vertices,
)

__all__ = ["ArcticFrameDataset"]


class ArcticFrameDataset(_FrameDatasetBase[ArcticDatasetIndex]):
    """Load, transform, and tensorize one named hand from each ARCTIC frame.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        ARCTIC root containing cropped RGB and the default ``H5Annotation``.
    protocol : {"p1", "p2", "all"}, default="p2"
        External-camera multiview, egocentric protocol, or both.
    mode : {"train", "val"}, default="train"
        External split name.
    resolution : int, default=256
        Square model-input resolution in pixels.
    hand_type : {"left", "right"}, default="right"
        Intrinsic named hand selected from every single-subject image leaf.
    flip_left_hand : bool, default=False
        Mirror left-hand samples into a right-hand image convention.
    num_hypotheses : int, default=100
        Number of pose and root-depth hypotheses.
    ambihand_mode : {"none", "visibility", "pose"}, default="none"
        ``none`` skips AmbiHand, ``visibility`` reads jvis, and ``pose`` also
        samples the five source pose banks.
    hypothesis_seed : int or None, default=None
        Optional base seed for worker-owned AmbiHand sampling.
    decimation : int or None, default=None
        Physical-time stride. P1 and all keep every view of selected times.
    bbox_expansion : float, default=1.5
        Bounding-box expansion for crop and resize.
    augment_pipeline : collections.abc.Sequence[str]
        Training-only stochastic operations after crop and resize.
    annotation_h5_path : str or pathlib.Path or None, default=None
        Exact packed GroundTruth path. ``None`` selects packed.
    split_dir : str or pathlib.Path or None, default=None
        Folder containing ``p1`` and ``p2`` split subdirectories.
    include_proximity_field : bool, default=False
        Add normalized contact targets for the selected native hand.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Complete-contact and no-contact distances in metres.

    Attributes
    ----------
    reader : ArcticGroundTruthReader
        Global native GroundTruth and cropped-RGB reader.
    index : ArcticDatasetIndex
        Split-local image-leaf view mapping to global annotation rows.

    Notes
    -----
    Native 3D data is in metres in the OpenCV camera frame. MANO uses repository
    natural joint order. Random hypothesis assembly occurs only in ``pose`` mode.
    """

    _LABEL: ClassVar[str] = "ARCTIC"

    reader: ArcticGroundTruthReader

    def __init__(
        self,
        data_dir: str | Path,
        protocol: Literal["p1", "p2", "all"] = "p2",
        mode: Literal["train", "val"] = "train",
        resolution: int = 256,
        hand_type: HandType = "right",
        flip_left_hand: bool = False,
        num_hypotheses: int = 100,
        ambihand_mode: Literal["none", "visibility", "pose"] = "none",
        hypothesis_seed: int | None = None,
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
        if protocol not in {"p1", "p2", "all"}:
            raise ValueError(f"protocol must be p1, p2, or all, got {protocol!r}")
        if mode not in {"train", "val"}:
            raise ValueError(f"mode must be train or val, got {mode!r}")
        if hand_type not in {"left", "right"}:
            raise ValueError(f"hand_type must be left or right, got {hand_type!r}")
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if num_hypotheses <= 0:
            raise ValueError(
                f"num_hypotheses must be positive, got {num_hypotheses}"
            )
        if ambihand_mode not in {"none", "visibility", "pose"}:
            raise ValueError(
                "ambihand_mode must be none, visibility, or pose, got "
                f"{ambihand_mode!r}"
            )
        if decimation is not None and decimation <= 0:
            raise ValueError(f"decimation must be positive, got {decimation}")

        self.data_dir = Path(data_dir)
        annotation_path = (
            Path(annotation_h5_path)
            if annotation_h5_path is not None
            else self.data_dir / "H5Annotation" / "Arctic_GroundTruth_packed.h5"
        )
        split_root = (
            Path(split_dir)
            if split_dir is not None
            else annotation_path.parent / "splits"
        )
        self.reader = open_arctic_ground_truth_reader(annotation_path, self.data_dir)
        self._configure_interaction_proximity(
            include_proximity_field,
            proximity_thresholds_m,
            annotation_path,
            "Arctic_ProximityField.h5",
            f"hand_{hand_type}",
        )
        if protocol == "all":
            dataset_index = ArcticDatasetIndex.concat(
                [
                    ArcticDatasetIndex.from_split(
                        annotation_path,
                        split_root / "p1" / f"{mode}.txt",
                        protocol="p1",
                        split=mode,
                    ),
                    ArcticDatasetIndex.from_split(
                        annotation_path,
                        split_root / "p2" / f"{mode}.txt",
                        protocol="p2",
                        split=mode,
                    ),
                ]
            )
        else:
            dataset_index = ArcticDatasetIndex.from_split(
                annotation_path,
                split_root / protocol / f"{mode}.txt",
                protocol=protocol,
                split=mode,
            )
        if decimation is not None:
            dataset_index = dataset_index.decimate(decimation)
        self.index = dataset_index

        self.protocol = protocol
        self.mode = mode
        self.resolution = resolution
        self.hand_type: HandType = hand_type
        self.flip_left_hand = flip_left_hand
        self.num_hypotheses = num_hypotheses
        self.ambihand_mode = ambihand_mode
        self.hypothesis_seed = hypothesis_seed
        self._hypothesis_rng: np.random.Generator | None = None
        self._hypothesis_rng_owner: tuple[int, int] | None = None
        self.bbox_expansion = bbox_expansion
        self.frame_augment_pipeline = build_frame_pipeline(
            mode, resolution, bbox_expansion, augment_pipeline, self._LABEL
        )

    def fetch_frame_data(
        self, sample_idx: int, get_img: bool = True, get_obj: bool = False
    ) -> dict[str, Any]:
        """Assemble one named-hand frame before crop and augmentation.

        ``sample_idx`` is first mapped to a global ``annotation_idx``. Native
        camera, both named hands, and object pose are one deterministic read;
        AmbiHand and canonical object mesh are loaded only when requested.
        """
        annotation_idx = self.index.annotation_index(sample_idx)
        ground_truth = self.reader.read_ground_truth(annotation_idx)
        image = self.reader.read_image(annotation_idx) if get_img else None
        frame_data = _assemble_frame_data(
            ground_truth,
            self.hand_type,
            self.reader.read_hand_validity(annotation_idx, self.hand_type),
            image,
        )
        frame_data["source_image_joint_support"] = (
            self.reader.read_source_joint_support(
                annotation_idx, frame_data["joint3d"]
            )
        )
        if self.ambihand_mode != "none":
            frame_data["joint_vis"] = self.reader.read_joint_visibility(
                annotation_idx, self.hand_type
            )
        if self.ambihand_mode == "pose":
            frame_data["amb_finger_pose"] = self.reader.read_amb_finger_pose(
                annotation_idx, self.hand_type
            )
        if get_obj:
            obj = ground_truth["obj"]
            model = self.reader.read_object_model(obj["object_id"])
            frame_data["object_index"] = obj["object_index"]
            frame_data["object_id"] = obj["object_id"]
            frame_data["obj_transforms"] = obj["transforms"].copy()
            frame_data["obj_verts"] = transform_articulated_object_vertices(
                model["verts"], model["is_top"], obj["transforms"]
            )
            frame_data["obj_faces"] = model["faces"].copy()
        return frame_data

    def _sample_finger_pose_hypotheses(
        self, source: dict[str, Any]
    ) -> NDArray[np.float32] | None:
        if self.ambihand_mode == "pose":
            return sample_ambihand_hand_rvc(
                source["amb_finger_pose"],
                num_hypotheses=self.num_hypotheses,
                rng=self._get_hypothesis_rng(),
            )
        return None


def _assemble_frame_data(
    ground_truth: ArcticGroundTruth,
    hand_type: HandType,
    hand_valid: np.bool_,
    image: NDArray[np.uint8] | None,
) -> dict[str, Any]:
    hand = (
        ground_truth["hand_left"]
        if hand_type == "left"
        else ground_truth["hand_right"]
    )
    camera = ground_truth["camera"]
    joint3d = hand["joint3d"].copy()
    joint2d = hand["joint2d"].copy()
    frame_data: dict[str, Any] = {
        "is_right": hand["is_right"],
        "mano_rvc": hand["mano_pose"].reshape(MANO_POSE_DIM, 3).copy(),
        "mano_shape": hand["mano_shape"].copy(),
        "mano_trans": hand["mano_trans"].copy(),
        "joint3d": joint3d,
        "joint2d": joint2d,
        "camera_K": camera["intrinsics"].copy(),
        "camera_to_world": camera["camera_to_world"].copy(),
        "source_hand_annotation_valid": hand_valid,
    }
    if image is not None:
        frame_data["img"] = image
    return frame_data
