"""Provide model-ready DexYCB frames from a reader and an index view."""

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
from .dataset_index import DexycbDatasetIndex
from .dataset_reader_h5 import (
    MANO_POSE_DIM,
    DexycbGroundTruth,
    DexycbGroundTruthReader,
    open_dexycb_ground_truth_reader,
)
from .frame_ops import sample_ambihand_hand_rvc

__all__ = ["DexycbFrameDataset"]


class DexycbFrameDataset(_FrameDatasetBase[DexycbDatasetIndex]):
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
        Exact packed GroundTruth HDF5. ``None`` selects the packed file.
    split_dir : str or pathlib.Path or None, default=None
        External split-list folder. ``None`` selects ``H5Annotation/splits``.
    include_proximity_field : bool, default=False
        Add normalized contact targets in native MANO vertex order.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Complete-contact and no-contact distances in metres.

    Attributes
    ----------
    reader : DexycbGroundTruthReader
        Global GroundTruth and image reader.
    index : DexycbDatasetIndex
        Split-local metadata view mapping samples to global annotation rows.
    """

    _LABEL: ClassVar[str] = "DexYCB"

    reader: DexycbGroundTruthReader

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
        *,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        super().__init__()
        validate_frame_settings(mode, resolution, num_hypotheses, decimation)
        if ambihand_mode not in {"none", "visibility", "pose"}:
            raise ValueError(
                "ambihand_mode must be 'none', 'visibility', or 'pose', "
                f"got {ambihand_mode!r}"
            )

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

        self.reader = open_dexycb_ground_truth_reader(
            annotation_h5_path=annotation_path, dataset_root=self.data_dir
        )
        self._configure_interaction_proximity(
            include_proximity_field,
            proximity_thresholds_m,
            annotation_path,
            "DexYCB_ProximityField.h5",
            "hand",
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
        self.frame_augment_pipeline = build_frame_pipeline(
            mode, resolution, bbox_expansion, augment_pipeline, self._LABEL
        )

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
        "camera_K": camera["intrinsics"].copy(),
        "camera_to_world": camera["camera_to_world"].copy(),
    }
