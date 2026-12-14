"""Prepare one eligible SHOW3D named hand with the shared model frame contract."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

from .._base.frame import (
    _FrameDatasetBase,
    build_frame_pipeline,
    validate_frame_settings,
)
from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .dataset_index import SHOW3DDatasetIndex
from .dataset_reader_h5 import SHOW3DGroundTruthReader
from .frame_ops import project_camera_points

__all__ = ["SHOW3DFrameDataset"]


class SHOW3DFrameDataset(_FrameDatasetBase[SHOW3DDatasetIndex]):
    """Expose one named hand, selecting qualified native image rows.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        Prepared SHOW3D root with scenes/ and H5Annotation/.
    hand_type : {"left", "right"}, default="right"
        Native hand to expose. No pseudo-hand identity is created.
    mode : {"train"}, default="train"
        Fixed training source, without any split selection.
    resolution : int, default=256
        Square output size in pixels.
    flip_left_hand : bool, default=False
        Mirror left samples and mark is_right=True for corrected-basis MANO.
    num_hypotheses : int, default=100
        Number of repeated complete GT pose/depth hypotheses.
    decimation : int or None
        Physical-moment stride before hand qualification.
    bbox_expansion : float, default=1.5
        Selected-hand crop expansion.
    augment_pipeline : sequence of str
        Shared geometric/color/noise operations; () is deterministic.
    annotation_h5_path : str or pathlib.Path or None
        Optional override for SHOW3D_GroundTruth_packed.h5.
    include_proximity_field : bool, default=False
        Add normalized contact targets in native MANO vertex order.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Complete-contact and no-contact distances in metres.

    Notes
    -----
    Targets use source smplx tips, not the manopth tips of existing model FK
    decoders. Original-image support can only shrink after augmentation.
    Native left truth remains left; only actual mirrored samples mark right.
    Canonical object meshes and native object poses remain accessible through
    index.annotation_index(local_i) and reader.read_ground_truth/read_object_model.
    They are not part of the fifteen fixed-shape augmented training tensors.
    """

    _LABEL: ClassVar[str] = "SHOW3D"
    _FLIP_MARKS_RIGHT: ClassVar[bool] = True
    reader: SHOW3DGroundTruthReader

    def __init__(
        self,
        data_dir: str | Path,
        hand_type: Literal["left", "right"] = "right",
        mode: Literal["train"] = "train",
        resolution: int = 256,
        flip_left_hand: bool = False,
        num_hypotheses: int = 100,
        decimation: int | None = None,
        bbox_expansion: float = 1.5,
        augment_pipeline: Sequence[str] = ("geometric", "color", "noise"),
        annotation_h5_path: str | Path | None = None,
        *,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        super().__init__()
        if mode != "train":
            raise ValueError("SHOW3D only supports mode='train'")
        validate_frame_settings(mode, resolution, num_hypotheses, decimation)
        self.data_dir = Path(data_dir)
        path = (
            Path(annotation_h5_path)
            if annotation_h5_path is not None
            else self.data_dir / "H5Annotation/SHOW3D_GroundTruth_packed.h5"
        )
        self.reader = SHOW3DGroundTruthReader(path, self.data_dir)
        self._configure_interaction_proximity(
            include_proximity_field,
            proximity_thresholds_m,
            path,
            "SHOW3D_ProximityField.h5",
            f"hand_{hand_type}",
        )
        index = SHOW3DDatasetIndex.all(path)
        if decimation is not None:
            index = index.decimate(decimation)
        self.index = index.select_valid_hand(hand_type)
        self.hand_type = hand_type
        self.mode = mode
        self.resolution = resolution
        self.num_hypotheses = num_hypotheses
        self.flip_left_hand = flip_left_hand
        self.bbox_expansion = bbox_expansion
        self.frame_augment_pipeline = build_frame_pipeline(
            mode, resolution, bbox_expansion, augment_pipeline, self._LABEL
        )

    def fetch_frame_data(
        self, sample_idx: int, get_img: bool = True
    ) -> dict[str, Any]:
        """Assemble native metric geometry before crop, without pixels if requested.

        sample_idx addresses this dataset's qualified local index. The result
        has natural-order joint3d (21,3), source pixel joint2d (21,2), full
        MANO axis-angle mano_rvc (16,3), beta (10,), root translation (3,),
        camera_K (3,3), and camera_to_world (4,4). The index selects usable hands.
        img, when requested, is uint8 RGB (H,W,3). No random augmentation runs.
        """
        annotation_idx = self.index.annotation_index(sample_idx)
        truth = self.reader.read_ground_truth(annotation_idx)
        hand = truth[f"hand_{self.hand_type}"]
        camera = truth["camera"]
        joints = hand["joint3d"].copy()
        points = project_camera_points(joints, camera["intrinsics"])
        frame = {
            "is_right": hand["is_right"],
            "joint3d": joints,
            "joint2d": points,
            "mano_rvc": hand["mano_pose"].reshape(16, 3).copy(),
            "mano_shape": hand["mano_shape"].copy(),
            "mano_trans": hand["mano_trans"].copy(),
            "camera_K": camera["intrinsics"].copy(),
            "camera_to_world": camera["camera_to_world"].copy(),
        }
        if get_img:
            frame["img"] = self.reader.read_image(annotation_idx)
        return frame
