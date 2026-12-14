"""Prepare one named OakInk2 hand with the shared model frame contract."""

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
from .dataset_index import OakInk2DatasetIndex
from .dataset_reader_h5 import (
    OakInk2GroundTruthReader,
    open_oakink2_ground_truth_reader,
)
from .frame_ops import project_camera_points

__all__ = ["OakInk2FrameDataset"]


class OakInk2FrameDataset(_FrameDatasetBase[OakInk2DatasetIndex]):
    """Expose a fixed named hand without duplicating the native image-row domain.

    Crops use the selected hand. Native joints outside the original image
    cannot become supported by crop padding. Hypotheses repeat full GT; there
    are no source occlusion labels. Left mirroring preserves is_right=False
    so decoding uses the unmodified native-left MANO shape basis.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        Dataset root with JPEG data/ and H5Annotation/.
    hand_type : {"left","right"}, default="right"
        Named hand every local sample exposes.
    mode : {"train"}, default="train"
        All installed H5 rows are training data; no split list is required.
    resolution : int, default=256
        Square output size in pixels.
    flip_left_hand : bool, default=False
        Mirror left samples while preserving the native asset-side label.
    num_hypotheses : int, default=100
        Number of repeated full-pose and wrist-depth hypotheses.
    decimation : int or None, default=None
        Optional physical-moment stride retaining all selected views.
    bbox_expansion : float, default=1.5
        Selected-hand crop extent multiplier.
    augment_pipeline : sequence of str
        Shared train-only geometric, color and noise operation names.
    annotation_h5_path : str or pathlib.Path or None
        Override for the complete packed file.
    include_proximity_field : bool, default=False
        Add normalized contact targets in native MANO vertex order.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Complete-contact and no-contact distances in metres.
    """

    _LABEL: ClassVar[str] = "OakInk2"
    _FLIP_MARKS_RIGHT: ClassVar[bool] = False
    reader: OakInk2GroundTruthReader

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
            raise ValueError("OakInk2 only supports mode='train'")
        validate_frame_settings(mode, resolution, num_hypotheses, decimation)
        side = {"left": 0, "right": 1}[hand_type]
        self.data_dir = Path(data_dir)
        path = (
            Path(annotation_h5_path)
            if annotation_h5_path is not None
            else self.data_dir / "H5Annotation/OakInk2_GroundTruth_packed.h5"
        )
        self.reader = open_oakink2_ground_truth_reader(path, self.data_dir)
        self._configure_interaction_proximity(
            include_proximity_field,
            proximity_thresholds_m,
            path,
            "OakInk2_ProximityField.h5",
            f"hand_{hand_type}",
        )
        index = OakInk2DatasetIndex.all(path)
        self.index = index.decimate(decimation) if decimation is not None else index
        self.hand_type = hand_type
        self._hand_column = side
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
        """Assemble native selected-hand geometry before crop and mirroring.

        Parameters
        ----------
        sample_idx : int
            Local frame row, mapped through index.annotation_indices.
        get_img : bool, default=True
            False returns source geometry and hand eligibility without reading RGB.

        Returns
        -------
        dict
            Float32 camera-space MANO/joints in metres, original 2D pixels and
            intrinsics, and dataset_hand_usable. img is
            uint8 RGB HWC when requested. Native camera_to_world is retained.
        """
        annotation_idx = self.index.annotation_index(sample_idx)
        truth = self.reader.read_ground_truth(annotation_idx)
        hand = (
            truth["hand_left"] if self.hand_type == "left" else truth["hand_right"]
        )
        joints = hand["joint3d"].copy()
        camera = truth["camera"]
        points = project_camera_points(joints, camera["intrinsics"])
        frame = {
            "is_right": hand["is_right"],
            "joint3d": joints,
            "joint2d": points,
            "dataset_hand_usable": bool(
                self.index.frame_hand_valid[sample_idx, self._hand_column]
            ),
            "mano_rvc": hand["mano_pose"].reshape(16, 3).copy(),
            "mano_shape": hand["mano_shape"].copy(),
            "mano_trans": hand["mano_trans"].copy(),
            "camera_K": camera["intrinsics"].copy(),
            "camera_to_world": camera["camera_to_world"].copy(),
        }
        if get_img:
            frame["img"] = self.reader.read_image(annotation_idx)
        return frame
