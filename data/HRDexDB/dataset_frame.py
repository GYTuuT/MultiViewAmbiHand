"""Build model-ready frames for the right hand in HRDexDB Human."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from .._base.frame import (
    _FrameDatasetBase,
    build_frame_pipeline,
    validate_frame_settings,
)
from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .dataset_index import HRDexDBDatasetIndex
from .dataset_reader_h5 import (
    JPEG_DIRECTORY,
    PACKED_NAME,
    HRDexDBGroundTruthReader,
    open_hrdexdb_ground_truth_reader,
)

__all__ = ["HRDexDBFrameDataset"]


class HRDexDBFrameDataset(_FrameDatasetBase[HRDexDBDatasetIndex]):
    """Crop one calibrated view into the shared single-hand tensor contract.

    The fixed-size model sample exposes the native right hand. Mode controls
    augmentation, while index selection controls membership.

    Parameters
    ----------
    data_dir : str or Path
        HRDexDB installation root containing the prepared JPEG directory.
    mode : {"train", "val", "test"}, default="train"
        Train enables the requested augmentation pipeline.
    resolution : int, default=256
        Square image crop in pixels.
    num_hypotheses : int, default=100
        Number of repetitions of the full-pose and depth targets.
    bbox_expansion : float, default=1.5
        Multiplier of the hand crop size.
    augment_pipeline : sequence of str
        Shared frame augmentation operations used in train mode.
    annotation_h5_path : str or Path, optional
        Packed annotation override when no index is supplied.
    index : HRDexDBDatasetIndex, optional
        Local view of the packed annotations, including their HDF5 path.
    include_proximity_field : bool, default=False
        Add normalized contact targets in native MANO vertex order.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Complete-contact and no-contact distances in metres.
    """

    _LABEL = "HRDexDB"
    reader: HRDexDBGroundTruthReader

    def __init__(
        self,
        data_dir: str | Path,
        mode: Literal["train", "val", "test"] = "train",
        *,
        resolution: int = 256,
        num_hypotheses: int = 100,
        bbox_expansion: float = 1.5,
        augment_pipeline: Sequence[str] = ("geometric", "color", "noise"),
        annotation_h5_path: str | Path | None = None,
        index: HRDexDBDatasetIndex | None = None,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        super().__init__()
        validate_frame_settings(mode, resolution, num_hypotheses, None)
        self.data_dir = Path(data_dir)
        path = (
            Path(annotation_h5_path)
            if annotation_h5_path is not None
            else (self.data_dir / "H5Annotation" / PACKED_NAME)
        )
        if index is None:
            index = HRDexDBDatasetIndex.all(path)
        elif (
            annotation_h5_path is not None
            and path.resolve() != index.annotation_h5_path.resolve()
        ):
            raise ValueError(
                "HRDexDB index and annotation path refer to different files"
            )
        self.index = index
        self.reader = open_hrdexdb_ground_truth_reader(
            index.annotation_h5_path, self.data_dir / JPEG_DIRECTORY
        )
        self._configure_interaction_proximity(
            include_proximity_field,
            proximity_thresholds_m,
            index.annotation_h5_path,
            "HRDexDB_ProximityField.h5",
        )
        self.mode = mode
        self.resolution = resolution
        self.num_hypotheses = num_hypotheses
        self.bbox_expansion = bbox_expansion
        self.flip_left_hand = False
        self.frame_augment_pipeline = build_frame_pipeline(
            mode, resolution, bbox_expansion, augment_pipeline, self._LABEL
        )

    def fetch_frame_data(
        self, sample_idx: int, get_img: bool = True, *, get_obj: bool = False
    ) -> dict[str, Any]:
        """Load the native observation before applying image transformations.

        Parameters
        ----------
        sample_idx : int
            Local index row.
        get_img : bool, default=True
            Include the uint8 HWC JPEG. Source geometry is always available.
        get_obj : bool, default=False
            Include object ID, camera-space pose and the shared canonical mesh.

        Returns
        -------
        dict
            Native MANO, pixel and camera-metre joints, calibration, hand eligibility,
            and the requested RGB or object data.
        """
        row = self.index.annotation_index(sample_idx)
        truth = self.reader.read_ground_truth(row)
        hand, camera = truth["hand"], truth["camera"]
        frame = {
            "is_right": hand["is_right"],
            "joint3d": hand["joint3d"],
            "joint2d": hand["joint2d"],
            "dataset_hand_usable": bool(self.index.frame_hand_valid[sample_idx]),
            "mano_rvc": hand["mano_pose"].reshape(16, 3),
            "mano_shape": hand["mano_shape"],
            "mano_trans": hand["mano_trans"],
            "camera_K": camera["intrinsics"],
            "camera_to_world": camera["camera_to_world"],
            "ori_ind": row,
        }
        if get_img:
            frame["img"] = self.reader.read_image(row)
        if get_obj:
            obj = truth["obj"]
            frame["obj"] = {**obj, **self.reader.read_object_model(obj["object_id"])}
        return frame
