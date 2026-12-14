"""Provide right-hand model frames over independent SynGraspXL H5 rows."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from .._base.frame import (
    _FrameDatasetBase,
    build_frame_pipeline,
    validate_frame_settings,
)
from .._base.index import freeze_int64
from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .dataset_index import SynGraspXLDatasetIndex
from .dataset_reader_h5 import (
    SynGraspXLGroundTruthReader,
    open_syngraspxl_ground_truth_reader,
)

__all__ = ["SynGraspXLFrameDataset"]


class SynGraspXLFrameDataset(_FrameDatasetBase[SynGraspXLDatasetIndex]):
    """Compose image-keyed truth into standard model training samples.

    Every stored row is one right source-MANO hand. A single warp aligns the
    image, projection and pose; hypothesis axes repeat this complete GT.
    All H5 rows are available without a split or production-record lookup.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        SynGraspXL root containing H5Annotation/SynGraspXL_GroundTruth_packed.h5
        and the rendered JPEGs.
    resolution : int, default=256
        Square output image size in pixels.
    num_hypotheses : int, default=100
        Repeated complete GT pose/depth hypotheses per frame.
    decimation : int or None, default=None
        Stride within each continuous source-camera clip, anchored at its
        first native frame. Retains native identities and selected views.
    bbox_expansion : float, default=1.5
        Hand bounding-box expansion for the common crop-resize pipeline.
    augment_pipeline : collections.abc.Sequence[str], default=()
        Named geometric/color/noise augmentation; default is crop-resize only.
    include_proximity_field : bool, default=False
        Add normalized contact targets in native MANO vertex order.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Complete-contact and no-contact distances in metres.

    Attributes
    ----------
    reader : SynGraspXLGroundTruthReader
        Process-local global-row annotation and RGB reader.
    index : SynGraspXLDatasetIndex
        Frozen local view preserving global H5 identities.
    """

    _LABEL: ClassVar[str] = "SynGraspXL"
    reader: SynGraspXLGroundTruthReader

    def __init__(
        self,
        data_dir: str | Path,
        resolution: int = 256,
        num_hypotheses: int = 100,
        decimation: int | None = None,
        bbox_expansion: float = 1.5,
        augment_pipeline: Sequence[str] = (),
        *,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        super().__init__()
        validate_frame_settings("train", resolution, num_hypotheses, decimation)
        self.data_dir = Path(data_dir)
        annotation_path = (
            self.data_dir / "H5Annotation" / "SynGraspXL_GroundTruth_packed.h5"
        )
        self.reader = open_syngraspxl_ground_truth_reader(
            annotation_path, self.data_dir
        )
        self._configure_interaction_proximity(
            include_proximity_field,
            proximity_thresholds_m,
            annotation_path,
            "SynGraspXL_ProximityField.h5",
            source_frame_names=self.reader.frame_names,
        )
        index = SynGraspXLDatasetIndex.from_frame_names(
            annotation_path, self.reader.frame_names
        )
        tracks = index.sequence_view_sample_indices
        if decimation is not None and decimation > 1:
            selected_tracks = tuple(track[::decimation] for track in tracks)
            selected = np.sort(np.concatenate(selected_tracks))
            old_to_new = np.empty(len(index), dtype=np.int64)
            old_to_new[selected] = np.arange(len(selected), dtype=np.int64)
            tracks = tuple(
                freeze_int64(old_to_new[track]) for track in selected_tracks
            )
            index = index.select(selected)
        self.index = index
        self._sequence_frame_indices = tracks
        self.resolution = resolution
        self.num_hypotheses = num_hypotheses
        self.bbox_expansion = bbox_expansion
        self.flip_left_hand = False
        self.frame_augment_pipeline = build_frame_pipeline(
            "train", resolution, bbox_expansion, augment_pipeline, self._LABEL
        )

    def sequence_frame_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return retained per-camera clips after any frame decimation.

        Returns
        -------
        tuple of numpy.ndarray
            Read-only local index vectors. Native gaps split before decimation;
            deliberately decimated clips retain their selected sample order.
        """
        return self._sequence_frame_indices

    def fetch_frame_data(self, sample_idx: int) -> dict[str, Any]:
        """Assemble mutable native data before shared image/pose augmentation.

        Parameters
        ----------
        sample_idx : int
            Local index mapped to the reader's global annotation row.

        Returns
        -------
        dict[str, Any]
            RGB uint8 HWC, camera calibration and single-hand arrays in source
            camera metres/pixels. Absolute MANO rotations reshape to (16,3).
        """
        annotation_idx = self.index.annotation_index(sample_idx)
        truth = self.reader.read_ground_truth(annotation_idx)
        image = self.reader.read_image(annotation_idx)
        hand = truth["hand"]
        joints3d = hand["joint3d"].copy()
        joints2d = hand["joint2d"].copy()
        return {
            "img": image,
            "is_right": hand["is_right"],
            "mano_rvc": hand["mano_pose"].reshape(16, 3).copy(),
            "mano_shape": hand["mano_shape"].copy(),
            "mano_trans": hand["mano_trans"].copy(),
            "joint3d": joints3d,
            "joint2d": joints2d,
            "camera_K": truth["camera"]["intrinsics"].copy(),
            "camera_to_world": truth["camera"]["camera_to_world"].copy(),
        }
