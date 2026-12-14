"""Provide model-ready HO3Dv3-Mv frames from a reader and an index view."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from .._base.frame import _FrameDatasetBase, build_frame_pipeline
from .._base.interaction_proximity import DEFAULT_PROXIMITY_THRESHOLDS_M
from .dataset_index import Ho3dv3MvDatasetIndex
from .dataset_reader_h5 import (
    MANO_POSE_DIM,
    Ho3dv3MvGroundTruth,
    Ho3dv3MvGroundTruthReader,
    open_ho3dv3_mv_ground_truth_reader,
)
from .frame_ops import project_camera_points

__all__ = ["Ho3dv3MvFrameDataset"]


class Ho3dv3MvFrameDataset(_FrameDatasetBase[Ho3dv3MvDatasetIndex]):
    """Load, augment, and tensorize one split-local HO3Dv3-Mv frame.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        HO3Dv3 root containing source RGB images and ``H5Annotation``.
    mode : str
        ``"all"``, ``"train"``, or ``"evaluation"`` metadata view.
    resolution : int, default=256
        Square model-input resolution in pixels.
    num_hypotheses : int, default=100
        Number of repeated complete GT pose hypotheses.
    decimation : int or None, default=None
        Optional positive stride applied to the selected index view.
    bbox_expansion : float, default=1.5
        Bounding-box expansion used by crop and resize.
    augment_pipeline : collections.abc.Sequence[str], default=(...)
        Training-only stochastic operations after crop and resize.
    annotation_h5_path : str or pathlib.Path or None, default=None
        Exact packed GroundTruth HDF5. ``None`` selects packed.
    split_dir : str or pathlib.Path or None, default=None
        Directory containing ``train.txt`` and ``evaluation.txt``.
    include_proximity_field : bool, default=False
        Add normalized contact targets from the sibling official HO3Dv3
        artifacts, matched by the complete native image key.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Complete-contact and no-contact distances in metres.

    Attributes
    ----------
    reader : Ho3dv3MvGroundTruthReader
        Global native annotation and source-image reader.
    index : Ho3dv3MvDatasetIndex
        Selected metadata view mapping local samples to global rows.
    """

    _LABEL: ClassVar[str] = "HO3Dv3-Mv"

    reader: Ho3dv3MvGroundTruthReader

    def __init__(
        self,
        data_dir: str | Path,
        mode: str,
        resolution: int = 256,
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
        super().__init__()
        if mode not in {"all", "train", "evaluation"}:
            raise ValueError(f"Unsupported HO3Dv3-Mv mode: {mode!r}")
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if num_hypotheses <= 0:
            raise ValueError(
                f"num_hypotheses must be positive, got {num_hypotheses}"
            )
        if bbox_expansion <= 0:
            raise ValueError(
                f"bbox_expansion must be positive, got {bbox_expansion}"
            )
        if decimation is not None and decimation <= 0:
            raise ValueError(f"decimation must be positive, got {decimation}")

        self.data_dir = Path(data_dir)
        annotation_path = (
            Path(annotation_h5_path)
            if annotation_h5_path is not None
            else self.data_dir / "H5Annotation" / "HO3Dv3-Mv_GroundTruth_packed.h5"
        )
        reader = open_ho3dv3_mv_ground_truth_reader(
            annotation_h5_path=annotation_path, dataset_root=self.data_dir
        )
        if mode == "all":
            dataset_index = Ho3dv3MvDatasetIndex.all(annotation_path)
        else:
            split_root = (
                Path(split_dir)
                if split_dir is not None
                else annotation_path.parent / "splits" / "HO3Dv3-Mv"
            )
            dataset_index = Ho3dv3MvDatasetIndex.from_split(
                annotation_path, split_root / f"{mode}.txt", split=mode
            )
        if decimation is not None and decimation > 1:
            dataset_index = dataset_index.select(
                np.arange(0, len(dataset_index), decimation, dtype=np.int64)
            )
        if (
            reader.annotation_h5_path.resolve()
            != dataset_index.annotation_h5_path.resolve()
        ):
            raise ValueError(
                "HO3Dv3-Mv reader and index must reference the same HDF5"
            )

        self.reader = reader
        self._configure_interaction_proximity(
            include_proximity_field,
            proximity_thresholds_m,
            annotation_path.with_name("HO3Dv3_GroundTruth_packed.h5"),
            "HO3Dv3_ProximityField.h5",
        )
        self.index = dataset_index
        self.mode = mode
        self.resolution = resolution
        self.num_hypotheses = num_hypotheses
        self.bbox_expansion = bbox_expansion
        self.flip_left_hand = False
        self.frame_augment_pipeline = build_frame_pipeline(
            mode, resolution, bbox_expansion, augment_pipeline, self._LABEL
        )

    def _interaction_proximity_identity(self, sample_idx: int) -> tuple[str, str]:
        return self.index.frame_names[sample_idx], "hand"

    def fetch_frame_data(self, sample_idx: int) -> dict[str, Any]:
        """Assemble one selected frame before crop and augmentation."""
        annotation_idx = self.index.annotation_index(sample_idx)
        ground_truth = self.reader.read_ground_truth(annotation_idx)
        image = self.reader.read_image(annotation_idx)
        return _assemble_frame_data(ground_truth, image)


def _assemble_frame_data(
    ground_truth: Ho3dv3MvGroundTruth, image: NDArray[np.uint8]
) -> dict[str, Any]:
    hand = ground_truth["hand"]
    camera = ground_truth["camera"]
    joint3d = hand["joint3d"].copy()
    joint2d = project_camera_points(joint3d, camera["intrinsics"])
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
