"""Provide model-ready HanCo frames from a reader and metadata index."""

# =============================================================================
# TRAINING-ONLY DATASET
# HanCo is used solely to build mixed training datasets. It does not participate
# in comparative benchmark construction.
# =============================================================================

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from .._base.frame import _FrameDatasetBase, build_frame_pipeline
from .dataset_index import HancoDatasetIndex
from .dataset_reader_h5 import (
    MANO_POSE_DIM,
    HancoGroundTruth,
    HancoGroundTruthReader,
    ImageBackground,
    open_hanco_ground_truth_reader,
)

__all__ = ["HancoFrameDataset"]


class HancoFrameDataset(_FrameDatasetBase[HancoDatasetIndex]):
    """Load, transform, and tensorize one HanCo metadata-view sample.

    Background membership, annotation validation, and image augmentation are
    explicit and orthogonal. The reader supplies native row truth, the index
    maps local samples to global rows, and one single-warp pipeline keeps image,
    projection, joints, and root rotation geometrically aligned.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        HanCo root containing source images and ``H5Annotation``.
    img_background : {"green", "homo"}
        Source image family; both choices retain the same annotation identity.
    resolution : int, default=256
        Square model-input resolution in pixels.
    num_hypotheses : int, default=100
        Number of repeated complete ground-truth pose hypotheses.
    validated_only : bool, default=False
        Keep only manually validated MANO-fit rows.
    decimation : int or None, default=None
        Optional temporal stride applied independently to every continuous clip.
    bbox_expansion : float, default=1.5
        Bounding-box expansion used by crop and resize.
    augment_pipeline : collections.abc.Sequence[str], default=()
        Optional ``geometric``, ``color``, and ``noise`` operations. Crop and
        resize always run; stochastic operations run only when named.
    annotation_h5_path : str or pathlib.Path or None, default=None
        Exact packed GroundTruth HDF5. ``None`` selects packed.

    Attributes
    ----------
    reader : HancoGroundTruthReader
        Global annotation and selected source-image reader.
    index : HancoDatasetIndex
        Local metadata view preserving global row identities and clip gaps.
    """

    _LABEL: ClassVar[str] = "HanCo"

    reader: HancoGroundTruthReader

    def __init__(
        self,
        data_dir: str | Path,
        img_background: ImageBackground,
        resolution: int = 256,
        num_hypotheses: int = 100,
        validated_only: bool = False,
        decimation: int | None = None,
        bbox_expansion: float = 1.5,
        augment_pipeline: Sequence[str] = (),
        annotation_h5_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if num_hypotheses <= 0:
            raise ValueError(
                f"num_hypotheses must be positive, got {num_hypotheses}"
            )
        if decimation is not None and decimation <= 0:
            raise ValueError(f"decimation must be positive, got {decimation}")
        self.data_dir = Path(data_dir)
        annotation_path = (
            Path(annotation_h5_path)
            if annotation_h5_path is not None
            else self.data_dir / "H5Annotation" / "HanCo_GroundTruth_packed.h5"
        )
        self.reader = open_hanco_ground_truth_reader(
            annotation_path, self.data_dir, img_background=img_background
        )
        dataset_index = HancoDatasetIndex.from_background(
            annotation_path,
            img_background=img_background,
            validated_only=validated_only,
        )
        sequence_indices = dataset_index.sequence_view_sample_indices
        if decimation is not None and decimation > 1 and sequence_indices:
            decimated_sequences = tuple(
                sequence[::decimation] for sequence in sequence_indices
            )
            selected_samples = np.sort(np.concatenate(decimated_sequences))
            old_to_new = np.empty(len(dataset_index), dtype=np.int64)
            old_to_new[selected_samples] = np.arange(
                len(selected_samples), dtype=np.int64
            )
            sequence_indices = tuple(
                old_to_new[sequence] for sequence in decimated_sequences
            )
            for sequence in sequence_indices:
                sequence.setflags(write=False)
            dataset_index = dataset_index.select(selected_samples)

        self.index = dataset_index
        self._sequence_frame_indices = sequence_indices
        self.resolution = resolution
        self.num_hypotheses = num_hypotheses
        self.bbox_expansion = bbox_expansion
        self.flip_left_hand = False
        self.frame_augment_pipeline = build_frame_pipeline(
            "train", resolution, bbox_expansion, augment_pipeline, self._LABEL
        )

    def sequence_frame_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Return one local index vector per continuous sequence/view clip."""
        return self._sequence_frame_indices

    def fetch_frame_data(self, sample_idx: int) -> dict[str, Any]:
        """Assemble one local sample before crop and augmentation.

        Parameters
        ----------
        sample_idx : int
            Local row mapped through ``index.annotation_indices``.

        Returns
        -------
        dict[str, Any]
            Mutable image, camera, hand, and joint fields in native coordinates.
        """
        annotation_idx = self.index.annotation_index(sample_idx)
        ground_truth = self.reader.read_ground_truth(annotation_idx)
        image = self.reader.read_image(annotation_idx)
        return _assemble_frame_data(ground_truth, image)


def _assemble_frame_data(
    ground_truth: HancoGroundTruth, image: NDArray[np.uint8]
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
