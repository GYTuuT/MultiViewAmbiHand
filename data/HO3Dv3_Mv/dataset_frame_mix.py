"""Provide mixed DexYCB and HO3Dv3-Mv frames for training."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset

from ..DexYCB.dataset_frame import DexycbFrameDataset
from .dataset_frame import Ho3dv3MvFrameDataset

__all__ = ["DexycbHo3dv3MvMixTrainFrameDataset"]


class DexycbHo3dv3MvMixTrainFrameDataset(
    ConcatDataset[dict[str, torch.Tensor]]
):
    """Combine decimated DexYCB and HO3Dv3-Mv training frames.

    The mixed dataset reuses each source dataset's frame loading, augmentation,
    and tensorization contract. DexYCB is always decimated by a factor of four,
    while ``decimation`` controls only the HO3Dv3-Mv component. Concatenation
    keeps source-local sample semantics intact and exposes one training index
    space with DexYCB samples followed by HO3Dv3-Mv samples.

    Parameters
    ----------
    data_dirs : dict[str, str | pathlib.Path]
        Dataset roots keyed by ``"DexYCB"`` and ``"HO3Dv3-Mv"``.
    mode : str
        Dataset mode. Must be ``"train"``.
    resolution : int, default=256
        Square model-input resolution in pixels for both source datasets.
    num_hypotheses : int, default=100
        Number of repeated complete GT pose hypotheses for both sources.
    decimation : int or None, default=None
        Optional positive stride applied only to the HO3Dv3-Mv training split.
    bbox_expansion : float, default=1.5
        Bounding-box expansion used by both source crop-and-resize pipelines.
    augment_pipeline : collections.abc.Sequence[str], default=(...)
        Training augmentations configured identically for both sources.
    annotation_h5_path : str or pathlib.Path or None, default=None
        HO3Dv3-Mv compact or packed GroundTruth HDF5. ``None`` selects its
        packed default under the corresponding dataset root.
    split_dir : str or pathlib.Path or None, default=None
        HO3Dv3-Mv split directory. ``None`` selects its default split folder.

    Notes
    -----
    DexYCB uses its default GroundTruth HDF5 and split folder beneath
    ``data_dirs["DexYCB"]``. Samples preserve the tensor dictionary contract of
    :class:`DexycbFrameDataset` and :class:`Ho3dv3MvFrameDataset`.

    Raises
    ------
    ValueError
        If ``mode`` is not ``"train"``.
    """

    def __init__(
        self,
        data_dirs: dict[str, str | Path],
        mode: str,
        resolution: int = 256,
        num_hypotheses: int = 100,
        decimation: int | None = None,
        bbox_expansion: float = 1.5,
        augment_pipeline: Sequence[str] = ("geometric", "color", "noise"),
        annotation_h5_path: str | Path | None = None,
        split_dir: str | Path | None = None,
    ) -> None:
        if mode != "train":
            raise ValueError(
                "DexYCB/HO3Dv3-Mv mixed dataset supports only mode='train', "
                f"got {mode!r}"
            )

        dexycb_dataset = DexycbFrameDataset(
            data_dir=data_dirs["DexYCB"],
            mode=mode,
            resolution=resolution,
            num_hypotheses=num_hypotheses,
            decimation=4,
            bbox_expansion=bbox_expansion,
            augment_pipeline=augment_pipeline,
        )
        ho3dv3_mv_dataset = Ho3dv3MvFrameDataset(
            data_dir=data_dirs["HO3Dv3-Mv"],
            mode=mode,
            resolution=resolution,
            num_hypotheses=num_hypotheses,
            decimation=decimation,
            bbox_expansion=bbox_expansion,
            augment_pipeline=augment_pipeline,
            annotation_h5_path=annotation_h5_path,
            split_dir=split_dir,
        )
        super().__init__((dexycb_dataset, ho3dv3_mv_dataset))
