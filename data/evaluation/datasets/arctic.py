"""ARCTIC direct-prediction evaluation interface."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ProjectPathManager import PROJECT_PATH_MANAGER

from ...Arctic.dataset_frame import ArcticFrameDataset
from ..evaluator import DEFAULT_CACHE_DIR, DEFAULT_MANO_MODEL_PATH, ManoEvaluator
from ..ground_truth import GroundTruthData, collect_mano_ground_truth
from ..occlusion import SampleOcclusion, load_sequence_occlusion

__all__ = ["ArcticEvaluator"]


class ArcticEvaluator:
    """Evaluate dataset-ordered ARCTIC MANO predictions with manopth fingertips.

    Cached MANO targets must be rebuilt when the geometry convention changes.
    """

    def __init__(
        self,
        protocol: Literal["p1", "p2"],
        *,
        resolution: int = 256,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        mano_model_path: Path = DEFAULT_MANO_MODEL_PATH,
    ) -> None:
        self.protocol: Literal["p1", "p2"] = protocol
        self.resolution = int(resolution)
        self.cache_dir = Path(cache_dir)
        self.mano_evaluator = ManoEvaluator(mano_model_path)

    def collect_ground_truth(
        self, *, verbose: bool = True
    ) -> tuple[GroundTruthData, SampleOcclusion]:
        """Load or collect ARCTIC ground truth and joint visibility."""
        dataset = ArcticFrameDataset(
            data_dir=str(PROJECT_PATH_MANAGER.arctic.root),
            protocol=self.protocol,
            mode="val",
            resolution=self.resolution,
            decimation=4,
            bbox_expansion=1.5,
            ambihand_mode="visibility",
        )
        name = f"Arctic_{self.protocol.upper()}"
        ground_truth, visibility = collect_mano_ground_truth(
            dataset,
            cache_path=self.cache_dir / f"{name}_gts.pkl",
            left_mano=self.mano_evaluator.left_mano,
            right_mano=self.mano_evaluator.right_mano,
            verbose=verbose,
        )
        return ground_truth, SampleOcclusion(visibility)

    def evaluate(
        self,
        pred_pose: NDArray[np.float32],
        pred_shape: NDArray[np.float32],
        *,
        minimal: bool = False,
        include_static: bool = True,
        include_dynamic: bool = True,
        include_sample_occlusion: bool = False,
        sequence_occlusion_path: Path | None = None,
        verbose: bool = True,
    ) -> dict[str, float]:
        """Evaluate direct ARCTIC predictions under requested metric families."""
        ground_truth, sample_occlusion = self.collect_ground_truth(verbose=verbose)
        return self.mano_evaluator.evaluate(
            pred_pose,
            pred_shape,
            ground_truth,
            minimal=minimal,
            include_static=include_static,
            include_dynamic=include_dynamic,
            sample_occlusion=(
                sample_occlusion if include_sample_occlusion else None
            ),
            sequence_occlusion=(
                load_sequence_occlusion(sequence_occlusion_path, verbose=verbose)
                if sequence_occlusion_path is not None
                else None
            ),
            verbose=verbose,
        )

    def evaluate_sequences(
        self,
        pred_pose: NDArray[np.float32],
        pred_shape: NDArray[np.float32],
        sequence_ordinals: list[int],
        *,
        verbose: bool = True,
    ) -> dict[str, float]:
        """Evaluate an explicit subset of complete ARCTIC sequences."""
        ground_truth, _ = self.collect_ground_truth(verbose=verbose)
        return self.mano_evaluator.evaluate_sequences(
            pred_pose, pred_shape, ground_truth, sequence_ordinals, verbose=verbose
        )
