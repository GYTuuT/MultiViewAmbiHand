"""DexYCB direct-prediction evaluation interface."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ProjectPathManager import PROJECT_PATH_MANAGER

from ...DexYCB.dataset_frame import DexycbFrameDataset
from ..evaluator import DEFAULT_CACHE_DIR, DEFAULT_MANO_MODEL_PATH, ManoEvaluator
from ..ground_truth import GroundTruthData, collect_mano_ground_truth
from ..occlusion import SampleOcclusion, load_sequence_occlusion

__all__ = ["DexYCBEvaluator"]


class DexYCBEvaluator:
    """Evaluate dataset-ordered DexYCB MANO predictions.

    Ground truth is served through one dataset-keyed cache file,
    ``DexYCB_gts.pkl`` under ``cache_dir``: an existing cache is loaded
    directly, and a missing cache is collected from the constructed test view
    and written. Changing GT-membership parameters (annotation path, split, or
    decimation) or the MANO geometry convention therefore requires deleting the
    cache file so the next run rebuilds it. Both hands use manopth fingertips.

    Parameters
    ----------
    resolution : int, default=256
        Native GT crop resolution for the default test protocol.
    cache_dir : pathlib.Path, default=DEFAULT_CACHE_DIR
        Directory holding the shared DexYCB GT cache file.
    mano_model_path : pathlib.Path, default=DEFAULT_MANO_MODEL_PATH
        Directory containing native MANO model files.
    data_dir : pathlib.Path, default=PROJECT_PATH_MANAGER.dexycb.root
        DexYCB dataset root.
    dataset_params : collections.abc.Mapping[str, typing.Any] | None, default=None
        Optional frame-dataset overrides for the native test view collected
        into the shared cache.
    """

    def __init__(
        self,
        *,
        resolution: int = 256,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        mano_model_path: Path = DEFAULT_MANO_MODEL_PATH,
        data_dir: Path = PROJECT_PATH_MANAGER.dexycb.root,
        dataset_params: Mapping[str, Any] | None = None,
    ) -> None:
        self.resolution = int(resolution)
        self.cache_dir = Path(cache_dir)
        self.mano_evaluator = ManoEvaluator(mano_model_path)
        self.data_dir = Path(data_dir)
        self.dataset_params = (
            None if dataset_params is None else dict(dataset_params)
        )

    def collect_ground_truth(
        self, *, verbose: bool = True
    ) -> tuple[GroundTruthData, SampleOcclusion]:
        """Load or collect DexYCB ground truth and joint visibility."""
        if self.dataset_params is None:
            dataset_params: dict[str, Any] = {
                "flip_left_hand": False,
                "resolution": self.resolution,
                "ambihand_mode": "visibility",
                "decimation": None,
                "bbox_expansion": 1.5,
            }
        else:
            dataset_params = dict(self.dataset_params)
            dataset_params["flip_left_hand"] = False
            dataset_params["ambihand_mode"] = "visibility"
            dataset_params["num_hypotheses"] = 1
        dataset = DexycbFrameDataset(
            data_dir=self.data_dir, mode="test", **dataset_params
        )
        ground_truth, visibility = collect_mano_ground_truth(
            dataset,
            cache_path=self.cache_dir / "DexYCB_gts.pkl",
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
        joint_auc_upper_threshold: float = 20.0,
        vertex_auc_upper_threshold: float = 20.0,
        verbose: bool = True,
    ) -> dict[str, float]:
        """Evaluate dataset-ordered DexYCB MANO predictions.

        This dataset-owned boundary pairs submitted native-side MANO parameters
        with the DexYCB test protocol, while delegating geometry and metric
        definitions to the dataset-neutral evaluator. Explicit AUC limits let a
        caller select its reporting protocol without changing shared defaults.

        Parameters
        ----------
        pred_pose : numpy.ndarray
            Native-side MANO rotation vectors. Shape: (N, 16, 3).
        pred_shape : numpy.ndarray
            MANO shape coefficients. Shape: (N, 10).
        minimal : bool, default=False
            Whether to run only the minimal metric protocol.
        include_static : bool, default=True
            Whether to compute static geometry metrics.
        include_dynamic : bool, default=True
            Whether to compute sequence-aware dynamic metrics.
        include_sample_occlusion : bool, default=False
            Whether to include per-frame occlusion metrics.
        sequence_occlusion_path : pathlib.Path or None, default=None
            Optional external sequence-occlusion annotations.
        joint_auc_upper_threshold : float, default=20.0
            Upper PCK integration bound for joint AUC, in millimetres.
        vertex_auc_upper_threshold : float, default=20.0
            Upper PCK integration bound for vertex AUC, in millimetres.
        verbose : bool, default=True
            Whether to print metric progress and result tables.

        Returns
        -------
        dict[str, float]
            Requested DexYCB metrics, including AUC keys labeled by their upper
            integration bounds.
        """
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
            joint_auc_upper_threshold=joint_auc_upper_threshold,
            vertex_auc_upper_threshold=vertex_auc_upper_threshold,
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
        """Evaluate an explicit subset of complete DexYCB sequences."""
        ground_truth, _ = self.collect_ground_truth(verbose=verbose)
        return self.mano_evaluator.evaluate_sequences(
            pred_pose, pred_shape, ground_truth, sequence_ordinals, verbose=verbose
        )
