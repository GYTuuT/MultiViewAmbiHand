"""HO3Dv3-Mv direct-prediction evaluation under the five-view protocol."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ProjectPathManager import PROJECT_PATH_MANAGER

from ...HO3Dv3_Mv.dataset_frame import Ho3dv3MvFrameDataset
from ..evaluator import DEFAULT_CACHE_DIR, DEFAULT_MANO_MODEL_PATH, ManoEvaluator
from ..ground_truth import GroundTruthData, collect_frame_mano_ground_truth
from ..metrics import compute_static_metrics

__all__ = ["HO3Dv3MvEvaluator"]

_AUC_UPPER_THRESHOLD_MM = 50.0
_NUM_VIEWS = 5


class HO3Dv3MvEvaluator:
    """Evaluate native HO3Dv3-Mv MANO predictions by fixed camera view.

    The independent HO3Dv3-Mv protocol has exactly five synchronized camera
    views. Native camera-space joints remain the target for joint metrics, while
    the dataset MANO parameters supply the unavailable vertex target. Static
    reports are emitted for all rows and each camera; the evaluator omits
    occlusion and acceleration metrics because this dataset exposes neither
    labelled visibility nor a consumed time-scale contract.

    Ground truth is served through one dataset-keyed cache file,
    ``HO3Dv3_Mv_gts.pkl`` under ``cache_dir``: an existing cache is loaded
    directly, and a missing cache is collected from the configured evaluation
    view and written. Changing GT-membership parameters (annotation path, split,
    or decimation) therefore requires deleting the cache file so the next run
    rebuilds it.

    Parameters
    ----------
    data_dir : pathlib.Path, default=PROJECT_PATH_MANAGER.ho3dv3.root
        HO3Dv3 root that contains the independent HO3Dv3-Mv annotations.
    dataset_params : collections.abc.Mapping[str, typing.Any] | None, default=None
        Frame-dataset overrides shared with inference. Annotation path, split
        directory, and decimation control GT membership. One repeated hypothesis
        is imposed because evaluation needs no multi-hypothesis GT target.
    cache_dir : pathlib.Path, default=DEFAULT_CACHE_DIR
        Directory holding the shared HO3Dv3-Mv GT cache file.
    mano_model_path : pathlib.Path, default=DEFAULT_MANO_MODEL_PATH
        Directory containing native left and right MANO models.
    """

    def __init__(
        self,
        *,
        data_dir: Path = PROJECT_PATH_MANAGER.ho3dv3.root,
        dataset_params: Mapping[str, Any] | None = None,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        mano_model_path: Path = DEFAULT_MANO_MODEL_PATH,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.dataset_params = dict(dataset_params or {})
        self.cache_dir = Path(cache_dir)
        self.mano_evaluator = ManoEvaluator(mano_model_path)

    def collect_ground_truth(
        self, *, verbose: bool = True
    ) -> tuple[GroundTruthData, dict[str, NDArray[np.bool_]]]:
        """Collect the HO3Dv3-Mv evaluation view and camera reporting scopes.

        Returns
        -------
        tuple[GroundTruthData, dict[str, numpy.ndarray]]
            Native static geometry plus masks for all views and each of the five
            fixed camera views.
        """
        dataset_params = dict(self.dataset_params)
        dataset_params["num_hypotheses"] = 1
        dataset = Ho3dv3MvFrameDataset(
            data_dir=self.data_dir, mode="evaluation", **dataset_params
        )
        ground_truth = collect_frame_mano_ground_truth(
            dataset,
            left_mano=self.mano_evaluator.left_mano,
            right_mano=self.mano_evaluator.right_mano,
            cache_path=self.cache_dir / "HO3Dv3_Mv_gts.pkl",
            verbose=verbose,
        )
        view_indices = dataset.index.frame_indexmap[:, 1]
        scope_masks: dict[str, NDArray[np.bool_]] = {
            "AllViews": np.ones(len(dataset), dtype=np.bool_)
        }
        scope_masks.update(
            {
                f"View{view_index}": view_indices == view_index
                for view_index in range(_NUM_VIEWS)
            }
        )
        return ground_truth, scope_masks

    def evaluate(
        self,
        pred_pose: NDArray[np.float32],
        pred_shape: NDArray[np.float32],
        *,
        verbose: bool = True,
    ) -> dict[str, dict[str, float]]:
        """Compute static MANO metrics for each HO3Dv3-Mv camera scope.

        Parameters
        ----------
        pred_pose : numpy.ndarray
            Native-side MANO rotations in radians. Shape: (N, 16, 3).
        pred_shape : numpy.ndarray
            MANO shape coefficients. Shape: (N, 10).
        verbose : bool, default=True
            Whether MANO decoding and alignment show progress.

        Returns
        -------
        dict[str, dict[str, float]]
            Static RA/PA joint and vertex errors plus AUC@50 for all views and
            each fixed camera view. Distances are in millimetres.
        """
        ground_truth, scope_masks = self.collect_ground_truth(verbose=verbose)
        aligned = self.mano_evaluator.align_predictions(
            pred_pose, pred_shape, ground_truth, verbose=verbose
        )
        return {
            scope: compute_static_metrics(
                aligned,
                scope_mask,
                ground_truth.is_right,
                joint_auc_upper_threshold=_AUC_UPPER_THRESHOLD_MM,
                vertex_auc_upper_threshold=_AUC_UPPER_THRESHOLD_MM,
                verbose=False,
            )
            for scope, scope_mask in scope_masks.items()
        }
