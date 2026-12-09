"""OakInk direct-prediction evaluation under the native hand-slot protocol."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ProjectPathManager import PROJECT_PATH_MANAGER

from ...OakInk.dataset_frame import OakInkFrameDataset
from ..evaluator import DEFAULT_CACHE_DIR, DEFAULT_MANO_MODEL_PATH, ManoEvaluator
from ..ground_truth import GroundTruthData, collect_frame_mano_ground_truth
from ..metrics import compute_static_metrics

__all__ = ["OakInkEvaluator"]

_AUC_UPPER_THRESHOLD_MM = 20.0


class OakInkEvaluator:
    """Evaluate native OakInk MANO predictions by hand-count scope.

    OakInk stores one or two independent hand slots per leaf frame, while model
    inference consumes one pseudo-frame per present slot. This evaluator rebuilds
    that native pseudo-frame order, so submitted MANO rows remain aligned with
    GT hand count. It reports static geometry only because OakInk has no
    joint-visibility annotation or verified temporal physical-hand tracks.

    Ground truth is served through one dataset-keyed cache file,
    ``OakInk_gts.pkl`` under ``cache_dir``: an existing cache is loaded
    directly, and a missing cache is collected from the configured test view
    and written. Changing GT-membership parameters (annotation path, split
    protocol or directory, or decimation) therefore requires deleting the cache
    file so the next run rebuilds it.

    Parameters
    ----------
    data_dir : pathlib.Path, default=PROJECT_PATH_MANAGER.oakink.root
        OakInk dataset root.
    dataset_params : collections.abc.Mapping[str, typing.Any] | None, default=None
        Frame-dataset overrides shared with inference. Split protocol, annotation
        path, split directory, and decimation control GT membership. Native
        handedness and one repeated hypothesis are imposed for evaluation.
    cache_dir : pathlib.Path, default=DEFAULT_CACHE_DIR
        Directory holding the shared OakInk GT cache file.
    mano_model_path : pathlib.Path, default=DEFAULT_MANO_MODEL_PATH
        Directory containing native left and right MANO models.
    """

    def __init__(
        self,
        *,
        data_dir: Path = PROJECT_PATH_MANAGER.oakink.root,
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
        """Collect the OakInk test view and its hand-count reporting scopes.

        Returns
        -------
        tuple[GroundTruthData, dict[str, numpy.ndarray]]
            Native static geometry plus row-aligned masks for overall, single-
            hand, and dual-hand reports.
        """
        dataset_params = dict(self.dataset_params)
        dataset_params["flip_left_hand"] = False
        dataset_params["num_hypotheses"] = 1
        dataset = OakInkFrameDataset(
            data_dir=self.data_dir, mode="test", **dataset_params
        )
        ground_truth = collect_frame_mano_ground_truth(
            dataset,
            left_mano=self.mano_evaluator.left_mano,
            right_mano=self.mano_evaluator.right_mano,
            cache_path=self.cache_dir / "OakInk_gts.pkl",
            verbose=verbose,
        )
        sample_indices = dataset.pseudo_frame_table[:, 0]
        hand_counts = dataset.index.frame_hand_mask[sample_indices].sum(axis=1)
        return ground_truth, {
            "Overall": np.ones(len(dataset), dtype=np.bool_),
            "SingleHand": hand_counts == 1,
            "DualHand": hand_counts == 2,
        }

    def evaluate(
        self,
        pred_pose: NDArray[np.float32],
        pred_shape: NDArray[np.float32],
        *,
        verbose: bool = True,
    ) -> dict[str, dict[str, float]]:
        """Compute static MANO metrics for each OakInk hand-count scope.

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
            Static RA/PA joint and vertex errors plus AUC@20 for every reporting
            scope. Distances are in millimetres.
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
