"""Dataset-neutral MANO prediction evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from common.kinematics import RotMatrixManolayer
from ProjectPathManager import PROJECT_PATH_MANAGER

from .formatting import print_metrics
from .geometry import AlignedData, decode_mano, make_alignment
from .ground_truth import GroundTruthData
from .metrics import (
    compute_dynamic_metrics,
    compute_metrics_sequence,
    compute_static_metrics,
    perform_minimal_evaluation,
)
from .occlusion import (
    SampleOcclusion,
    SequenceOcclusion,
    compute_sample_occlusion_metrics,
    compute_sequence_occlusion_metrics,
)

__all__ = ["DEFAULT_CACHE_DIR", "DEFAULT_MANO_MODEL_PATH", "ManoEvaluator"]

DEFAULT_CACHE_DIR = PROJECT_PATH_MANAGER.repo_root / "data" / ".asset"
DEFAULT_MANO_MODEL_PATH = PROJECT_PATH_MANAGER.mano_model_dir


class ManoEvaluator:
    """Evaluate dataset-aligned MANO predictions against explicit ground truth.

    Parameters
    ----------
    mano_model_path : pathlib.Path
        Directory containing left and right MANO model files.

    Prediction and GT decoding use the manopth fingertip convention on both sides.
    """

    def __init__(self, mano_model_path: Path = DEFAULT_MANO_MODEL_PATH) -> None:
        self.left_mano = RotMatrixManolayer(
            str(mano_model_path), "left", finger_tips_mode="manopth"
        )
        self.right_mano = RotMatrixManolayer(
            str(mano_model_path), "right", finger_tips_mode="manopth"
        )

    def align_predictions(
        self,
        pred_pose: NDArray[np.float32],
        pred_shape: NDArray[np.float32],
        ground_truth: GroundTruthData,
        *,
        verbose: bool = True,
    ) -> AlignedData:
        """Decode and align predictions to dataset-provided hand geometry."""
        self._validate_predictions(
            pred_pose, pred_shape, len(ground_truth.joints_3d)
        )
        pred_joints, pred_vertices = decode_mano(
            ground_truth.is_right,
            pred_pose,
            pred_shape,
            self.left_mano,
            self.right_mano,
            verbose=verbose,
        )
        return make_alignment(
            pred_joints,
            ground_truth.joints_3d,
            pred_vertices,
            ground_truth.vertices_3d,
            verbose=verbose,
        )

    def evaluate(
        self,
        pred_pose: NDArray[np.float32],
        pred_shape: NDArray[np.float32],
        ground_truth: GroundTruthData,
        *,
        minimal: bool = False,
        include_static: bool = True,
        include_dynamic: bool = True,
        sample_occlusion: SampleOcclusion | None = None,
        sequence_occlusion: SequenceOcclusion | None = None,
        joint_auc_upper_threshold: float = 20.0,
        vertex_auc_upper_threshold: float = 20.0,
        verbose: bool = True,
    ) -> dict[str, float]:
        """Compute requested metric families for one aligned prediction batch.

        Occlusion metrics are computed only when their explicit annotations are
        provided. Dynamic and sequence-wise metrics require sequence indices.
        ``joint_auc_upper_threshold`` and ``vertex_auc_upper_threshold`` control
        their respective PCK integration ranges in millimeters.
        """
        self._validate_predictions(
            pred_pose, pred_shape, len(ground_truth.joints_3d)
        )
        pred_joints, pred_vertices = decode_mano(
            ground_truth.is_right,
            pred_pose,
            pred_shape,
            self.left_mano,
            self.right_mano,
            verbose=verbose,
        )
        if minimal:
            return perform_minimal_evaluation(
                pred_joints,
                ground_truth.joints_3d,
                ground_truth.valid,
                ground_truth.is_right,
                verbose=verbose,
            )

        aligned = make_alignment(
            pred_joints,
            ground_truth.joints_3d,
            pred_vertices,
            ground_truth.vertices_3d,
            verbose=verbose,
        )
        metrics: dict[str, float] = {}
        if include_static:
            metrics.update(
                compute_static_metrics(
                    aligned,
                    ground_truth.valid,
                    ground_truth.is_right,
                    verbose=verbose,
                    joint_auc_upper_threshold=joint_auc_upper_threshold,
                    vertex_auc_upper_threshold=vertex_auc_upper_threshold,
                )
            )
        if include_dynamic:
            sequence_indices = self._require_sequence_indices(ground_truth)
            metrics.update(
                compute_dynamic_metrics(
                    aligned,
                    list(sequence_indices),
                    ground_truth.valid,
                    ground_truth.is_right,
                    verbose=verbose,
                )
            )
        if sample_occlusion is not None:
            metrics.update(
                compute_sample_occlusion_metrics(
                    aligned, ground_truth.valid, sample_occlusion
                )
            )
        if sequence_occlusion is not None:
            metrics.update(
                compute_sequence_occlusion_metrics(
                    aligned,
                    self._require_sequence_indices(ground_truth),
                    ground_truth.valid,
                    sequence_occlusion,
                )
            )
        if verbose:
            print_metrics(metrics)
        return {name: float(value) for name, value in metrics.items()}

    def evaluate_sequences(
        self,
        pred_pose: NDArray[np.float32],
        pred_shape: NDArray[np.float32],
        ground_truth: GroundTruthData,
        sequence_ordinals: list[int],
        *,
        verbose: bool = True,
    ) -> dict[str, float]:
        """Evaluate an explicit subset of complete dataset sequences."""
        aligned = self.align_predictions(
            pred_pose, pred_shape, ground_truth, verbose=verbose
        )
        return compute_metrics_sequence(
            aligned,
            sequence_ordinals,
            list(self._require_sequence_indices(ground_truth)),
            ground_truth.valid,
            verbose=verbose,
        )

    @staticmethod
    def _validate_predictions(
        pred_pose: NDArray[np.float32],
        pred_shape: NDArray[np.float32],
        expected_length: int,
    ) -> None:
        if pred_pose.shape != (expected_length, 16, 3):
            raise ValueError(
                f"pred_pose must have shape ({expected_length}, 16, 3), "
                f"got {pred_pose.shape}"
            )
        if pred_shape.shape != (expected_length, 10):
            raise ValueError(
                f"pred_shape must have shape ({expected_length}, 10), "
                f"got {pred_shape.shape}"
            )

    @staticmethod
    def _require_sequence_indices(
        ground_truth: GroundTruthData,
    ) -> tuple[NDArray[np.int64], ...]:
        if ground_truth.sequence_indices is None:
            raise ValueError("This metric requires dataset sequence indices")
        return ground_truth.sequence_indices
