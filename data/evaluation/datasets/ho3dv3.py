"""HO3Dv3 direct-prediction evaluation interface."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.utils import compute_points_fscore, compute_points_pck_auc
from ProjectPathManager import PROJECT_PATH_MANAGER

from ...HO3Dv3.dataset_frame import Ho3dv3EvalFrameDataset
from ..evaluator import DEFAULT_MANO_MODEL_PATH, ManoEvaluator
from ..ground_truth import GroundTruthData

__all__ = ["HO3Dv3Evaluator"]


class HO3Dv3Evaluator:
    """Evaluate dataset-ordered HO3Dv3 MANO predictions with manopth fingertips."""

    def __init__(
        self,
        *,
        resolution: int = 256,
        mano_model_path: Path = DEFAULT_MANO_MODEL_PATH,
    ) -> None:
        self.resolution = int(resolution)
        self.mano_evaluator = ManoEvaluator(mano_model_path)

    def collect_ground_truth(self, *, verbose: bool = True) -> GroundTruthData:
        """Use official geometry with manopth tips sampled from the GT mesh.

        This split supplies no GT MANO parameters. Its sixteen non-tip joints
        remain official annotations; only the five mesh vertex tips change.
        """
        dataset = Ho3dv3EvalFrameDataset(
            data_dir=str(PROJECT_PATH_MANAGER.ho3dv3.root),
            mode="evaluation",
            resolution=self.resolution,
        )
        loader = DataLoader(
            dataset, batch_size=32, shuffle=False, num_workers=6, drop_last=False
        )
        joints: list[NDArray[np.float32]] = []
        vertices: list[NDArray[np.float32]] = []
        valid: list[NDArray[np.bool_]] = []
        is_right: list[NDArray[np.bool_]] = []
        for batch in tqdm(loader, disable=not verbose, ascii=True):
            target_joints = batch["joint3d"].clone()
            for right, layer in (
                (False, self.mano_evaluator.left_mano),
                (True, self.mano_evaluator.right_mano),
            ):
                rows = batch["is_right"].bool() == right
                side_joints = target_joints[rows]
                side_joints[:, [4, 8, 12, 16, 20]] = batch["vert3d"][rows][
                    :, layer.fingertip_vertex_idx
                ]
                target_joints[rows] = side_joints
            joints.append(target_joints.numpy().astype(np.float32))
            vertices.append(batch["vert3d"].numpy().astype(np.float32))
            valid.append(batch["hand_supervision_valid"].numpy().astype(np.bool_))
            is_right.append(batch["is_right"].numpy().astype(np.bool_))
        sequence_indices = tuple(
            np.asarray(indices, dtype=np.int64)
            for indices in dataset.sequence_frame_indices()
        )
        return GroundTruthData(
            joints_3d=np.concatenate(joints),
            vertices_3d=np.concatenate(vertices),
            valid=np.concatenate(valid),
            is_right=np.concatenate(is_right),
            sequence_indices=sequence_indices,
        )

    def evaluate(
        self,
        pred_pose: NDArray[np.float32],
        pred_shape: NDArray[np.float32],
        *,
        include_sample_occlusion: bool = False,
        sequence_occlusion_path: Path | None = None,
        verbose: bool = True,
    ) -> dict[str, float]:
        """Evaluate predictions with the existing HO3Dv3 metric protocol."""
        if include_sample_occlusion or sequence_occlusion_path is not None:
            raise ValueError("HO3Dv3Evaluator does not expose occlusion annotations")
        ground_truth = self.collect_ground_truth(verbose=verbose)
        aligned = self.mano_evaluator.align_predictions(
            pred_pose, pred_shape, ground_truth, verbose=verbose
        )
        metrics = {
            "RA-JPE": float(
                np.linalg.norm(aligned.ra_j3d - aligned.gt_j3d, axis=-1).mean()
            ),
            "PA-JPE": float(
                np.linalg.norm(aligned.pa_j3d - aligned.gt_j3d, axis=-1).mean()
            ),
            "RA-VPE": float(
                np.linalg.norm(aligned.ra_v3d - aligned.gt_v3d, axis=-1).mean()
            ),
            "PA-VPE": float(
                np.linalg.norm(aligned.pa_v3d - aligned.gt_v3d, axis=-1).mean()
            ),
            "RA-AUC": float(
                compute_points_pck_auc(
                    aligned.ra_j3d, aligned.gt_j3d, align_root=False
                )
            ),
            "PA-AUC": float(
                compute_points_pck_auc(
                    aligned.pa_j3d, aligned.gt_j3d, align_root=False
                )
            ),
            "PA-FScore@5mm": float(
                compute_points_fscore(
                    aligned.pa_v3d,
                    aligned.gt_v3d,
                    threshold=5.0,
                    batch_size=10,
                    verbose=verbose,
                )[0]
            ),
            "PA-FScore@15mm": float(
                compute_points_fscore(
                    aligned.pa_v3d,
                    aligned.gt_v3d,
                    threshold=15.0,
                    batch_size=10,
                    verbose=verbose,
                )[0]
            ),
        }
        return metrics
