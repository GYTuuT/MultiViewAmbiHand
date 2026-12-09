"""Evaluate a complete PoseDynamics Stage 1 export on one frame test dataset."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, os.getcwd())

from PerViewMethods.AmbiHypoHandSwarm.scripts.evaluate._runner import (
    EvaluationDataset,
    EvaluationRuntimeConfig,
    build_frame_test_dataset,
    build_pose_dynamics_model,
    run_full_evaluation,
)
from PerViewMethods.AmbiHypoHandSwarm.training.configs import (
    FrameDataConfig,
    PoseDynamicsModelConfig,
)
from PerViewMethods.AmbiHypoHandSwarm.training.steps import (
    pose_stage1_evaluation_step,
)
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True, slots=True)
class EvaluationSettings:
    """Select the checkpoint, model, test dataset and runtime resources."""

    dataset: EvaluationDataset = "DexYCB"
    weights: Path = (
        PROJECT_PATH_MANAGER.repo_root
        / "checkpoints/PerViewMethods/AmbiHypoHandSwarm-VitBase"
        / "PoseStage1-261124193342/model_weights.pt"
    )
    model: PoseDynamicsModelConfig = field(
        default_factory=lambda: PoseDynamicsModelConfig(
            backbone_type="vit_base", memory_capacity=8
        )
    )
    data: FrameDataConfig = field(
        default_factory=lambda: FrameDataConfig(resolution=256, num_hypotheses=1)
    )
    runtime: EvaluationRuntimeConfig = field(
        default_factory=lambda: EvaluationRuntimeConfig(
            device="cuda:0",
            precision="float32",
            batch_size=96,
            num_workers=4,
            seed=3407,
        )
    )


SETTINGS = EvaluationSettings()


def main(config: EvaluationSettings = SETTINGS) -> None:
    """Run the PoseDynamics Stage 1 single-dataset evaluation."""
    dataset = build_frame_test_dataset(config.data, dataset=config.dataset)
    run_full_evaluation(
        model=build_pose_dynamics_model(config.model),
        weights=config.weights,
        dataset=dataset,
        evaluation_batch_fn=pose_stage1_evaluation_step,
        separate_metric_sources=dataset.separate_metric_sources,
        runtime=config.runtime,
        description=f"PoseDynamics Stage 1 [{config.dataset}]",
    )


if __name__ == "__main__":
    main()
