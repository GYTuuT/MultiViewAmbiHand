"""Evaluate a complete PoseDynamics Motion export on one temporal test dataset."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, os.getcwd())

from PerViewMethods.AmbiHypoHandSwarm.scripts.evaluate._runner import (
    EvaluationDataset,
    EvaluationRuntimeConfig,
    build_pose_dynamics_model,
    build_temporal_test_dataset,
    run_full_evaluation,
)
from PerViewMethods.AmbiHypoHandSwarm.training.configs import (
    PoseDynamicsModelConfig,
    TemporalDataConfig,
)
from PerViewMethods.AmbiHypoHandSwarm.training.steps import motion_evaluation_step
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True, slots=True)
class EvaluationSettings:
    """Select the checkpoint, temporal dataset and runtime resources."""

    dataset: EvaluationDataset = "DexYCB"
    weights: Path = (
        PROJECT_PATH_MANAGER.repo_root
        / "checkpoints/PerViewMethods/AmbiHypoHandSwarm-VitBase"
        / "Motion-261125212508/model_weights.pt"
    )
    model: PoseDynamicsModelConfig = field(
        default_factory=lambda: PoseDynamicsModelConfig(
            backbone_type="vit_base", memory_capacity=9
        )
    )
    data: TemporalDataConfig = field(
        default_factory=lambda: TemporalDataConfig(
            chunk_size=19, resolution=256, num_hypotheses=1
        )
    )
    runtime: EvaluationRuntimeConfig = field(
        default_factory=lambda: EvaluationRuntimeConfig(
            device="cuda:0",
            precision="float32",
            batch_size=16,
            num_workers=4,
            seed=3407,
        )
    )


SETTINGS = EvaluationSettings()


def main(config: EvaluationSettings = SETTINGS) -> None:
    """Run the PoseDynamics Motion single-dataset evaluation."""
    dataset = build_temporal_test_dataset(
        config.data,
        dataset=config.dataset,
        memory_capacity=config.model.memory_capacity,
    )
    run_full_evaluation(
        model=build_pose_dynamics_model(config.model),
        weights=config.weights,
        dataset=dataset,
        evaluation_batch_fn=motion_evaluation_step,
        separate_metric_sources=dataset.separate_metric_sources,
        runtime=config.runtime,
        description=f"PoseDynamics Motion [{config.dataset}]",
    )


if __name__ == "__main__":
    main()
