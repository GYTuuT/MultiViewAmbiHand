"""Evaluate a complete PoseDynamics sampler export on one frame test dataset."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from functools import partial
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
    pose_sampler_evaluation_step,
)
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True, slots=True)
class EvaluationSettings:
    """Select the checkpoint, sampler sampling and runtime resources."""

    dataset: EvaluationDataset = "WildValidation"
    weights: Path = (
        PROJECT_PATH_MANAGER.repo_root
        / "checkpoints/PerViewMethods/AmbiHypoHandSwarm-VitBase"
        / "PoseSampler-261125150452/model_weights.pt"
    )
    model: PoseDynamicsModelConfig = field(
        default_factory=lambda: PoseDynamicsModelConfig(
            backbone_type="vit_base", flow_steps=3, memory_capacity=8
        )
    )
    data: FrameDataConfig = field(
        default_factory=lambda: FrameDataConfig(resolution=256, num_hypotheses=1)
    )
    num_pose_samples: int = 30
    sampling_seed: int = 0
    runtime: EvaluationRuntimeConfig = field(
        default_factory=lambda: EvaluationRuntimeConfig(
            device="cuda:0",
            precision="float32",
            batch_size=128,
            num_workers=4,
            seed=3407,
        )
    )


SETTINGS = EvaluationSettings()


def main(config: EvaluationSettings = SETTINGS) -> None:
    """Run the PoseDynamics sampler single-dataset evaluation."""
    dataset = build_frame_test_dataset(config.data, dataset=config.dataset)
    run_full_evaluation(
        model=build_pose_dynamics_model(config.model),
        weights=config.weights,
        dataset=dataset,
        evaluation_batch_fn=partial(
            pose_sampler_evaluation_step,
            num_pose_samples=config.num_pose_samples,
            sampling_seed=config.sampling_seed,
        ),
        separate_metric_sources=dataset.separate_metric_sources,
        runtime=config.runtime,
        description=(
            f"PoseDynamics sampler [{config.dataset}] (S={config.num_pose_samples})"
        ),
    )


if __name__ == "__main__":
    main()
