"""Evaluate a complete HeatmapTrans export on one frame test dataset."""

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
    build_heatmap_trans_model,
    run_full_evaluation,
)
from PerViewMethods.AmbiHypoHandSwarm.training.configs import (
    FrameDataConfig,
    HeatmapTransModelConfig,
)
from PerViewMethods.AmbiHypoHandSwarm.training.steps import (
    heatmap_trans_evaluation_step,
)
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True, slots=True)
class EvaluationSettings:
    """Select the checkpoint, model, test dataset and runtime resources."""

    dataset: EvaluationDataset = "WildValidation"
    weights: Path = (
        PROJECT_PATH_MANAGER.repo_root
        / "checkpoints/PerViewMethods/AmbiHypoHandSwarm-VitBase"
        / "HeatmapTrans-261125200312/model_weights.pt"
    )
    model: HeatmapTransModelConfig = field(
        default_factory=lambda: HeatmapTransModelConfig(backbone_type="vit_base")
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
    """Run the HeatmapTrans single-dataset evaluation."""
    dataset = build_frame_test_dataset(config.data, dataset=config.dataset)
    run_full_evaluation(
        model=build_heatmap_trans_model(config.model),
        weights=config.weights,
        dataset=dataset,
        evaluation_batch_fn=heatmap_trans_evaluation_step,
        separate_metric_sources=dataset.separate_metric_sources,
        runtime=config.runtime,
        description=f"HeatmapTrans [{config.dataset}]",
    )


if __name__ == "__main__":
    main()
