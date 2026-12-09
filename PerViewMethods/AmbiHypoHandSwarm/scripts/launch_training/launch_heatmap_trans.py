"""Train the HeatmapTrans stage on this host's visible GPUs."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, os.getcwd())

from common.modules.backbones import ViTPretrainedBackboneSource

from PerViewMethods.AmbiHypoHandSwarm.training.configs import (
    FrameDataConfig,
    HeatmapTransLossConfig,
    HeatmapTransModelConfig,
    TrainingConfig,
)
from PerViewMethods.AmbiHypoHandSwarm.training.launch import (
    launch_heatmap_trans_training,
)


@dataclass(frozen=True, slots=True)
class RunConfig:
    run_root: Path | None = None
    resume_from_checkpoint: Path | None = None
    pretrained_backbone_source: ViTPretrainedBackboneSource | None = "dinov3"
    training: TrainingConfig = field(
        default_factory=lambda: TrainingConfig(
            cuda_devices=(2, 3),
            per_process_batch_size=96,
            num_epochs=15,
            updates_per_epoch=10_000,
            learning_rate=1e-4,
            num_workers=6,
            precision="bfloat16-mixed",
        )
    )
    model: HeatmapTransModelConfig = field(
        default_factory=lambda: HeatmapTransModelConfig(backbone_type="vit_base")
    )
    data: FrameDataConfig = field(
        default_factory=lambda: FrameDataConfig(resolution=256, num_hypotheses=1)
    )
    loss: HeatmapTransLossConfig = field(default_factory=HeatmapTransLossConfig)


def launch_heatmap_trans(config: RunConfig | None = None) -> None:
    """Launch HeatmapTrans from the typed stage configuration."""
    config = config or RunConfig()
    launch_heatmap_trans_training(
        run_root=config.run_root,
        resume_from_checkpoint=config.resume_from_checkpoint,
        pretrained_backbone_source=config.pretrained_backbone_source,
        training=config.training,
        model=config.model,
        data=config.data,
        loss=config.loss,
    )


if __name__ == "__main__":
    launch_heatmap_trans()
