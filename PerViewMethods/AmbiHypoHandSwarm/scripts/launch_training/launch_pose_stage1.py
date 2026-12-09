"""Train the PoseDynamics Stage 1 stage on this host's visible GPUs."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, os.getcwd())

from common.modules.backbones import ViTPretrainedBackboneSource

from PerViewMethods.AmbiHypoHandSwarm.training.configs import (
    FrameDataConfig,
    PoseDynamicsModelConfig,
    PoseStage1LossConfig,
    TrainingConfig,
)
from PerViewMethods.AmbiHypoHandSwarm.training.launch import (
    launch_pose_stage1_training,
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
            num_workers=4,
            precision="bfloat16-mixed",
        )
    )
    model: PoseDynamicsModelConfig = field(
        default_factory=lambda: PoseDynamicsModelConfig(backbone_type="vit_base")
    )
    data: FrameDataConfig = field(
        default_factory=lambda: FrameDataConfig(resolution=256, num_hypotheses=1)
    )
    loss: PoseStage1LossConfig = field(default_factory=PoseStage1LossConfig)


def launch_pose_stage1(config: RunConfig | None = None) -> None:
    """Launch PoseDynamics Stage 1 from the typed stage configuration."""
    config = config or RunConfig()
    launch_pose_stage1_training(
        run_root=config.run_root,
        resume_from_checkpoint=config.resume_from_checkpoint,
        pretrained_backbone_source=config.pretrained_backbone_source,
        training=config.training,
        model=config.model,
        data=config.data,
        loss=config.loss,
    )


if __name__ == "__main__":
    launch_pose_stage1()
