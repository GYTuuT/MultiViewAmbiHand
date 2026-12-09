"""Train the PoseDynamics pose sampler stage on this host's visible GPUs."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, os.getcwd())

from PerViewMethods.AmbiHypoHandSwarm.training.configs import (
    FrameDataConfig,
    PoseDynamicsModelConfig,
    PoseSamplerLossConfig,
    TrainingConfig,
)
from PerViewMethods.AmbiHypoHandSwarm.training.launch import (
    launch_pose_sampler_training,
)
from PerViewMethods.AmbiHypoHandSwarm.training.run_directories import (
    backbone_run_root,
)


@dataclass(frozen=True, slots=True)
class RunConfig:
    run_root: Path | None = None
    resume_from_checkpoint: Path | None = None
    stage1_directory: Path | None = (
        backbone_run_root("vit_base") / "PoseStage1-261124193342"
    )
    training: TrainingConfig = field(
        default_factory=lambda: TrainingConfig(
            cuda_devices=(2, 3),
            per_process_batch_size=128,
            num_epochs=10,
            updates_per_epoch=5_000,
            learning_rate=1e-4,
            num_workers=6,
            precision="bfloat16-mixed",
        )
    )
    model: PoseDynamicsModelConfig = field(
        default_factory=lambda: PoseDynamicsModelConfig(
            backbone_type="vit_base", flow_steps=3
        )
    )
    data: FrameDataConfig = field(
        default_factory=lambda: FrameDataConfig(resolution=256, num_hypotheses=30)
    )
    loss: PoseSamplerLossConfig = field(default_factory=PoseSamplerLossConfig)


def launch_pose_sampler(config: RunConfig | None = None) -> None:
    """Launch the sampler branch from the typed stage configuration."""
    config = config or RunConfig()
    launch_pose_sampler_training(
        run_root=config.run_root,
        resume_from_checkpoint=config.resume_from_checkpoint,
        stage1_directory=config.stage1_directory,
        training=config.training,
        model=config.model,
        data=config.data,
        loss=config.loss,
    )


if __name__ == "__main__":
    launch_pose_sampler()
