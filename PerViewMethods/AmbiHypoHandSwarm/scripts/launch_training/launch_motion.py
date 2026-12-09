"""Train the PoseDynamics Motion stage on this host's visible GPUs."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, os.getcwd())

from PerViewMethods.AmbiHypoHandSwarm.training.configs import (
    MotionLossConfig,
    PoseDynamicsModelConfig,
    TemporalDataConfig,
    TrainingConfig,
)
from PerViewMethods.AmbiHypoHandSwarm.training.launch import launch_motion_training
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
            cuda_devices=(0, 1),
            per_process_batch_size=24,
            num_epochs=10,
            updates_per_epoch=5_000,
            learning_rate=1e-4,
            num_workers=12,
            precision="bfloat16-mixed",
        )
    )
    model: PoseDynamicsModelConfig = field(
        default_factory=lambda: PoseDynamicsModelConfig(backbone_type="vit_base")
    )
    data: TemporalDataConfig = field(
        default_factory=lambda: TemporalDataConfig(
            chunk_size=19,
            resolution=256,
            num_hypotheses=1,
            reverse_probability=0.2,
            history_shortening_probability=0.25,
            window_shift_radius=8,
            stride_probability=0.1,
            stride_min_fps=5.0,
        )
    )
    loss: MotionLossConfig = field(default_factory=MotionLossConfig)


def launch_motion(config: RunConfig | None = None) -> None:
    """Launch the Motion branch from the typed stage configuration."""
    config = config or RunConfig()
    launch_motion_training(
        run_root=config.run_root,
        resume_from_checkpoint=config.resume_from_checkpoint,
        stage1_directory=config.stage1_directory,
        training=config.training,
        model=config.model,
        data=config.data,
        loss=config.loss,
    )


if __name__ == "__main__":
    launch_motion()
