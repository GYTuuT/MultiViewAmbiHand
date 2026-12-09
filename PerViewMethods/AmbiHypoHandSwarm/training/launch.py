"""Launch one Swarm stage on the visible GPUs of this host."""

import os
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
from torch.distributed.run import main as torchrun

from common.modules.backbones import ViTPretrainedBackboneSource
from common.training.ddp_runner import TrainingRecipe, run_training

from ..feature_extractor import BackboneType
from .configs import (
    FrameDataConfig,
    HeatmapTransLossConfig,
    HeatmapTransModelConfig,
    MotionLossConfig,
    PoseDynamicsModelConfig,
    PoseSamplerLossConfig,
    PoseStage1LossConfig,
    TemporalDataConfig,
    TrainingConfig,
)
from .recipes import (
    SwarmStage,
    build_heatmap_trans_recipe,
    build_motion_recipe,
    build_pose_sampler_recipe,
    build_pose_stage1_recipe,
)
from .run_directories import (
    backbone_run_root,
    create_run_directory,
    select_export_run,
)

__all__ = [
    "launch_heatmap_trans_training",
    "launch_motion_training",
    "launch_pose_sampler_training",
    "launch_pose_stage1_training",
]


def _resolve_cuda_devices(cuda_devices: tuple[int, ...]) -> list[str]:
    if not cuda_devices:
        raise ValueError(
            "cuda_devices must not be empty; use None for all visible GPUs"
        )
    if len(set(cuda_devices)) != len(cuda_devices):
        raise ValueError("cuda_devices must not contain duplicates")

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        tokens = [str(index) for index in range(torch.cuda.device_count())]
    else:
        tokens = [token.strip() for token in visible.split(",") if token.strip()]
        visible_devices = torch.cuda.device_count()
        if len(tokens) != visible_devices:
            raise ValueError(
                f"CUDA_VISIBLE_DEVICES names {len(tokens)} entries but PyTorch "
                f"exposes {visible_devices} devices"
            )
    if any(index < 0 or index >= len(tokens) for index in cuda_devices):
        raise ValueError(
            f"cuda_devices {cuda_devices} is outside {len(tokens)} visible CUDA devices"
        )
    return [tokens[index] for index in cuda_devices]


def _run_local_torchrun(process_count: int) -> None:
    if process_count > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    torchrun(["--standalone", f"--nproc-per-node={process_count}", sys.argv[0]])


def _launch_training(
    stage: SwarmStage,
    *,
    run_root: Path | None,
    backbone: BackboneType,
    training: TrainingConfig,
    build_recipe: Callable[[Path | None], TrainingRecipe],
    resume_from_checkpoint: Path | None,
    stage1_directory: Path | None,
) -> None:
    run_root = run_root or backbone_run_root(backbone)
    if "LOCAL_RANK" not in os.environ and training.cuda_devices is not None:
        selected = _resolve_cuda_devices(training.cuda_devices)
        previous_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(selected)
            _run_local_torchrun(len(selected))
        finally:
            if previous_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous_visible
        return

    devices = torch.cuda.device_count()
    if devices > 1 and "LOCAL_RANK" not in os.environ:
        _run_local_torchrun(devices)
        return

    stage1_run = stage1_directory
    if resume_from_checkpoint is not None:
        output_directory = resume_from_checkpoint.parent.parent
    elif int(os.environ.get("RANK", "0")) == 0:
        if stage in ("pose_sampler", "motion") and stage1_run is None:
            stage1_run = select_export_run(run_root, "pose_stage1")
        output_directory = create_run_directory(run_root, stage)
    else:
        output_directory = run_root

    stage1_weights = None
    if resume_from_checkpoint is None and stage1_run is not None:
        stage1_weights = stage1_run / "model_weights.pt"

    run_training(
        partial(build_recipe, stage1_weights),
        output_directory=output_directory,
        num_epochs=training.num_epochs,
        updates_per_epoch=training.updates_per_epoch,
        warmup_epochs=training.warmup_epochs,
        log_every_n_updates=training.log_every_n_updates,
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        random_seed=training.random_seed,
        precision=(
            training.precision or ("bfloat16-mixed" if devices else "float32")
        ),
        gradient_accumulation_steps=training.gradient_accumulation_steps,
        maximum_gradient_norm=training.maximum_gradient_norm,
        exponential_moving_average_decay=(training.exponential_moving_average_decay),
        resume_from_checkpoint=resume_from_checkpoint,
    )


def launch_heatmap_trans_training(
    *,
    run_root: Path | None = None,
    resume_from_checkpoint: Path | None,
    pretrained_backbone_source: ViTPretrainedBackboneSource | None,
    training: TrainingConfig,
    model: HeatmapTransModelConfig,
    data: FrameDataConfig,
    loss: HeatmapTransLossConfig,
) -> None:
    """Launch HeatmapTrans with explicit training, model, data and loss settings.

    A ``run_root`` of ``None`` places the run in the run directory of
    ``model.backbone_type``.
    """
    resuming = resume_from_checkpoint is not None

    def build_recipe(_stage1_weights: Path | None) -> TrainingRecipe:
        return build_heatmap_trans_recipe(
            training=training,
            model=model,
            data=data,
            loss=loss,
            pretrained_backbone_source=pretrained_backbone_source,
            resuming=resuming,
        )

    _launch_training(
        "heatmap_trans",
        run_root=run_root,
        backbone=model.backbone_type,
        training=training,
        build_recipe=build_recipe,
        resume_from_checkpoint=resume_from_checkpoint,
        stage1_directory=None,
    )


def launch_pose_stage1_training(
    *,
    run_root: Path | None = None,
    resume_from_checkpoint: Path | None,
    pretrained_backbone_source: ViTPretrainedBackboneSource | None,
    training: TrainingConfig,
    model: PoseDynamicsModelConfig,
    data: FrameDataConfig,
    loss: PoseStage1LossConfig,
) -> None:
    """Launch PoseDynamics Stage 1 with frame supervision.

    A ``run_root`` of ``None`` places the run in the run directory of
    ``model.backbone_type``.
    """
    resuming = resume_from_checkpoint is not None

    def build_recipe(_stage1_weights: Path | None) -> TrainingRecipe:
        return build_pose_stage1_recipe(
            training=training,
            model=model,
            data=data,
            loss=loss,
            pretrained_backbone_source=pretrained_backbone_source,
            resuming=resuming,
        )

    _launch_training(
        "pose_stage1",
        run_root=run_root,
        backbone=model.backbone_type,
        training=training,
        build_recipe=build_recipe,
        resume_from_checkpoint=resume_from_checkpoint,
        stage1_directory=None,
    )


def launch_pose_sampler_training(
    *,
    run_root: Path | None = None,
    resume_from_checkpoint: Path | None,
    stage1_directory: Path | None,
    training: TrainingConfig,
    model: PoseDynamicsModelConfig,
    data: FrameDataConfig,
    loss: PoseSamplerLossConfig,
) -> None:
    """Launch the sampler branch on one frozen Stage 1 export.

    A ``run_root`` of ``None`` places the run in the run directory of
    ``model.backbone_type``.
    """
    resuming = resume_from_checkpoint is not None

    def build_recipe(stage1_weights: Path | None) -> TrainingRecipe:
        return build_pose_sampler_recipe(
            training=training,
            model=model,
            data=data,
            loss=loss,
            stage1_weights=stage1_weights,
            resuming=resuming,
        )

    _launch_training(
        "pose_sampler",
        run_root=run_root,
        backbone=model.backbone_type,
        training=training,
        build_recipe=build_recipe,
        resume_from_checkpoint=resume_from_checkpoint,
        stage1_directory=stage1_directory,
    )


def launch_motion_training(
    *,
    run_root: Path | None = None,
    resume_from_checkpoint: Path | None,
    stage1_directory: Path | None,
    training: TrainingConfig,
    model: PoseDynamicsModelConfig,
    data: TemporalDataConfig,
    loss: MotionLossConfig,
) -> None:
    """Launch the Motion branch on one frozen Stage 1 export.

    A ``run_root`` of ``None`` places the run in the run directory of
    ``model.backbone_type``.
    """
    resuming = resume_from_checkpoint is not None

    def build_recipe(stage1_weights: Path | None) -> TrainingRecipe:
        return build_motion_recipe(
            training=training,
            model=model,
            data=data,
            loss=loss,
            stage1_weights=stage1_weights,
            resuming=resuming,
        )

    _launch_training(
        "motion",
        run_root=run_root,
        backbone=model.backbone_type,
        training=training,
        build_recipe=build_recipe,
        resume_from_checkpoint=resume_from_checkpoint,
        stage1_directory=stage1_directory,
    )
