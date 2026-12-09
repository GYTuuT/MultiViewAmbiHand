"""Assemble each Swarm stage from typed launch settings."""

from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LRScheduler

from common.modules.backbones import ViTPretrainedBackboneSource
from common.training.ddp_runner import (
    DataLoaderConfig,
    EvaluationPhase,
    EvaluationBatchOutput,
    TrainingPhase,
    TrainingRecipe,
    TrainingBatchOutput,
)
from common.training.optimizer import create_layerwise_adamw
from data.MIXTURE import FrameMixtureDataset, TemporalMixtureDataset
from data.MIXTURE.evaluation import (
    SourceLabeledTestMixture,
    split_evaluation_step_by_source,
)
from data.MIXTURE.recipe import FRAME_RECIPE, TEMPORAL_RECIPE

from ..factory import create_heatmap_trans, create_pose_dynamics
from ..HeatmapTrans import HeatmapTrans
from ..PoseDynamics import PoseDynamics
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
from .schedule import ScheduledMotionStep
from .steps import (
    heatmap_trans_evaluation_step,
    heatmap_trans_training_step,
    motion_evaluation_step,
    pose_sampler_evaluation_step,
    pose_sampler_training_step,
    pose_stage1_evaluation_step,
    pose_stage1_training_step,
)

SwarmStage = Literal["heatmap_trans", "pose_stage1", "pose_sampler", "motion"]

__all__ = [
    "SwarmStage",
    "build_heatmap_trans_recipe",
    "build_motion_recipe",
    "build_pose_sampler_recipe",
    "build_pose_stage1_recipe",
    "create_optimizer",
]


def create_optimizer(
    model: nn.Module,
    *,
    learning_rate: float,
    weight_decay: float,
    layerwise_decay_factor: float,
) -> AdamW:
    """Use DINOv3 depth groups and exempt learned tokens and role queries from decay."""
    if isinstance(model, HeatmapTrans):
        extractor = model.extractor
        prefix = "extractor.backbone."
    else:
        extractor = cast(PoseDynamics, model).frame_pose.extractor
        prefix = "frame_pose.extractor.backbone."
    return create_layerwise_adamw(
        model,
        backbone_prefix=prefix,
        num_blocks=len(extractor.backbone.blocks),
        no_decay_name_parts={
            "cls_token",
            "mask_token",
            "storage_tokens",
            "query",
            "queries",
            "roles",
        },
        base_learning_rate=learning_rate,
        weight_decay=weight_decay,
        layerwise_decay_factor=layerwise_decay_factor,
    )


def _create_pose_dynamics(
    model: PoseDynamicsModelConfig,
    *,
    freeze_backbone: bool,
    pretrained_backbone_source: ViTPretrainedBackboneSource | None,
) -> PoseDynamics:
    return create_pose_dynamics(
        backbone_type=model.backbone_type,
        pretrained_backbone_source=pretrained_backbone_source,
        freeze_backbone=freeze_backbone,
        feature_layer_ids=model.feature_layer_ids,
        heatmap_dim=model.heatmap_dim,
        heatmap_scale=model.heatmap_scale,
        upsample_mode=model.upsample_mode,
        heatmap_edge_mode=model.heatmap_edge_mode,
        query_dim=model.query_dim,
        query_heads=model.query_heads,
        query_layers=model.query_layers,
        query_ffn_dim=model.query_ffn_dim,
        frame_head_dim=model.frame_head_dim,
        reference_length_m=model.reference_length_m,
        threshold_ratio=model.threshold_ratio,
        evidence_dim=model.evidence_dim,
        evidence_heads=model.evidence_heads,
        evidence_layers=model.evidence_layers,
        evidence_ffn_dim=model.evidence_ffn_dim,
        flow_hidden_dim=model.flow_hidden_dim,
        flow_time_dim=model.flow_time_dim,
        flow_layers=model.flow_layers,
        flow_steps=model.flow_steps,
        flow_method=model.flow_method,
        target_rotvec_noise_std=model.target_rotvec_noise_std,
        motion_dim=model.motion_dim,
        motion_heads=model.motion_heads,
        motion_ffn_dim=model.motion_ffn_dim,
        motion_head_dim=model.motion_head_dim,
        memory_capacity=model.memory_capacity,
        memory_layers=model.memory_layers,
        pair_layers=model.pair_layers,
    )


def _create_heatmap_trans(
    model: HeatmapTransModelConfig,
    *,
    pretrained_backbone_source: ViTPretrainedBackboneSource | None,
) -> HeatmapTrans:
    return create_heatmap_trans(
        backbone_type=model.backbone_type,
        pretrained_backbone_source=pretrained_backbone_source,
        freeze_backbone=False,
        feature_layer_ids=model.feature_layer_ids,
        heatmap_dim=model.heatmap_dim,
        heatmap_scale=model.heatmap_scale,
        upsample_mode=model.upsample_mode,
        heatmap_edge_mode=model.heatmap_edge_mode,
        heatmap_decode_backend=model.heatmap_decode_backend,
        depth_dim=model.depth_dim,
        depth_heads=model.depth_heads,
        depth_layers_per_level=model.depth_layers_per_level,
        depth_ffn_expansion=model.depth_ffn_expansion,
        depth_hidden_dim=model.depth_hidden_dim,
        reference_area_m2=model.reference_area_m2,
        log_scale=model.log_scale,
    )


def _load_stage1_weights(model: PoseDynamics, stage1_weights: Path | None) -> Path:
    if dist.is_initialized():
        paths: list[str | None] = [
            str(stage1_weights) if stage1_weights is not None else None
        ]
        dist.broadcast_object_list(paths, src=0)
        stage1_weights = Path(cast(str, paths[0]))
    stage1_weights = cast(Path, stage1_weights)
    model.load_state_dict(
        torch.load(stage1_weights, map_location="cpu", weights_only=True),
        strict=True,
    )
    return stage1_weights


def _training_epoch_size(training: TrainingConfig) -> int:
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    return (
        training.updates_per_epoch
        * training.gradient_accumulation_steps
        * training.per_process_batch_size
        * world_size
    )


def _frame_dataset(
    data: FrameDataConfig,
    mode: Literal["train", "test"],
    *,
    train_epoch_size: int | None = None,
) -> FrameMixtureDataset:
    budget = (
        {"train_epoch_size": train_epoch_size}
        if train_epoch_size is not None
        else {}
    )
    return FrameMixtureDataset(
        mode=mode,
        resolution=data.resolution,
        num_hypotheses=data.num_hypotheses,
        bbox_expansion=data.bbox_expansion,
        augment_pipeline=data.augment_pipeline,
        sampling_seed=data.sampling_seed,
        recipe_path=data.recipe_path or FRAME_RECIPE,
        test_source_names=data.test_source_names,
        **budget,
    )


def _temporal_dataset(
    data: TemporalDataConfig,
    mode: Literal["train", "test"],
    *,
    memory_capacity: int,
    train_epoch_size: int | None = None,
) -> TemporalMixtureDataset:
    budget = (
        {"train_epoch_size": train_epoch_size}
        if train_epoch_size is not None
        else {}
    )
    return TemporalMixtureDataset(
        mode=mode,
        chunk_size=data.chunk_size,
        memory_capacity=memory_capacity,
        resolution=data.resolution,
        num_hypotheses=data.num_hypotheses,
        bbox_expansion=data.bbox_expansion,
        sampling_seed=data.sampling_seed,
        reverse_probability=data.reverse_probability,
        history_shortening_probability=data.history_shortening_probability,
        window_shift_radius=data.window_shift_radius,
        stride_probability=data.stride_probability,
        stride_min_fps=data.stride_min_fps,
        augment_pipeline=data.augment_pipeline,
        recipe_path=data.recipe_path or TEMPORAL_RECIPE,
        **budget,
    )


def _assemble_recipe(
    *,
    model: nn.Module,
    training: TrainingConfig,
    train_data: FrameMixtureDataset | TemporalMixtureDataset,
    test_data: FrameMixtureDataset | TemporalMixtureDataset,
    train_step: Callable[[nn.Module, dict[str, Tensor]], TrainingBatchOutput],
    evaluation_batch_fn: Callable[
        [nn.Module, dict[str, Tensor]], EvaluationBatchOutput
    ],
    scheduler_factory: Callable[[Optimizer, int], LRScheduler] | None,
    experiment_metadata: dict[str, Any],
) -> TrainingRecipe:
    loader = DataLoaderConfig(training.per_process_batch_size, training.num_workers)
    test = SourceLabeledTestMixture(test_data)
    return TrainingRecipe(
        model=model,
        training_phase=TrainingPhase(train_data, loader, train_step),
        evaluation_phase=EvaluationPhase(
            test,
            loader,
            split_evaluation_step_by_source(
                evaluation_batch_fn,
                separate_metric_sources=test.separate_metric_sources,
            ),
        ),
        create_optimizer=partial(
            create_optimizer,
            learning_rate=training.learning_rate,
            weight_decay=training.weight_decay,
            layerwise_decay_factor=training.layerwise_decay_factor,
        ),
        create_learning_rate_scheduler=scheduler_factory,
        experiment_metadata=experiment_metadata,
    )


def _experiment_metadata(
    *,
    stage: SwarmStage,
    training: TrainingConfig,
    model: PoseDynamicsModelConfig | HeatmapTransModelConfig,
    data: FrameDataConfig | TemporalDataConfig,
    loss: (
        HeatmapTransLossConfig
        | PoseStage1LossConfig
        | PoseSamplerLossConfig
        | MotionLossConfig
    ),
    pretrained_backbone_source: ViTPretrainedBackboneSource | None,
    freeze_backbone: bool,
    recipe_path: str | Path,
    extra: dict[str, Any],
) -> dict[str, Any]:
    model_metadata = asdict(model)
    model_metadata["pretrained_backbone_source"] = pretrained_backbone_source
    model_metadata["freeze_backbone"] = freeze_backbone
    dataset_metadata = asdict(data)
    dataset_metadata["recipe_path"] = str(recipe_path)
    if isinstance(data, TemporalDataConfig):
        dataset_metadata["memory_capacity"] = cast(
            PoseDynamicsModelConfig, model
        ).memory_capacity
    return {
        "stage": stage,
        "model": model_metadata,
        "dataset": dataset_metadata,
        "loss": asdict(loss),
        "learning_rate": training.learning_rate,
        "weight_decay": training.weight_decay,
        "layerwise_decay_factor": training.layerwise_decay_factor,
        **extra,
    }


def build_heatmap_trans_recipe(
    *,
    training: TrainingConfig,
    model: HeatmapTransModelConfig,
    data: FrameDataConfig,
    loss: HeatmapTransLossConfig,
    pretrained_backbone_source: ViTPretrainedBackboneSource | None,
    resuming: bool,
) -> TrainingRecipe:
    """Build HeatmapTrans from frame data and its two-term objective."""
    effective_source = None if resuming else pretrained_backbone_source
    network = _create_heatmap_trans(
        model, pretrained_backbone_source=effective_source
    )
    recipe_path = data.recipe_path or FRAME_RECIPE
    train_step = partial(
        heatmap_trans_training_step,
        weight_heatmap=loss.weight_heatmap,
        weight_depth_coefficient=loss.weight_depth_coefficient,
    )
    return _assemble_recipe(
        model=network,
        training=training,
        train_data=_frame_dataset(
            data, "train", train_epoch_size=_training_epoch_size(training)
        ),
        test_data=_frame_dataset(data, "test"),
        train_step=train_step,
        evaluation_batch_fn=heatmap_trans_evaluation_step,
        scheduler_factory=None,
        experiment_metadata=_experiment_metadata(
            stage="heatmap_trans",
            training=training,
            model=model,
            data=data,
            loss=loss,
            pretrained_backbone_source=effective_source,
            freeze_backbone=False,
            recipe_path=recipe_path,
            extra={},
        ),
    )


def build_pose_stage1_recipe(
    *,
    training: TrainingConfig,
    model: PoseDynamicsModelConfig,
    data: FrameDataConfig,
    loss: PoseStage1LossConfig,
    pretrained_backbone_source: ViTPretrainedBackboneSource | None,
    resuming: bool,
) -> TrainingRecipe:
    """Build PoseDynamics Stage 1 with the frame network trainable."""
    effective_source = None if resuming else pretrained_backbone_source
    network = _create_pose_dynamics(
        model, freeze_backbone=False, pretrained_backbone_source=effective_source
    )
    network.set_training_stage("stage1", freeze_backbone=False)
    recipe_path = data.recipe_path or FRAME_RECIPE
    train_step = partial(
        pose_stage1_training_step,
        weight_pose=loss.weight_pose,
        weight_shape=loss.weight_shape,
        weight_root_aligned_joints=loss.weight_root_aligned_joints,
        weight_local_finger_joints=loss.weight_local_finger_joints,
        weight_weak_projection=loss.weight_weak_projection,
        weight_heatmap=loss.weight_heatmap,
    )
    return _assemble_recipe(
        model=network,
        training=training,
        train_data=_frame_dataset(
            data, "train", train_epoch_size=_training_epoch_size(training)
        ),
        test_data=_frame_dataset(data, "test"),
        train_step=train_step,
        evaluation_batch_fn=pose_stage1_evaluation_step,
        scheduler_factory=None,
        experiment_metadata=_experiment_metadata(
            stage="pose_stage1",
            training=training,
            model=model,
            data=data,
            loss=loss,
            pretrained_backbone_source=effective_source,
            freeze_backbone=False,
            recipe_path=recipe_path,
            extra={},
        ),
    )


def build_pose_sampler_recipe(
    *,
    training: TrainingConfig,
    model: PoseDynamicsModelConfig,
    data: FrameDataConfig,
    loss: PoseSamplerLossConfig,
    stage1_weights: Path | None,
    resuming: bool,
) -> TrainingRecipe:
    """Build the sampler branch on top of one frozen Stage 1 export."""
    network = _create_pose_dynamics(
        model, freeze_backbone=True, pretrained_backbone_source=None
    )
    loaded_stage1 = None
    if not resuming:
        loaded_stage1 = _load_stage1_weights(network, stage1_weights)
    network.set_training_stage("pose_sampler", freeze_backbone=True)
    recipe_path = data.recipe_path or FRAME_RECIPE
    num_pose_samples = data.num_hypotheses
    train_step = partial(
        pose_sampler_training_step,
        num_pose_samples=num_pose_samples,
        weight_root_flow=loss.weight_root_flow,
        weight_finger_flow=loss.weight_finger_flow,
        weight_sample0_rotation=loss.weight_sample0_rotation,
        weight_sample0_joints=loss.weight_sample0_joints,
        weight_sample0_local_finger_joints=loss.weight_sample0_local_finger_joints,
        weight_best_sample_joints=loss.weight_best_sample_joints,
        weight_best_sample_local_finger_joints=(
            loss.weight_best_sample_local_finger_joints
        ),
    )
    evaluation_batch_fn = partial(
        pose_sampler_evaluation_step, num_pose_samples=num_pose_samples
    )
    extra: dict[str, Any] = {"num_pose_samples": num_pose_samples}
    if loaded_stage1 is not None:
        extra["stage1_weights"] = str(loaded_stage1)
    return _assemble_recipe(
        model=network,
        training=training,
        train_data=_frame_dataset(
            data, "train", train_epoch_size=_training_epoch_size(training)
        ),
        test_data=_frame_dataset(data, "test"),
        train_step=train_step,
        evaluation_batch_fn=evaluation_batch_fn,
        scheduler_factory=None,
        experiment_metadata=_experiment_metadata(
            stage="pose_sampler",
            training=training,
            model=model,
            data=data,
            loss=loss,
            pretrained_backbone_source=None,
            freeze_backbone=True,
            recipe_path=recipe_path,
            extra=extra,
        ),
    )


def build_motion_recipe(
    *,
    training: TrainingConfig,
    model: PoseDynamicsModelConfig,
    data: TemporalDataConfig,
    loss: MotionLossConfig,
    stage1_weights: Path | None,
    resuming: bool,
) -> TrainingRecipe:
    """Build the Motion branch on top of one frozen Stage 1 export."""
    network = _create_pose_dynamics(
        model, freeze_backbone=True, pretrained_backbone_source=None
    )
    loaded_stage1 = None
    if not resuming:
        loaded_stage1 = _load_stage1_weights(network, stage1_weights)
    network.set_training_stage("motion", freeze_backbone=True)
    recipe_path = data.recipe_path or TEMPORAL_RECIPE
    motion_step = ScheduledMotionStep(
        training.num_epochs, loss, warmup_epochs=training.warmup_epochs
    )
    extra = {}
    if loaded_stage1 is not None:
        extra["stage1_weights"] = str(loaded_stage1)
    return _assemble_recipe(
        model=network,
        training=training,
        train_data=_temporal_dataset(
            data,
            "train",
            memory_capacity=model.memory_capacity,
            train_epoch_size=_training_epoch_size(training),
        ),
        test_data=_temporal_dataset(
            data, "test", memory_capacity=model.memory_capacity
        ),
        train_step=motion_step,
        evaluation_batch_fn=motion_evaluation_step,
        scheduler_factory=motion_step.create_learning_rate_scheduler,
        experiment_metadata=_experiment_metadata(
            stage="motion",
            training=training,
            model=model,
            data=data,
            loss=loss,
            pretrained_backbone_source=None,
            freeze_backbone=True,
            recipe_path=recipe_path,
            extra=extra,
        ),
    )
