"""Typed launch settings shared by the four Swarm training stages."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from common.modules.backbones import ViTPretrainedBackboneSource
    from common.modules.layers.upsample import UpsampleType
    from common.training.ddp_runner import PrecisionMode

    from ..feature_extractor import BackboneType
    from ..HeatmapTrans._decode import EdgeDecodeMode
    from ..HeatmapTrans.joint_heatmaps import HeatmapDecodeBackend
    from ..PoseDynamics.pose_flow import FlowMethod

__all__ = [
    "FrameDataConfig",
    "HeatmapTransLossConfig",
    "HeatmapTransModelConfig",
    "MotionLossConfig",
    "PoseDynamicsModelConfig",
    "PoseSamplerLossConfig",
    "PoseStage1LossConfig",
    "TemporalDataConfig",
    "TrainingConfig",
]


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Runner, optimizer, device, and checkpoint settings for one stage.

    Attributes
    ----------
    updates_per_epoch : int
        Successful updates per training epoch, used to size the training mixture.
    warmup_epochs : int, default=3
        Number of training epochs of linear learning-rate warmup.
    log_every_n_updates : int, default=100
        Interval between training progress reports in successful updates.
    """

    per_process_batch_size: int
    num_epochs: int
    updates_per_epoch: int
    warmup_epochs: int = 3
    log_every_n_updates: int = 100
    cuda_devices: tuple[int, ...] | None = None
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 0.05
    layerwise_decay_factor: float = 0.85
    num_workers: int = 4
    random_seed: int = 3407
    precision: PrecisionMode | None = None
    maximum_gradient_norm: float | None = 1.0
    exponential_moving_average_decay: float | None = 0.999


@dataclass(frozen=True, slots=True)
class PoseDynamicsModelConfig:
    """Architecture and sampler target settings passed to ``create_pose_dynamics``."""

    backbone_type: BackboneType = "vit_base"
    feature_layer_ids: tuple[int, ...] = (-5, -1)
    heatmap_dim: int = 64
    heatmap_scale: int = 2
    upsample_mode: UpsampleType = "bilinear"
    heatmap_edge_mode: EdgeDecodeMode = "analytic"
    query_dim: int = 256
    query_heads: int = 8
    query_layers: int = 3
    query_ffn_dim: int = 512
    frame_head_dim: int = 256
    reference_length_m: float = 0.2
    threshold_ratio: float = 0.04
    evidence_dim: int = 256
    evidence_heads: int = 8
    evidence_layers: int = 2
    evidence_ffn_dim: int = 512
    flow_hidden_dim: int = 256
    flow_time_dim: int = 128
    flow_layers: int = 2
    flow_steps: int = 10
    flow_method: FlowMethod = "euler"
    motion_dim: int = 256
    motion_heads: int = 8
    motion_ffn_dim: int = 512
    motion_head_dim: int = 128
    memory_capacity: int = 9
    memory_layers: int = 2
    pair_layers: int = 2
    target_rotvec_noise_std: float = 0.05


@dataclass(frozen=True, slots=True)
class HeatmapTransModelConfig:
    """Architecture settings passed to ``create_heatmap_trans``."""

    backbone_type: BackboneType = "vit_base"
    feature_layer_ids: tuple[int, ...] = (-8, -4, -1)
    heatmap_dim: int = 128
    heatmap_scale: int = 2
    upsample_mode: UpsampleType = "bilinear"
    heatmap_edge_mode: EdgeDecodeMode = "analytic"
    heatmap_decode_backend: HeatmapDecodeBackend = "auto"
    depth_dim: int = 256
    depth_heads: int = 8
    depth_layers_per_level: int = 1
    depth_ffn_expansion: int = 4
    depth_hidden_dim: int = 128
    reference_area_m2: float = 0.04
    log_scale: float = 4.0


@dataclass(frozen=True, slots=True)
class FrameDataConfig:
    """Frame-mixture settings shared by HeatmapTrans and PoseDynamics stages."""

    resolution: int = 256
    num_hypotheses: int = 100
    bbox_expansion: float = 1.5
    augment_pipeline: Sequence[str] = (
        "geometric",
        "jpeg",
        "illumination",
        "color",
        "noise",
    )
    sampling_seed: int = 3407
    recipe_path: str | Path | None = None
    test_source_names: Sequence[str] | None = None


@dataclass(frozen=True, slots=True)
class TemporalDataConfig:
    """Temporal-mixture settings for the Motion stage."""

    chunk_size: int = 16
    resolution: int = 256
    num_hypotheses: int = 100
    bbox_expansion: float = 1.5
    sampling_seed: int = 3407
    reverse_probability: float = 0.0
    history_shortening_probability: float = 0.0
    window_shift_radius: int = 0
    stride_probability: float = 0.0
    stride_min_fps: float = 5.0
    augment_pipeline: Sequence[str] = (
        "geometric",
        "jpeg",
        "illumination",
        "color",
        "noise",
    )
    recipe_path: str | Path | None = None


@dataclass(frozen=True, slots=True)
class HeatmapTransLossConfig:
    """Loss weights for HeatmapTrans."""

    weight_heatmap: float = 0.01
    weight_depth_coefficient: float = 1.0


@dataclass(frozen=True, slots=True)
class PoseStage1LossConfig:
    """Loss weights for PoseDynamics Stage 1."""

    weight_pose: float = 1.0
    weight_shape: float = 0.5
    weight_root_aligned_joints: float = 0.1
    weight_weak_projection: float = 0.01
    weight_heatmap: float = 0.01
    weight_local_finger_joints: float = 0.1


@dataclass(frozen=True, slots=True)
class PoseSamplerLossConfig:
    """Loss weights for the PoseDynamics pose sampler."""

    weight_root_flow: float = 0.5
    weight_finger_flow: float = 0.5
    weight_sample0_rotation: float = 1.0
    weight_sample0_joints: float = 0.1
    weight_best_sample_joints: float = 0.1
    weight_sample0_local_finger_joints: float = 0.1
    weight_best_sample_local_finger_joints: float = 0.1


@dataclass(frozen=True, slots=True)
class MotionLossConfig:
    """Loss weights and multi-edge ramp for PoseDynamics Motion."""

    weight_rotation_delta: float = 1.0
    weight_joint_reconstruction: float = 0.1
    weight_rotation_scale: float = 1.0
    weight_multi_edge_product: float = 0.2
    multi_edge_start_fraction: float = 0.1
    multi_edge_ramp_fraction: float = 0.1
