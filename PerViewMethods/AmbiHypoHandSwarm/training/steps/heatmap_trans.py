"""Bind HeatmapTrans frame batches to the training runner."""

from torch import Tensor, nn

from common.training.ddp_runner import EvaluationBatchOutput, TrainingBatchOutput

from ...HeatmapTrans import HeatmapTrans
from ..configs import HeatmapTransLossConfig
from ..objectives.heatmap_trans import (
    compute_heatmap_trans_loss,
    evaluate_heatmap_trans,
)
from ._shared import unwrap_model

__all__ = ["heatmap_trans_training_step", "heatmap_trans_evaluation_step"]
_DEFAULT_LOSS = HeatmapTransLossConfig()


def heatmap_trans_training_step(
    model: nn.Module,
    batch: dict[str, Tensor],
    *,
    weight_heatmap: float = _DEFAULT_LOSS.weight_heatmap,
    weight_depth_coefficient: float = _DEFAULT_LOSS.weight_depth_coefficient,
) -> TrainingBatchOutput:
    """Train both prediction heads from a frame-mixture batch under DDP."""
    geometry = unwrap_model(model, HeatmapTrans)
    predictions = model(batch["image"], batch["proj_K"])
    loss, metrics = compute_heatmap_trans_loss(
        predictions,
        batch,
        reference_area_m2=geometry.reference_area_m2,
        log_scale=geometry.log_scale,
        weight_heatmap=weight_heatmap,
        weight_depth_coefficient=weight_depth_coefficient,
    )
    return TrainingBatchOutput(loss, metrics)


def heatmap_trans_evaluation_step(
    model: nn.Module, batch: dict[str, Tensor]
) -> EvaluationBatchOutput:
    """Score one deterministic prediction per crop in runner inference mode."""
    network = unwrap_model(model, HeatmapTrans)
    predictions = network.predict_frame(
        batch["image"], batch["proj_K"], num_wrist_samples=1
    )
    return EvaluationBatchOutput(evaluate_heatmap_trans(predictions, batch))
