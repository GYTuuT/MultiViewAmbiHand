"""Bind frame-only PoseDynamics training and evaluation to the runner."""

from torch import Tensor, nn

from common.training.ddp_runner import EvaluationBatchOutput, TrainingBatchOutput

from ...PoseDynamics import PoseDynamics
from ..configs import PoseStage1LossConfig
from ..objectives.pose_stage1 import compute_pose_stage1_loss, evaluate_pose_stage1
from ._shared import unwrap_model

__all__ = ["pose_stage1_training_step", "pose_stage1_evaluation_step"]
_DEFAULT_LOSS = PoseStage1LossConfig()


def pose_stage1_training_step(
    model: nn.Module,
    batch: dict[str, Tensor],
    *,
    weight_pose: float = _DEFAULT_LOSS.weight_pose,
    weight_shape: float = _DEFAULT_LOSS.weight_shape,
    weight_root_aligned_joints: float = _DEFAULT_LOSS.weight_root_aligned_joints,
    weight_local_finger_joints: float = _DEFAULT_LOSS.weight_local_finger_joints,
    weight_weak_projection: float = _DEFAULT_LOSS.weight_weak_projection,
    weight_heatmap: float = _DEFAULT_LOSS.weight_heatmap,
) -> TrainingBatchOutput:
    """Train a model configured for Stage 1 on a frame-mixture batch."""
    predictions = model(batch["image"], ~batch["is_right"].bool())
    loss, metrics = compute_pose_stage1_loss(
        predictions,
        batch,
        unwrap_model(model, PoseDynamics).mano,
        weight_pose=weight_pose,
        weight_shape=weight_shape,
        weight_root_aligned_joints=weight_root_aligned_joints,
        weight_local_finger_joints=weight_local_finger_joints,
        weight_weak_projection=weight_weak_projection,
        weight_heatmap=weight_heatmap,
    )
    return TrainingBatchOutput(loss, metrics)


def pose_stage1_evaluation_step(
    model: nn.Module, batch: dict[str, Tensor]
) -> EvaluationBatchOutput:
    """Evaluate the deterministic baseline without either downstream branch."""
    network = unwrap_model(model, PoseDynamics)
    predictions = network.predict_frame(batch["image"], ~batch["is_right"].bool())
    return EvaluationBatchOutput(
        evaluate_pose_stage1(predictions, batch, network.mano)
    )
