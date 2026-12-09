"""Adapt temporal-mixture windows to PoseDynamics motion steps."""

import torch
from torch import Tensor, nn

from common.training.ddp_runner import EvaluationBatchOutput, TrainingBatchOutput

from ...PoseDynamics import PoseDynamics
from ..configs import MotionLossConfig
from ..objectives.motion import compute_motion_loss, evaluate_motion
from ._shared import unwrap_model

__all__ = ["motion_training_step", "motion_evaluation_step"]
_DEFAULT_LOSS = MotionLossConfig()


def _predict_motion_window(
    model: nn.Module, batch: dict[str, Tensor]
) -> dict[str, Tensor]:
    crop_rgb = torch.cat((batch["history_image"], batch["image"]), dim=1)
    history_valid = batch["history_valid"].bool()
    current_steps = batch["ori_ind"] >= 0
    step_valid = torch.cat((history_valid, current_steps), dim=1)
    observation_valid = torch.cat(
        (batch["history_observation_valid"].bool(), current_steps), dim=1
    )
    # The temporal producer preserves one asset side per track, including padding.
    native_left_shapedirs = ~batch["is_right"][:, 0].bool()
    return model(
        crop_rgb,
        native_left_shapedirs,
        step_valid=step_valid,
        observation_valid=observation_valid,
    )


def motion_training_step(
    model: nn.Module,
    batch: dict[str, Tensor],
    *,
    weight_rotation_delta: float = _DEFAULT_LOSS.weight_rotation_delta,
    weight_joint_reconstruction: float = _DEFAULT_LOSS.weight_joint_reconstruction,
    weight_multi_edge_product: float = _DEFAULT_LOSS.weight_multi_edge_product,
    weight_rotation_scale: float = _DEFAULT_LOSS.weight_rotation_scale,
) -> TrainingBatchOutput:
    """Train motion on the causal history and current window from the mixture.

    Construct DDP after selecting the motion training stage. A recipe may
    pass the current multi-edge product weight as part of its update schedule.
    """
    predictions = _predict_motion_window(model, batch)
    loss, metrics = compute_motion_loss(
        predictions,
        batch,
        unwrap_model(model, PoseDynamics).mano,
        weight_rotation_delta=weight_rotation_delta,
        weight_joint_reconstruction=weight_joint_reconstruction,
        weight_multi_edge_product=weight_multi_edge_product,
        weight_rotation_scale=weight_rotation_scale,
    )
    return TrainingBatchOutput(loss, metrics)


def motion_evaluation_step(
    model: nn.Module, batch: dict[str, Tensor]
) -> EvaluationBatchOutput:
    """Score inference edges with empty starting state for each window."""
    network = unwrap_model(model, PoseDynamics)
    predictions = _predict_motion_window(network, batch)
    return EvaluationBatchOutput(evaluate_motion(predictions, batch, network.mano))
