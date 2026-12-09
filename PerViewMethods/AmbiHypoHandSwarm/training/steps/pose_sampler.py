"""Bind sampler-only training and reproducible hypothesis evaluation."""

import torch
from torch import Tensor, nn

from common.training.ddp_runner import EvaluationBatchOutput, TrainingBatchOutput

from ...PoseDynamics import PoseDynamics
from ..configs import PoseSamplerLossConfig
from ..objectives.pose_sampler import (
    compute_pose_sampler_loss,
    evaluate_pose_sampler,
)
from ._shared import unwrap_model

__all__ = ["pose_sampler_training_step", "pose_sampler_evaluation_step"]
_DEFAULT_LOSS = PoseSamplerLossConfig()


def pose_sampler_training_step(
    model: nn.Module,
    batch: dict[str, Tensor],
    *,
    num_pose_samples: int = 4,
    weight_root_flow: float = _DEFAULT_LOSS.weight_root_flow,
    weight_finger_flow: float = _DEFAULT_LOSS.weight_finger_flow,
    weight_sample0_rotation: float = _DEFAULT_LOSS.weight_sample0_rotation,
    weight_sample0_joints: float = _DEFAULT_LOSS.weight_sample0_joints,
    weight_sample0_local_finger_joints: float = (
        _DEFAULT_LOSS.weight_sample0_local_finger_joints
    ),
    weight_best_sample_joints: float = _DEFAULT_LOSS.weight_best_sample_joints,
    weight_best_sample_local_finger_joints: float = (
        _DEFAULT_LOSS.weight_best_sample_local_finger_joints
    ),
) -> TrainingBatchOutput:
    """Optimize the sampler using frame-mixture multi-pose supervision.

    The model is configured for the pose sampler before constructing DDP.
    The frame evidence and MANO betas therefore come from frozen Stage 1.

    Raises
    ------
    ValueError
        If ``num_pose_samples`` is not positive. The loss uses sample zero and
        the best of the generated samples.
    """
    if num_pose_samples <= 0:
        raise ValueError(
            f"Pose sampler training requires num_pose_samples > 0, got {num_pose_samples}."
        )
    predictions = model(
        batch["image"],
        ~batch["is_right"].bool(),
        num_pose_samples=num_pose_samples,
        target_multi_pose=batch["multi_rmt"],
    )
    loss, metrics = compute_pose_sampler_loss(
        predictions,
        batch,
        unwrap_model(model, PoseDynamics).mano,
        weight_root_flow=weight_root_flow,
        weight_finger_flow=weight_finger_flow,
        weight_sample0_rotation=weight_sample0_rotation,
        weight_sample0_joints=weight_sample0_joints,
        weight_sample0_local_finger_joints=weight_sample0_local_finger_joints,
        weight_best_sample_joints=weight_best_sample_joints,
        weight_best_sample_local_finger_joints=(
            weight_best_sample_local_finger_joints
        ),
    )
    return TrainingBatchOutput(loss, metrics)


def pose_sampler_evaluation_step(
    model: nn.Module,
    batch: dict[str, Tensor],
    *,
    num_pose_samples: int = 4,
    sampling_seed: int = 0,
) -> EvaluationBatchOutput:
    """Score fixed prior draws per batch without advancing training RNG.

    The Flow priors are CPU distributions created by the model factory,
    even when their sampled states are integrated on CUDA.
    """
    network = unwrap_model(model, PoseDynamics)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(sampling_seed)
        predictions = network.predict_frame(
            batch["image"],
            ~batch["is_right"].bool(),
            num_pose_samples=num_pose_samples,
        )
    return EvaluationBatchOutput(
        evaluate_pose_sampler(predictions, batch, network.mano)
    )
