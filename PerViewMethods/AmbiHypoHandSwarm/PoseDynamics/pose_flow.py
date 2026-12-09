"""Integrate visual-conditioned rotation residuals for the root and fingers."""

from typing import Literal, cast

import torch
from torch import Tensor, nn

from common.modules import FlowMatching
from common.modules.generators.flow_matching.mlp_predictor import (
    ResidualMLPBlock,
    ResidualMLPVelocityPredictor,
)

from .frame_pose import rotation_matrices

FlowMethod = Literal["euler", "heun", "rk3", "rk4"]


class _VisuallyModulatedVelocityPredictor(ResidualMLPVelocityPredictor):
    """Each block consumes a visual scale prepared once before integration."""

    def forward(
        self,
        time: Tensor,
        noisy_data: Tensor,
        context: Tensor | None = None,
        context_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict one velocity per flattened root or finger trajectory.

        For N trajectories, time has shape (N,) or (N, 1). The Flow state and
        velocity share shape (N, Dr). Context stores one scale vector per
        residual block, flattened into (N, num_blocks*hidden_dim). An
        optional trajectory mask of shape (N,) gates all its visual scales.
        """
        time_features = self._get_sinusoidal_time_embedding(time.reshape(-1, 1))
        time_embedding = self.time_embedding_mlp(
            time_features.to(next(self.time_embedding_mlp.parameters()).dtype)
        )
        hidden = self.input_projection(
            noisy_data.to(self.input_projection.weight.dtype)
        )
        scales = (
            None
            if context is None
            else context.unflatten(
                -1, (len(self.residual_blocks), self.hidden_dimension)
            )
        )
        if scales is not None and context_mask is not None:
            scales = scales * context_mask[:, None, None]
        for index, module in enumerate(self.residual_blocks):
            block = cast(ResidualMLPBlock, module)
            residual = block.residual_projection(hidden)
            value = block.input_norm(block.input_layer(hidden))
            value = block.activation(
                value * (1 + block.time_projection(time_embedding))
            )
            value = block.hidden_norm(block.hidden_layer(value))
            if scales is not None:
                value = value * (1 + scales[:, index])
            value = block.activation(value)
            hidden = block.activation(
                block.output_norm(block.output_layer(value)) + residual
            )
        return self.output_projection(hidden)


class _PoseRoleResidualFlow(nn.Module):
    """Integrate one residual distribution per role with shared role weights."""

    def __init__(
        self,
        data_dim: int,
        condition_dim: int,
        hidden_dim: int,
        time_dim: int,
        layers: int,
    ):
        super().__init__()
        self.modulation = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden_dim * layers),
        )
        self.flow = FlowMatching(
            data_dimension=data_dim,
            velocity_predictor=_VisuallyModulatedVelocityPredictor(
                data_dimension=data_dim,
                context_dimension=None,
                hidden_dimension=hidden_dim,
                embedding_dimension=time_dim,
                num_layers=layers,
            ),
            path_type="ot",
        )

    def forward(
        self,
        conditions: Tensor,
        samples: int,
        steps: int,
        method: FlowMethod,
        targets_6d: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        """Sample (B, S, R*J, 6) residuals and optionally score Flow targets.

        J is one rotation for the root or three per finger. Visual scales
        are computed once from (B, R, D) conditions. Targets (B, R, N, J*6)
        reuse those scales and produce unreduced velocity losses (B, R, N).
        """
        batch_size, num_roles = conditions.shape[:2]
        role_scales = self.modulation(conditions).float().unsqueeze(2)
        visual_scales = role_scales.expand(-1, -1, samples, -1)
        prior = self.flow.prior_distribution
        # Start sample zero at the mean and draw the remaining initial states.
        prior_mean = prior.mean.to(visual_scales).expand(
            batch_size, num_roles, 1, -1
        )
        initial_states = (
            prior_mean
            if samples == 1
            else torch.cat(
                (
                    prior_mean,
                    prior.sample((batch_size, num_roles, samples - 1)).to(
                        visual_scales
                    ),
                ),
                dim=2,
            )
        )
        # The ODE treats each (batch, role, sample) entry as one trajectory.
        integrated_residuals = self.flow.generate_samples(
            batch_size * num_roles * samples,
            context=visual_scales.flatten(0, 2),
            initial_noise=initial_states.flatten(0, 2),
            num_steps=steps,
            method=method,
        )
        # Restore sample order and merge roles with their per-role joints.
        sample_residuals = (
            integrated_residuals.reshape(batch_size, num_roles, samples, -1, 6)
            .transpose(1, 2)
            .flatten(2, 3)
        )
        if targets_6d is None:
            return sample_residuals, None

        target_scales = role_scales.expand(-1, -1, targets_6d.shape[2], -1)
        flow_losses = self.flow.compute_training_loss(
            targets_6d.flatten(0, 2), context=target_scales.flatten(0, 2)
        ).reshape(targets_6d.shape[:3])
        return sample_residuals, flow_losses


class PoseResidualFlow(nn.Module):
    """Generate 16 left-multiplicative residuals with separate root and finger flows."""

    def __init__(
        self,
        condition_dim: int,
        hidden_dim: int,
        time_dim: int,
        layers: int,
        steps: int,
        method: FlowMethod,
    ):
        super().__init__()
        self.root = _PoseRoleResidualFlow(
            6, condition_dim, hidden_dim, time_dim, layers
        )
        self.fingers = _PoseRoleResidualFlow(
            18, condition_dim, hidden_dim, time_dim, layers
        )
        self.steps = steps
        self.method = method

    def forward(self, conditions: Tensor, num_samples: int) -> Tensor:
        """Sample FP32 residual matrices (B, S, 16, 3, 3) in MANO order."""
        samples, _ = self._sample(conditions, num_samples, None)
        return samples

    def sample_with_flow_losses(
        self,
        conditions: Tensor,
        num_samples: int,
        target_residuals_6d: Tensor,
        *,
        num_root_targets: int = 1,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Reuse role modulation for residual samples and velocity supervision.

        FP32 targets (B, N, 16, 6) give per-hand root velocity MSEs (B,)
        averaged over the first ``num_root_targets`` targets, and per-target
        finger velocity MSEs (B, 5, N). The first root target suffices for
        repeated rotations. Independent perturbations use all N targets.
        """
        return self._sample(
            conditions, num_samples, target_residuals_6d, num_root_targets
        )

    def _sample(
        self,
        conditions: Tensor,
        num_samples: int,
        target_residuals_6d: Tensor | None,
        num_root_targets: int = 1,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Sample root and finger residuals and optionally score Flow targets.

        Conditions (B, 6, D) contain one root and five finger roles. The
        root has a dedicated 6D Flow. The five fingers share one 18D Flow
        and use separate trajectories. For S>1, each role draws its extra
        trajectories using the PyTorch RNG on the prior's device.
        """
        root_targets_6d = finger_targets_6d = None
        if target_residuals_6d is not None:
            root_targets_6d = target_residuals_6d[
                :, :num_root_targets, :1
            ].transpose(1, 2)
            finger_targets_6d = (
                target_residuals_6d[:, :, 1:]
                .reshape(*target_residuals_6d.shape[:2], 5, 18)
                .transpose(1, 2)
            )
        root_residual_6d, root_flow_loss = self.root(
            conditions[:, :1], num_samples, self.steps, self.method, root_targets_6d
        )
        finger_residuals_6d, finger_flow_loss = self.fingers(
            conditions[:, 1:],
            num_samples,
            self.steps,
            self.method,
            finger_targets_6d,
        )
        samples = rotation_matrices(
            torch.cat((root_residual_6d, finger_residuals_6d), dim=2)
        )
        losses = {}
        if root_flow_loss is not None and finger_flow_loss is not None:
            losses["root_flow_loss"] = root_flow_loss[:, 0].mean(dim=-1)
            losses["finger_flow_loss"] = finger_flow_loss
        return samples, losses
