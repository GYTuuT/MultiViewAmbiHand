"""Persist strict training state and inference weights with atomic publication."""

from __future__ import annotations

import copy
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.amp import GradScaler
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.optim.swa_utils import AveragedModel

from .contracts import TrainingRunConfig

__all__: list[str] = []


_REQUIRED_CHECKPOINT_KEYS = {
    "next_epoch_index",
    "optimizer_steps",
    "model_state",
    "optimizer_state",
    "learning_rate_scheduler_state",
    "gradient_scaler_state",
    "exponential_moving_average_state",
}


class TrainingCheckpointManager:
    """Own full-state checkpoints and separate inference-weight exports.

    Full checkpoints always preserve raw training parameters so optimizer state
    resumes from the same parameter trajectory. The model export uses EMA weights
    when averaging is enabled and otherwise exports raw weights.

    Parameters
    ----------
    output_directory : pathlib.Path
        Run directory containing ``checkpoints`` and ``model_weights.pt``.
    """

    def __init__(self, output_directory: Path) -> None:
        self.output_directory = output_directory
        self.checkpoint_directory = output_directory / "checkpoints"
        self.model_weights_path = output_directory / "model_weights.pt"
        self.run_config_path = output_directory / "training_run_config.json"

    def serialize_run_configuration(
        self, config: TrainingRunConfig, experiment_metadata: Mapping[str, Any]
    ) -> str:
        """Serialize runner and task metadata without lossy string fallbacks.

        Parameters
        ----------
        config : TrainingRunConfig
            Runner-owned execution policy.
        experiment_metadata : Mapping[str, Any]
            Task-owned JSON data supplied by the recipe.

        Returns
        -------
        str
            Validated JSON text ready for atomic publication.

        Raises
        ------
        TypeError
            If experiment metadata contains a non-JSON value.
        ValueError
            If metadata contains a non-finite JSON number.
        """
        run_config = asdict(config)
        run_config["output_directory"] = str(config.output_directory)
        run_config["resume_from_checkpoint"] = (
            str(config.resume_from_checkpoint)
            if config.resume_from_checkpoint is not None
            else None
        )
        payload = {"training": run_config, "experiment": dict(experiment_metadata)}
        return json.dumps(
            payload, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True
        )

    def write_run_configuration(self, serialized_config: str) -> None:
        """Atomically publish previously validated run-configuration JSON."""
        _atomic_write_text(self.run_config_path, serialized_config + "\n")

    def save_checkpoint(
        self,
        *,
        completed_epoch_number: int,
        next_epoch_index: int,
        optimizer_steps: int,
        model: nn.Module,
        optimizer: Optimizer,
        learning_rate_scheduler: LRScheduler | None,
        gradient_scaler: GradScaler,
        averaged_model: AveragedModel | None,
    ) -> Path:
        """Atomically save resumable state and the current inference weights.

        Parameters
        ----------
        completed_epoch_number : int
            One-based epoch number used in the checkpoint filename.
        next_epoch_index : int
            Zero-based epoch index from which resume continues.
        optimizer_steps : int
            Number of committed parameter updates.
        model : torch.nn.Module
            Unwrapped raw training model.
        optimizer : torch.optim.Optimizer
            Optimizer paired with ``model``.
        learning_rate_scheduler : LRScheduler | None
            Optional per-update scheduler.
        gradient_scaler : torch.amp.GradScaler
            Float16 scaler, possibly disabled.
        averaged_model : torch.optim.swa_utils.AveragedModel | None
            Optional EMA model used for evaluation and inference export.

        Returns
        -------
        pathlib.Path
            Published full checkpoint path.

        Side Effects
        ------------
        Writes a full checkpoint and replaces ``model_weights.pt`` atomically.
        """
        checkpoint_payload = {
            "next_epoch_index": next_epoch_index,
            "optimizer_steps": optimizer_steps,
            "model_state": _copy_state_to_cpu(model.state_dict()),
            "optimizer_state": _copy_state_to_cpu(optimizer.state_dict()),
            "learning_rate_scheduler_state": (
                _copy_state_to_cpu(learning_rate_scheduler.state_dict())
                if learning_rate_scheduler is not None
                else None
            ),
            "gradient_scaler_state": (
                _copy_state_to_cpu(gradient_scaler.state_dict())
                if gradient_scaler.is_enabled()
                else None
            ),
            "exponential_moving_average_state": (
                _copy_state_to_cpu(averaged_model.state_dict())
                if averaged_model is not None
                else None
            ),
        }
        checkpoint_path = self.checkpoint_directory / (
            f"epoch_{completed_epoch_number:04d}.pt"
        )
        _atomic_torch_save(checkpoint_payload, checkpoint_path)

        exported_model = averaged_model.module if averaged_model else model
        model_weights = _copy_state_to_cpu(exported_model.state_dict())
        _atomic_torch_save(model_weights, self.model_weights_path)
        return checkpoint_path

    def load_checkpoint(
        self,
        checkpoint_path: Path,
        *,
        model: nn.Module,
        optimizer: Optimizer,
        learning_rate_scheduler: LRScheduler | None,
        gradient_scaler: GradScaler,
        averaged_model: AveragedModel | None,
        map_location: torch.device,
    ) -> tuple[int, int]:
        """Restore a full runner checkpoint with strict component matching.

        Parameters
        ----------
        checkpoint_path : pathlib.Path
            Existing full-state checkpoint written by :meth:`save_checkpoint`.
        model : torch.nn.Module
            Unwrapped model receiving raw training parameters.
        optimizer : torch.optim.Optimizer
            Optimizer receiving saved state.
        learning_rate_scheduler : LRScheduler | None
            Current scheduler, which must match checkpoint presence.
        gradient_scaler : torch.amp.GradScaler
            Current scaler, which must match checkpoint presence.
        averaged_model : torch.optim.swa_utils.AveragedModel | None
            Current EMA model, which must match checkpoint presence.
        map_location : torch.device
            Device used while deserializing tensors.

        Returns
        -------
        tuple[int, int]
            Next zero-based epoch index and restored optimizer-step count.

        Raises
        ------
        FileNotFoundError
            If ``checkpoint_path`` does not name a file.
        ValueError
            If required payload state is absent or optional components differ.
        RuntimeError
            If PyTorch state loading reports incompatible model or optimizer
            structure.

        Side Effects
        ------------
        Mutates model, optimizer, scheduler, scaler, and EMA state in place.
        """
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"resume checkpoint does not exist: {checkpoint_path}"
            )
        payload = torch.load(
            checkpoint_path, map_location=map_location, weights_only=False
        )
        if not isinstance(payload, Mapping):
            raise TypeError("resume checkpoint must contain a mapping payload")
        missing_keys = sorted(_REQUIRED_CHECKPOINT_KEYS - set(payload))
        if missing_keys:
            raise ValueError(
                "resume checkpoint is missing required keys: "
                + ", ".join(missing_keys)
            )

        _validate_optional_state(
            component_name="learning-rate scheduler",
            component=learning_rate_scheduler,
            saved_state=payload["learning_rate_scheduler_state"],
        )
        _validate_optional_state(
            component_name="gradient scaler",
            component=gradient_scaler if gradient_scaler.is_enabled() else None,
            saved_state=payload["gradient_scaler_state"],
        )
        _validate_optional_state(
            component_name="exponential moving average",
            component=averaged_model,
            saved_state=payload["exponential_moving_average_state"],
        )

        model.load_state_dict(payload["model_state"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state"])
        if learning_rate_scheduler is not None:
            learning_rate_scheduler.load_state_dict(
                payload["learning_rate_scheduler_state"]
            )
        if gradient_scaler.is_enabled():
            gradient_scaler.load_state_dict(payload["gradient_scaler_state"])
        if averaged_model is not None:
            averaged_model.load_state_dict(
                payload["exponential_moving_average_state"]
            )

        next_epoch_index = int(payload["next_epoch_index"])
        optimizer_steps = int(payload["optimizer_steps"])
        if next_epoch_index < 0 or optimizer_steps < 0:
            raise ValueError("checkpoint progress counters must be non-negative")
        return next_epoch_index, optimizer_steps


def _validate_optional_state(
    *, component_name: str, component: object | None, saved_state: object | None
) -> None:
    if component is None and saved_state is not None:
        raise ValueError(
            f"checkpoint contains {component_name} state but the recipe does not"
        )
    if component is not None and saved_state is None:
        raise ValueError(
            f"checkpoint lacks {component_name} state required by the recipe"
        )


def _copy_state_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone().to(device="cpu")
    if isinstance(value, Mapping):
        return {key: _copy_state_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_state_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_state_to_cpu(item) for item in value)
    return copy.deepcopy(value)


def _atomic_torch_save(payload: object, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = _create_temporary_path(output_path)
    try:
        with temporary_path.open("wb") as file_handle:
            torch.save(payload, file_handle)
            file_handle.flush()
            os.fsync(file_handle.fileno())
        os.replace(temporary_path, output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(output_path: Path, text: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = _create_temporary_path(output_path)
    try:
        with temporary_path.open("w", encoding="utf-8") as file_handle:
            file_handle.write(text)
            file_handle.flush()
            os.fsync(file_handle.fileno())
        os.replace(temporary_path, output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _create_temporary_path(output_path: Path) -> Path:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    os.close(descriptor)
    return Path(temporary_name)
