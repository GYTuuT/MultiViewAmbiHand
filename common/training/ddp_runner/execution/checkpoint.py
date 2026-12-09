"""Epoch-boundary training state and atomic publication of model weights."""

import copy
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..optimization.state import TrainingState

__all__: list[str] = []


def save_checkpoint(
    state: TrainingState, export_model: nn.Module, output_directory: Path
) -> Path:
    """Publish the resumable training state and the exported weights.

    Both artifacts go through temporary files with flush and fsync
    before an atomic replace, so readers never observe a partially
    written file; the two files are not transactional with each other.

    Parameters
    ----------
    state : TrainingState
        Raw-model training state to serialize: epoch and update
        counters plus model, optimizer, scheduler, scaler, and EMA
        component states.
    export_model : nn.Module
        Model whose plain state dict becomes ``model_weights.pt``; the
        orchestrator passes the EMA module when EMA is enabled, else
        the raw model.
    output_directory : Path
        Run directory receiving ``checkpoints/after_epoch_XXXX.pt`` and
        ``model_weights.pt``.

    Returns
    -------
    Path
        Path of the written epoch checkpoint.

    Side Effects
    ------------
    Copies every tensor payload to CPU, creates the checkpoints
    directory if needed, and writes both files.
    """
    payload = {
        "next_epoch_index": state.next_epoch_index,
        "update_count": state.update_count,
        "raw_model_state": _copy_state_to_cpu(state.raw_model.state_dict()),
        "optimizer_state": _copy_state_to_cpu(state.optimizer.state_dict()),
        "learning_rate_scheduler_state": _copy_state_to_cpu(
            state.learning_rate_scheduler.state_dict()
        )
        if state.learning_rate_scheduler is not None
        else None,
        "gradient_scaler_state": _copy_state_to_cpu(
            state.gradient_scaler.state_dict()
        )
        if state.gradient_scaler.is_enabled()
        else None,
        "ema_model_state": _copy_state_to_cpu(state.ema_model.state_dict())
        if state.ema_model is not None
        else None,
    }
    path = (
        output_directory
        / "checkpoints"
        / f"after_epoch_{state.next_epoch_index:04d}.pt"
    )
    _atomic_torch_save(payload, path)
    _atomic_torch_save(
        _copy_state_to_cpu(export_model.state_dict()),
        output_directory / "model_weights.pt",
    )
    return path


def load_checkpoint(state: TrainingState, path: Path, device: torch.device) -> None:
    """Restore a checkpoint into already-built state components.

    Model weights load strictly, and each optional component must be
    present exactly when the run also built it, so a checkpoint from a
    different component setup fails loudly instead of silently training
    on mismatched state.

    Parameters
    ----------
    state : TrainingState
        Mutated in place with restored weights, component states, and
        counters.
    path : Path
        Checkpoint file written by save_checkpoint.
    device : torch.device
        Device the payload is mapped onto.

    Raises
    ------
    ValueError
        If an optional component's presence differs from the checkpoint.
    """
    payload = torch.load(path, map_location=device, weights_only=False)
    components = (
        ("learning_rate_scheduler_state", state.learning_rate_scheduler),
        (
            "gradient_scaler_state",
            state.gradient_scaler if state.gradient_scaler.is_enabled() else None,
        ),
        ("ema_model_state", state.ema_model),
    )
    for key, component in components:
        if (component is None) != (payload[key] is None):
            raise ValueError(
                f"checkpoint {key} does not match the current component"
            )
    state.raw_model.load_state_dict(payload["raw_model_state"], strict=True)
    state.optimizer.load_state_dict(payload["optimizer_state"])
    for key, component in components:
        if component is not None:
            component.load_state_dict(payload[key])
    state.next_epoch_index = payload["next_epoch_index"]
    state.update_count = payload["update_count"]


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


def _create_temporary_path(output_path: Path) -> Path:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    os.close(descriptor)
    return Path(temporary_name)
