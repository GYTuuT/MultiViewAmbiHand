"""One training invocation, epoch scheduling, and resource ownership."""

import time
from collections.abc import Callable, Mapping, Sized
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.elastic.multiprocessing.errors import record
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .budget import TrainingBudget, resolve_training_budget
from .checkpoint import load_checkpoint, save_checkpoint
from .data import (
    create_evaluation_data_loader,
    create_training_data_loader,
    set_training_sampler_epoch,
)
from .epoch import run_training_epoch
from .evaluation import run_evaluation_epoch
from ..optimization.components import (
    create_ema_model,
    create_learning_rate_scheduler,
    create_optimizer,
    resolve_warmup_epochs,
)
from ..optimization.precision import create_gradient_scaler
from ..optimization.state import TrainingState
from ..process import ProcessContext
from ..recipe import NonFiniteValueAction, PrecisionMode, TrainingRecipe
from ..reporting.run_log import RunLog
from ..run_facts import EffectiveConfiguration, LoaderFacts, RunSettings

__all__ = ["TrainingRunResult", "run_training"]


@dataclass(frozen=True, slots=True)
class TrainingRunResult:
    """Outcome of one run_training invocation.

    Attributes
    ----------
    output_directory : Path
        Rank-zero synchronized run directory holding the artifacts.
    completed_epochs : int
        Epochs completed including resumed history; equals the epoch
        target after a normal finish.
    update_count : int
        Successfully committed update windows including resumed history.
    last_training_metrics : Mapping[str, float]
        Global metrics of the last executed training epoch; empty when
        no epoch ran in this invocation.
    last_evaluation_metrics : Mapping[str, float]
        Global metrics of the most recently executed evaluation; empty
        when none ran.
    """

    output_directory: Path
    completed_epochs: int
    update_count: int
    last_training_metrics: dict[str, float]
    last_evaluation_metrics: dict[str, float]


@record
def run_training(
    build_recipe: Callable[[], TrainingRecipe],
    *,
    output_directory: Path,
    num_epochs: int,
    updates_per_epoch: int | None = None,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    minimum_learning_rate_factor: float = 1e-3,
    warmup_epochs: int | None = None,
    random_seed: int = 3407,
    precision: PrecisionMode = "float32",
    gradient_accumulation_steps: int = 1,
    maximum_gradient_norm: float | None = 1.0,
    exponential_moving_average_decay: float | None = None,
    non_finite_value_action: NonFiniteValueAction = "raise",
    maximum_consecutive_skipped_windows: int = 10,
    log_every_n_updates: int = 100,
    metric_significant_figures: int | None = 4,
    resume_from_checkpoint: Path | None = None,
    process_group_initialization_method: str = "env://",
    process_group_timeout_seconds: int = 1800,
) -> TrainingRunResult:
    """Build a seeded recipe and train to a total epoch target, with resume.

    One invocation assembles the whole run from a business recipe:
    process environment, loaders, DDP wrapping, update components, and
    reporting, then drives the epoch schedule. The caller or torchrun
    launches processes; the runner borrows an existing process group and
    destroys only one it created itself. Each completed epoch runs the
    configured evaluation phase, if any, and saves a checkpoint.
    Recipe component factories take precedence over entry-level defaults.
    Returned metrics describe phases actually executed in this invocation.

    Terminology: a micro-batch is one DataLoader batch; an accumulation
    window is ``gradient_accumulation_steps`` micro-batches; one update is
    one successfully committed window, which performs one optimizer step
    and increments ``update_count`` once.

    Parameters
    ----------
    build_recipe : Callable[[], TrainingRecipe]
        Zero-argument factory called once per rank after device
        selection and seeding, so every rank builds its own model and
        dataset.
    output_directory : Path
        Run output root; when distributed, rank zero's path is
        broadcast and used by every rank.
    num_epochs : int
        Total epoch target including already-resumed epochs. Resuming a
        checkpoint already at target executes no phase.
    updates_per_epoch : int | None
        Successful updates required to complete an epoch. None uses the
        number of complete accumulation windows on the shortest rank's
        training loader. Explicit targets may leave room for skipped
        windows.
    learning_rate : float
        Default-AdamW learning rate; ignored when the recipe provides
        an optimizer factory.
    weight_decay : float
        Default-AdamW weight decay; ignored when the recipe provides an
        optimizer factory.
    minimum_learning_rate_factor : float
        Default-scheduler learning-rate floor as a fraction of the base
        rate; ignored when the recipe provides a scheduler factory.
    warmup_epochs : int | None
        Default-scheduler warmup length; None resolves to
        ``min(max(int(0.1 * num_epochs), 1), 5)``.
    random_seed : int
        Base seed; each rank seeds with ``random_seed + global_rank``.
    precision : PrecisionMode
        ``float32``, or CUDA-only ``float16-mixed`` (GradScaler) and
        ``bfloat16-mixed``.
    gradient_accumulation_steps : int
        Micro-batches averaged into one committed update window.
    maximum_gradient_norm : float | None
        Global-norm clip threshold applied per window; None disables
        clipping.
    exponential_moving_average_decay : float | None
        EMA decay in (0, 1]; None disables EMA. Evaluation and exported
        weights use the EMA model when enabled.
    non_finite_value_action : NonFiniteValueAction
        ``raise`` aborts on non-finite loss or gradients;
        ``skip-window`` discards the whole accumulation window instead.
    maximum_consecutive_skipped_windows : int
        Maximum skipped windows between successful updates. Exceeding it
        aborts. A successful update clears the consecutive count.
    log_every_n_updates : int
        Training progress cadence measured in global successful updates.
        The last update of every epoch also logs.
    metric_significant_figures : int | None
        Display digits for text metrics, counting the leading zero below
        one; defaults to 4. Magnitudes in ``[10**(1-n), 10**n)`` render
        fixed-point; other nonzero values use scientific notation. None
        uses three decimals in ``[0.001, 1000)`` and four significant
        digits outside it. Never affects stored values.
    resume_from_checkpoint : Path | None
        Training checkpoint restoring components and counters;
        execution continues at its ``next_epoch_index``.
    process_group_initialization_method : str
        Rendezvous URL for a process group this runner initializes;
        ignored at world size one.
    process_group_timeout_seconds : int
        Timeout applied when initializing the process group.

    Returns
    -------
    TrainingRunResult
        Output directory, completed epochs, committed update count,
        and global metrics of the last executed training and evaluation
        phases.

    Raises
    ------
    ValueError
        For non-positive scheduling parameters, insufficient training
        loader capacity, a checkpoint past the epoch target, or checkpoint
        component mismatch on resume.
    FloatingPointError
        For non-finite loss or gradients under ``raise``, or when
        consecutive skips exceed ``maximum_consecutive_skipped_windows``.
    RuntimeError
        For missing distributed environment variables, an invalid CUDA
        local rank, a batch fetch failure, or insufficient successful
        updates after exhausting the common full-window capacity.

    Side Effects
    ------------
    Seeds Python, NumPy, and torch generators; may initialize and later
    destroy a process group; moves the model to the selected device and
    wraps it in DDP when distributed; rank zero creates the output
    directory and appends ``training.log``, ``metrics.jsonl``,
    ``training_run_config.json``, ``checkpoints/after_epoch_XXXX.pt``, and
    ``model_weights.pt``. Failures are logged before propagating.
    """
    settings = RunSettings(
        output_directory=output_directory,
        num_epochs=num_epochs,
        updates_per_epoch=updates_per_epoch,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        minimum_learning_rate_factor=minimum_learning_rate_factor,
        warmup_epochs=warmup_epochs,
        random_seed=random_seed,
        precision=precision,
        gradient_accumulation_steps=gradient_accumulation_steps,
        maximum_gradient_norm=maximum_gradient_norm,
        exponential_moving_average_decay=exponential_moving_average_decay,
        non_finite_value_action=non_finite_value_action,
        maximum_consecutive_skipped_windows=maximum_consecutive_skipped_windows,
        log_every_n_updates=log_every_n_updates,
        metric_significant_figures=metric_significant_figures,
        resume_from_checkpoint=resume_from_checkpoint,
        process_group_initialization_method=process_group_initialization_method,
        process_group_timeout_seconds=process_group_timeout_seconds,
    )
    _validate_run_settings(settings)
    with ExitStack() as resources:
        process = ProcessContext.from_environment(
            settings.process_group_timeout_seconds,
            settings.process_group_initialization_method,
        )
        resources.callback(process.close)
        if process.is_distributed:
            paths = [
                str(settings.output_directory) if process.is_main_process else None
            ]
            dist.broadcast_object_list(paths, src=0, device=process.device)
            settings = replace(settings, output_directory=Path(cast(str, paths[0])))
        run_log = RunLog(
            settings.output_directory,
            process.is_main_process,
            settings.metric_significant_figures,
        )
        resources.callback(run_log.close)
        state: TrainingState | None = None
        try:
            process.seed_random_generators(settings.random_seed)
            recipe = build_recipe()
            training_loader = create_training_data_loader(
                recipe.training_phase, process, settings.random_seed
            )
            minimum_batches_per_rank = len(training_loader)
            if process.is_distributed:
                rank_capacity = torch.tensor(
                    minimum_batches_per_rank, device=process.device
                )
                dist.all_reduce(rank_capacity, op=dist.ReduceOp.MIN)
                minimum_batches_per_rank = int(rank_capacity.item())
            budget = resolve_training_budget(
                minimum_batches_per_rank,
                settings.gradient_accumulation_steps,
                settings.updates_per_epoch,
            )
            evaluation_phase = recipe.evaluation_phase
            evaluation_loader = (
                create_evaluation_data_loader(
                    evaluation_phase, process, settings.random_seed
                )
                if evaluation_phase is not None
                else None
            )
            raw_model = recipe.model.to(process.device)
            distributed_model: nn.Module = raw_model
            if process.is_distributed:
                distributed_model = (
                    DistributedDataParallel(
                        raw_model,
                        device_ids=[process.local_rank],
                        output_device=process.local_rank,
                    )
                    if process.device.type == "cuda"
                    else DistributedDataParallel(raw_model)
                )
            optimizer = create_optimizer(
                raw_model,
                recipe.create_optimizer,
                settings.learning_rate,
                settings.weight_decay,
            )
            scheduler = create_learning_rate_scheduler(
                optimizer,
                recipe.create_learning_rate_scheduler,
                budget.updates_per_epoch,
                settings.num_epochs,
                settings.warmup_epochs,
                settings.minimum_learning_rate_factor,
            )
            state = TrainingState(
                raw_model,
                optimizer,
                scheduler,
                create_gradient_scaler(settings.precision, process.device),
                create_ema_model(
                    raw_model,
                    process.device,
                    settings.exponential_moving_average_decay,
                ),
            )
            if settings.resume_from_checkpoint is not None:
                load_checkpoint(
                    state, settings.resume_from_checkpoint, process.device
                )
                if state.next_epoch_index > settings.num_epochs:
                    raise ValueError(
                        "checkpoint next_epoch_index exceeds configured num_epochs"
                    )
            effective = _build_effective_configuration(
                recipe, state, process, training_loader, evaluation_loader, budget
            )
            if recipe.create_learning_rate_scheduler is None:
                effective = replace(
                    effective,
                    warmup_epochs=resolve_warmup_epochs(
                        settings.warmup_epochs, settings.num_epochs
                    ),
                    minimum_learning_rate_factor=(
                        settings.minimum_learning_rate_factor
                    ),
                )
            effective = replace(
                effective, training_processes=process.gather_process_info()
            )
            run_log.record_run_start(
                settings,
                recipe.experiment_metadata,
                effective,
                state.next_epoch_index,
                state.update_count,
            )
            training_metrics: dict[str, float] = {}
            evaluation_metrics: dict[str, float] = {}
            set_training_sampler_epoch(training_loader, state.next_epoch_index)
            for epoch_index in range(state.next_epoch_index, settings.num_epochs):
                started = time.perf_counter()
                run_log.begin_epoch(
                    epoch_index + 1,
                    settings.num_epochs,
                    [float(group["lr"]) for group in optimizer.param_groups],
                )
                epoch_result = run_training_epoch(
                    distributed_model,
                    recipe.training_phase,
                    training_loader,
                    state,
                    process,
                    run_log,
                    epoch_index,
                    settings.precision,
                    budget,
                    settings.maximum_gradient_norm,
                    settings.non_finite_value_action,
                    settings.maximum_consecutive_skipped_windows,
                    settings.log_every_n_updates,
                )
                training_metrics = epoch_result.metrics
                training_seconds = time.perf_counter() - started
                evaluation_seconds = None
                state.next_epoch_index = epoch_index + 1
                epoch_number = state.next_epoch_index
                set_training_sampler_epoch(training_loader, epoch_number)
                run_log.record_phase_end(
                    "train",
                    epoch_number,
                    settings.num_epochs,
                    state.update_count,
                    "raw",
                    training_metrics,
                )
                inference_model = (
                    state.ema_model.module
                    if state.ema_model is not None
                    else raw_model
                )
                weight_source = "ema" if state.ema_model is not None else "raw"
                if evaluation_phase is not None and evaluation_loader is not None:
                    evaluation_started = time.perf_counter()
                    run_log.begin_evaluation(
                        epoch_number,
                        settings.num_epochs,
                        weight_source,
                        len(evaluation_loader),
                    )
                    evaluation_metrics = run_evaluation_epoch(
                        inference_model,
                        evaluation_phase,
                        evaluation_loader,
                        process,
                        settings.precision,
                        run_log,
                    )
                    evaluation_seconds = time.perf_counter() - evaluation_started
                    run_log.record_phase_end(
                        "evaluation",
                        epoch_number,
                        settings.num_epochs,
                        state.update_count,
                        weight_source,
                        evaluation_metrics,
                    )
                checkpoint_path = None
                saving_started = time.perf_counter()
                if evaluation_seconds is None:
                    run_log.logger.info("")
                run_log.logger.info(
                    "[Epoch %d/%d] SAVE started", epoch_number, settings.num_epochs
                )
                if process.is_main_process:
                    checkpoint_path = save_checkpoint(
                        state, inference_model, settings.output_directory
                    )
                process.barrier()
                saving_seconds = time.perf_counter() - saving_started
                run_log.logger.info(
                    "[Epoch %d/%d] SAVE completed | %.1fs",
                    epoch_number,
                    settings.num_epochs,
                    saving_seconds,
                )
                run_log.log_epoch_summary(
                    epoch_number,
                    settings.num_epochs,
                    time.perf_counter() - started,
                    checkpoint_path,
                    training_seconds,
                    evaluation_seconds,
                    saving_seconds,
                    epoch_result.updates_this_epoch,
                    epoch_result.skipped_windows,
                    epoch_result.consumed_batches,
                    training_metrics,
                    evaluation_metrics,
                    weight_source,
                )
            run_log.log_run_completed(state.next_epoch_index, state.update_count)
            return TrainingRunResult(
                settings.output_directory,
                state.next_epoch_index,
                state.update_count,
                training_metrics,
                evaluation_metrics,
            )
        except BaseException:
            run_log.flush_epoch_header()
            run_log.logger.exception(
                "Training failed: next_epoch_index=%d update_count=%d",
                state.next_epoch_index if state is not None else 0,
                state.update_count if state is not None else 0,
            )
            raise


def _validate_run_settings(settings: RunSettings) -> None:
    for name, value in (
        ("num_epochs", settings.num_epochs),
        ("gradient_accumulation_steps", settings.gradient_accumulation_steps),
        ("log_every_n_updates", settings.log_every_n_updates),
        (
            "maximum_consecutive_skipped_windows",
            settings.maximum_consecutive_skipped_windows,
        ),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if settings.updates_per_epoch is not None and (
        type(settings.updates_per_epoch) is not int
        or settings.updates_per_epoch <= 0
    ):
        raise ValueError("updates_per_epoch must be a positive integer")
    if (
        settings.maximum_gradient_norm is not None
        and settings.maximum_gradient_norm <= 0
    ):
        raise ValueError("maximum_gradient_norm must be positive")
    if (
        settings.metric_significant_figures is not None
        and settings.metric_significant_figures <= 0
    ):
        raise ValueError("metric_significant_figures must be positive when provided")
    if settings.non_finite_value_action not in {"raise", "skip-window"}:
        raise ValueError("non_finite_value_action must be 'raise' or 'skip-window'")


def _build_effective_configuration(
    recipe: TrainingRecipe,
    state: TrainingState,
    process: ProcessContext,
    training_loader: DataLoader[Any],
    evaluation_loader: DataLoader[Any] | None,
    budget: TrainingBudget,
) -> EffectiveConfiguration:
    return EffectiveConfiguration(
        rank=process.global_rank,
        world_size=process.world_size,
        device=str(process.device),
        model_class=type(state.raw_model).__name__,
        model_parameters=sum(
            parameter.numel() for parameter in state.raw_model.parameters()
        ),
        trainable_parameters=sum(
            parameter.numel()
            for parameter in state.raw_model.parameters()
            if parameter.requires_grad
        ),
        training_loader=_loader_facts(training_loader, include_samples=True),
        evaluation_loader=(
            _loader_facts(evaluation_loader, include_samples=True)
            if evaluation_loader is not None
            else None
        ),
        minimum_training_batches_per_rank=budget.minimum_batches_per_rank,
        required_training_batches_per_rank=budget.required_batches_per_rank,
        global_batch_size_per_update=(
            recipe.training_phase.loader_config.per_process_batch_size
            * process.world_size
            * budget.accumulation_steps
        ),
        updates_per_epoch=budget.updates_per_epoch,
        optimizer=type(state.optimizer).__name__,
        optimizer_source=(
            "custom factory"
            if recipe.create_optimizer is not None
            else "runner default"
        ),
        optimizer_parameter_groups=[
            _json_component_value(
                {key: value for key, value in group.items() if key != "params"}
            )
            for group in state.optimizer.param_groups
        ],
        scheduler=type(state.learning_rate_scheduler).__name__,
        scheduler_source=(
            "custom factory"
            if recipe.create_learning_rate_scheduler is not None
            else "runner default: linear warmup + half-cosine"
        ),
        gradient_scaler_enabled=state.gradient_scaler.is_enabled(),
        evaluation_weight_source=("ema" if state.ema_model is not None else "raw"),
        training_processes=[],
    )


def _loader_facts(
    loader: DataLoader[Any], include_samples: bool = False
) -> LoaderFacts:
    return LoaderFacts(
        batches_per_rank=len(loader),
        batch_size_per_process=cast(int, loader.batch_size),
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        persistent_workers=loader.persistent_workers,
        drop_last_batch=loader.drop_last,
        samples=(len(cast(Sized, loader.dataset)) if include_samples else None),
    )


def _json_component_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {key: _json_component_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_component_value(item) for item in value]
    return value
