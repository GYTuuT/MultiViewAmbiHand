"""Compose and execute one standardized single-process or DDP training run."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sized
from dataclasses import replace
from pathlib import Path
from typing import cast

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.elastic.multiprocessing.errors import record
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Dataset

from .checkpointing import TrainingCheckpointManager
from .contracts import TrainingRecipe, TrainingRunConfig, TrainingRunResult
from .data_loading import create_evaluation_data_loader, create_training_data_loader
from .distributed_context import DistributedRunContext
from .optimization import OptimizationRuntime
from .phase_execution import EvaluationEpochExecutor, TrainingEpochExecutor
from .run_logging import TrainingRunLogger

__all__ = ["run_training"]


RecipeBuilder = Callable[[DistributedRunContext], TrainingRecipe]


def _synchronize_output_directory(
    config: TrainingRunConfig, context: DistributedRunContext
) -> TrainingRunConfig:
    """Use rank zero's output directory throughout one distributed run.

    Business entry points may derive timestamped directories independently in
    each launcher process. Publishing rank zero's resolved path after process
    group initialization prevents second-boundary timing differences from
    splitting one run's artifacts across directories.

    Parameters
    ----------
    config : TrainingRunConfig
        Process-local configuration resolved before distributed initialization.
    context : DistributedRunContext
        Initialized rank and device context for the current process.

    Returns
    -------
    TrainingRunConfig
        The original single-process configuration or a frozen copy containing
        rank zero's output directory.

    Side Effects
    ------------
    Performs one trusted object broadcast when distributed execution is active.
    """
    if not context.is_distributed:
        return config

    serialized_directories: list[str | None] = [
        str(config.output_directory) if context.is_main_process else None
    ]
    dist.broadcast_object_list(serialized_directories, src=0, device=context.device)
    synchronized_directory = cast(str, serialized_directories[0])
    return replace(config, output_directory=Path(synchronized_directory))


class TrainingRunner:
    """Compose services under one ordered training-run lifecycle.

    The runner retains run-level responsibilities: validating the recipe and
    precision policy, constructing DataLoaders and the DDP wrapper, restoring
    state, scheduling epochs, and publishing checkpoints. Dedicated collaborators
    own optimization commits, phase-local loops, and user-facing log formatting,
    so mutable runtime state has one authoritative owner.

    Parameters
    ----------
    config : TrainingRunConfig
        Validated runner-owned execution policy.
    context : DistributedRunContext
        Rank and device identity for the current process.
    recipe : TrainingRecipe
        Process-local model, phase callables, and optional factories.

    Side Effects
    ------------
    Creates rank-zero run artifacts, moves and optionally wraps the model, builds
    mutable training components, restores a checkpoint when configured, and opens
    rank-local logging handlers.
    """

    def __init__(
        self,
        config: TrainingRunConfig,
        context: DistributedRunContext,
        recipe: TrainingRecipe,
    ) -> None:
        self.config = config
        self.context = context
        self.recipe = recipe
        self._validate_recipe()
        self._validate_precision_mode()

        self.checkpoint_manager = TrainingCheckpointManager(config.output_directory)
        serialized_config = self.checkpoint_manager.serialize_run_configuration(
            config, recipe.experiment_metadata
        )
        if context.is_main_process:
            config.output_directory.mkdir(parents=True, exist_ok=True)
            self.checkpoint_manager.write_run_configuration(serialized_config)
        context.barrier()
        self.run_logger = TrainingRunLogger(
            config.output_directory, context, config.metric_sigfigs
        )

        self.training_data_loader = create_training_data_loader(
            recipe.training_phase, context, config.random_seed
        )
        if len(self.training_data_loader) == 0:
            raise ValueError(
                "training DataLoader has no batches; adjust the dataset, batch "
                "size, world size, or drop_last_batch policy"
            )
        self.evaluation_data_loader = (
            create_evaluation_data_loader(
                recipe.evaluation_phase, context, config.random_seed
            )
            if recipe.evaluation_phase is not None
            else None
        )

        self.model = recipe.model.to(context.device)
        self.training_model = self._wrap_training_model()
        optimizer_steps_per_epoch = math.ceil(
            len(self.training_data_loader) / config.gradient_accumulation_steps
        )
        self.optimization = OptimizationRuntime(
            config, context, recipe, self.model, optimizer_steps_per_epoch
        )

        self.next_epoch_index = 0
        if config.resume_from_checkpoint is not None:
            self.next_epoch_index, optimizer_steps = (
                self.checkpoint_manager.load_checkpoint(
                    config.resume_from_checkpoint,
                    model=self.model,
                    optimizer=self.optimization.optimizer,
                    learning_rate_scheduler=(
                        self.optimization.learning_rate_scheduler
                    ),
                    gradient_scaler=self.optimization.gradient_scaler,
                    averaged_model=self.optimization.averaged_model,
                    map_location=context.device,
                )
            )
            self.optimization.restore_optimizer_steps(optimizer_steps)
            if self.next_epoch_index > config.num_epochs:
                raise ValueError(
                    "checkpoint next_epoch_index exceeds configured num_epochs"
                )

        self.training_epoch_executor = TrainingEpochExecutor(
            config,
            context,
            recipe.training_phase,
            self.training_model,
            self.training_data_loader,
            self.optimization,
            self.run_logger,
        )
        self.evaluation_epoch_executor = (
            EvaluationEpochExecutor(
                config,
                context,
                recipe.evaluation_phase,
                self.evaluation_data_loader,
                self.model,
                self.optimization,
                self.run_logger,
            )
            if (
                recipe.evaluation_phase is not None
                and self.evaluation_data_loader is not None
            )
            else None
        )

        self.run_logger.log_resolved_configuration(
            config,
            recipe,
            self.model,
            self.training_data_loader,
            self.evaluation_data_loader,
            self.optimization,
            self.next_epoch_index,
        )

    def run(self) -> TrainingRunResult:
        """Execute all remaining epochs and return globally reduced summaries.

        Returns
        -------
        TrainingRunResult
            Final progress and the most recent globally reduced phase metrics.

        Side Effects
        ------------
        Mutates the recipe model and optimization state. Rank zero writes logs,
        periodic full checkpoints, and ``model_weights.pt``.
        """
        final_training_metrics: dict[str, float] = {}
        final_evaluation_metrics: dict[str, float] = {}

        self.run_logger.log_training_loop_started()
        try:
            for epoch_index in range(self.next_epoch_index, self.config.num_epochs):
                epoch_started_at = time.perf_counter()
                final_training_metrics = self.training_epoch_executor.run_epoch(
                    epoch_index
                )
                completed_epoch_number = epoch_index + 1
                self.next_epoch_index = completed_epoch_number

                if self._should_evaluate(completed_epoch_number):
                    evaluation_executor = self.evaluation_epoch_executor
                    if evaluation_executor is not None:
                        final_evaluation_metrics = evaluation_executor.run_epoch(
                            epoch_index
                        )

                checkpoint_path: Path | None = None
                if self._should_save_checkpoint(completed_epoch_number):
                    checkpoint_path = self._save_checkpoint(completed_epoch_number)

                duration_seconds = time.perf_counter() - epoch_started_at
                self.run_logger.log_epoch_completed(
                    completed_epoch_number,
                    self.config.num_epochs,
                    duration_seconds,
                    checkpoint_path,
                )

            self.run_logger.log_run_completed(
                self.next_epoch_index, self.optimization.optimizer_steps
            )
        except Exception:
            self.run_logger.log_training_failure(
                self.next_epoch_index, self.optimization.optimizer_steps
            )
            raise
        finally:
            self.run_logger.close()

        return TrainingRunResult(
            output_directory=self.config.output_directory,
            completed_epochs=self.next_epoch_index,
            optimizer_steps=self.optimization.optimizer_steps,
            final_training_metrics=final_training_metrics,
            final_evaluation_metrics=final_evaluation_metrics,
        )

    def _save_checkpoint(self, completed_epoch_number: int) -> Path | None:
        checkpoint_path: Path | None = None
        if self.context.is_main_process:
            checkpoint_path = self.checkpoint_manager.save_checkpoint(
                completed_epoch_number=completed_epoch_number,
                next_epoch_index=self.next_epoch_index,
                optimizer_steps=self.optimization.optimizer_steps,
                model=self.model,
                optimizer=self.optimization.optimizer,
                learning_rate_scheduler=(self.optimization.learning_rate_scheduler),
                gradient_scaler=self.optimization.gradient_scaler,
                averaged_model=self.optimization.averaged_model,
            )
        self.context.barrier()
        return checkpoint_path

    def _should_evaluate(self, completed_epoch_number: int) -> bool:
        if self.recipe.evaluation_phase is None:
            return False
        return (
            completed_epoch_number % self.config.evaluate_every_n_epochs == 0
            or completed_epoch_number == self.config.num_epochs
        )

    def _should_save_checkpoint(self, completed_epoch_number: int) -> bool:
        return (
            completed_epoch_number % self.config.checkpoint_every_n_epochs == 0
            or completed_epoch_number == self.config.num_epochs
        )

    def _wrap_training_model(self) -> nn.Module:
        if not self.context.is_distributed:
            return self.model
        if self.context.device.type == "cuda":
            return DistributedDataParallel(
                self.model,
                device_ids=[self.context.local_rank],
                output_device=self.context.local_rank,
            )
        return DistributedDataParallel(self.model)

    def _validate_recipe(self) -> None:
        if not isinstance(self.recipe.model, nn.Module):
            raise TypeError("TrainingRecipe.model must be torch.nn.Module")
        if not isinstance(self.recipe.training_phase.dataset, Dataset):
            raise TypeError("training_phase.dataset must be a map-style Dataset")
        if not isinstance(cast(object, self.recipe.training_phase.dataset), Sized):
            raise TypeError("training_phase.dataset must implement __len__")
        if not callable(self.recipe.training_phase.training_step):
            raise TypeError("training_phase.training_step must be callable")
        if self.recipe.create_optimizer is not None and not callable(
            self.recipe.create_optimizer
        ):
            raise TypeError("create_optimizer must be callable when provided")
        evaluation_phase = self.recipe.evaluation_phase
        if evaluation_phase is not None:
            if not isinstance(evaluation_phase.dataset, Dataset):
                raise TypeError(
                    "evaluation_phase.dataset must be a map-style Dataset"
                )
            if not isinstance(cast(object, evaluation_phase.dataset), Sized):
                raise TypeError("evaluation_phase.dataset must implement __len__")
            if not callable(evaluation_phase.evaluation_step):
                raise TypeError("evaluation_phase.evaluation_step must be callable")

    def _validate_precision_mode(self) -> None:
        if self.config.precision == "float32":
            return
        if self.context.device.type != "cuda":
            raise RuntimeError(
                f"precision '{self.config.precision}' requires a CUDA device"
            )
        if (self.config.precision == "bfloat16-mixed") and (
            not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError(
                "precision 'bfloat16-mixed' is unsupported by this CUDA device"
            )


def run_training(
    config: TrainingRunConfig, build_training_recipe: RecipeBuilder
) -> TrainingRunResult:
    """Build and execute one process-local share of a training run.

    ``python train.py`` executes without a process group. An external launcher
    such as ``torchrun`` sets the environment variables that activate DDP and
    owns the configured rendezvous endpoint, so this function never spawns or
    serializes user objects itself.

    Parameters
    ----------
    config : TrainingRunConfig
        Runner-owned policy and output location.
    build_training_recipe : Callable[[DistributedRunContext], TrainingRecipe]
        Process-local task builder called after device selection and seeding.

    Returns
    -------
    TrainingRunResult
        Final progress and globally reduced phase metrics on every rank.

    Raises
    ------
    RuntimeError
        If distributed initialization, precision selection, or a synchronized
        peer operation fails.
    FloatingPointError
        If configured non-finite handling requires training to stop.

    Side Effects
    ------------
    Initializes and later destroys a multi-process group when an external
    launcher activates distributed execution, seeds process random generators,
    selects a CUDA device, trains the recipe model, and writes rank-zero
    artifacts.
    """
    result = _run_training_with_error_recording(config, build_training_recipe)
    return cast(TrainingRunResult, result)


@record
def _run_training_with_error_recording(
    config: TrainingRunConfig, build_training_recipe: RecipeBuilder
) -> TrainingRunResult:
    if not callable(build_training_recipe):
        raise TypeError("build_training_recipe must be callable")
    context = DistributedRunContext.initialize(
        timeout_seconds=config.process_group_timeout_seconds,
        process_group_initialization_method=(
            config.process_group_initialization_method
        ),
    )
    with context:
        config = _synchronize_output_directory(config, context)
        context.seed_process(config.random_seed)
        recipe = build_training_recipe(context)
        if not isinstance(recipe, TrainingRecipe):
            raise TypeError("build_training_recipe must return TrainingRecipe")
        runner = TrainingRunner(config, context, recipe)
        return runner.run()
