"""Build deterministic process-local training and evaluation DataLoaders."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sized
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler

from .contracts import DataLoaderConfig, EvaluationPhase, TrainingPhase
from .distributed_context import DistributedRunContext

__all__: list[str] = []


class _DistributedEvaluationSampler(Sampler[int]):
    """Partition evaluation indices across ranks without padding duplicates."""

    def __init__(self, dataset_size: int, global_rank: int, world_size: int) -> None:
        self.dataset_size = dataset_size
        self.global_rank = global_rank
        self.world_size = world_size

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.global_rank, self.dataset_size, self.world_size))

    def __len__(self) -> int:
        remaining = max(self.dataset_size - self.global_rank, 0)
        return math.ceil(remaining / self.world_size)


def create_training_data_loader(
    phase: TrainingPhase, context: DistributedRunContext, random_seed: int
) -> DataLoader[Any]:
    """Create a shuffled loader with equal distributed training shards."""
    # World-size-one sampling retains set_epoch semantics for deterministic
    # epoch-boundary resume without initializing a process group.
    sampler = DistributedSampler(
        phase.dataset,
        num_replicas=context.world_size,
        rank=context.global_rank,
        shuffle=True,
        seed=random_seed,
        drop_last=phase.drop_last_batch,
    )

    return _create_data_loader(
        dataset=phase.dataset,
        data_loader_config=phase.data_loader,
        context=context,
        random_seed=random_seed,
        sampler=sampler,
        should_shuffle=False,
        should_drop_last=phase.drop_last_batch,
        collate_fn=phase.collate_fn,
    )


def create_evaluation_data_loader(
    phase: EvaluationPhase, context: DistributedRunContext, random_seed: int
) -> DataLoader[Any]:
    """Create a stable evaluation loader that never duplicates samples."""
    sampler: Sampler[int] | None
    if context.is_distributed:
        sampler = _DistributedEvaluationSampler(
            dataset_size=len(cast(Sized, phase.dataset)),
            global_rank=context.global_rank,
            world_size=context.world_size,
        )
    else:
        sampler = None

    return _create_data_loader(
        dataset=phase.dataset,
        data_loader_config=phase.data_loader,
        context=context,
        random_seed=random_seed,
        sampler=sampler,
        should_shuffle=False,
        should_drop_last=False,
        collate_fn=phase.collate_fn,
    )


def set_training_sampler_epoch(
    data_loader: DataLoader[Any], epoch_index: int
) -> None:
    """Advance a distributed training sampler's deterministic shuffle epoch."""
    sampler = data_loader.sampler
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch_index)


def _create_data_loader(
    *,
    dataset: Any,
    data_loader_config: DataLoaderConfig,
    context: DistributedRunContext,
    random_seed: int,
    sampler: Sampler[int] | None,
    should_shuffle: bool,
    should_drop_last: bool,
    collate_fn: Any,
) -> DataLoader[Any]:
    pin_memory = data_loader_config.pin_memory
    if pin_memory is None:
        pin_memory = context.device.type == "cuda"

    persistent_workers = data_loader_config.persistent_workers
    if persistent_workers is None:
        persistent_workers = data_loader_config.num_workers > 0

    generator = torch.Generator()
    generator.manual_seed(random_seed + context.global_rank)

    return DataLoader(
        dataset,
        batch_size=data_loader_config.per_process_batch_size,
        shuffle=should_shuffle,
        sampler=sampler,
        num_workers=data_loader_config.num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=should_drop_last,
        worker_init_fn=_seed_data_loader_worker,
        generator=generator,
    )


def _seed_data_loader_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
