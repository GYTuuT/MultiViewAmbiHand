"""DataLoader construction, sharding, worker seeding, and device placement."""

import math
import random
from collections.abc import Iterator, Mapping, Sized
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler

from ..process import ProcessContext
from ..recipe import (
    CollateFunction,
    DataLoaderConfig,
    EvaluationPhase,
    TrainingPhase,
)

__all__ = [
    "create_evaluation_data_loader",
    "create_training_data_loader",
    "create_training_iterator",
    "move_batch_to_device",
    "set_training_sampler_epoch",
]


def create_training_data_loader(
    phase: TrainingPhase, process: ProcessContext, random_seed: int
) -> DataLoader[Any]:
    """Create a shuffled loader with equal distributed training shards."""
    persistent_workers = _resolve_persistent_workers(phase.loader_config)
    # World-size-one sampling retains set_epoch semantics for deterministic
    # epoch-boundary resume without initializing a process group.
    sampler = _TrainingSampler(
        phase.dataset,
        num_replicas=process.world_size,
        rank=process.global_rank,
        shuffle=True,
        seed=random_seed,
        drop_last=phase.drop_last_batch,
        defer_dataset_epoch=persistent_workers,
    )
    return _build_data_loader(
        dataset=phase.dataset,
        loader_config=phase.loader_config,
        process=process,
        random_seed=random_seed,
        sampler=sampler,
        drop_last=phase.drop_last_batch,
        collate_fn=phase.collate_fn,
        persistent_workers=persistent_workers,
    )


def create_evaluation_data_loader(
    phase: EvaluationPhase, process: ProcessContext, random_seed: int
) -> DataLoader[Any]:
    """Create a stable evaluation loader that never duplicates samples."""
    sampler: Sampler[int] | None
    if process.is_distributed:
        sampler = _DistributedEvaluationSampler(
            dataset_size=len(cast(Sized, phase.dataset)),
            global_rank=process.global_rank,
            world_size=process.world_size,
        )
    else:
        sampler = None
    return _build_data_loader(
        dataset=phase.dataset,
        loader_config=phase.loader_config,
        process=process,
        random_seed=random_seed,
        sampler=sampler,
        drop_last=False,
        collate_fn=phase.collate_fn,
        persistent_workers=_resolve_persistent_workers(phase.loader_config),
    )


def set_training_sampler_epoch(loader: DataLoader[Any], epoch_index: int) -> None:
    """Advance a distributed training sampler's deterministic shuffle epoch."""
    sampler = loader.sampler
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch_index)


def create_training_iterator(
    loader: DataLoader[Any], epoch_index: int
) -> Iterator[Any]:
    """Create a training iterator after updating the dataset's epoch state.

    Non-persistent workers and in-process loading read the dataset after this
    call, so their hook must run before the iterator starts. Persistent workers
    outlive the iterator and receive the hook from ``_TrainingSampler`` only
    after PyTorch retires the previous epoch's prefetch work.
    """
    if not loader.persistent_workers:
        dataset_set_epoch = getattr(loader.dataset, "set_epoch", None)
        if callable(dataset_set_epoch):
            dataset_set_epoch(epoch_index)
    return iter(loader)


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


class _TrainingSampler(DistributedSampler):
    """Refresh persistent-worker dataset epoch at a safe prefetch boundary.

    PyTorch's persistent-worker reset retires old prefetch work before requesting
    those indices. The generator defers the dataset hook to that safe boundary.
    Non-persistent workers copy the dataset at iterator creation, so
    ``create_training_iterator`` runs their hook before that copy instead.
    """

    def __init__(
        self,
        dataset: Dataset[Any],
        *,
        num_replicas: int,
        rank: int,
        shuffle: bool,
        seed: int,
        drop_last: bool,
        defer_dataset_epoch: bool,
    ) -> None:
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
        self.defer_dataset_epoch = defer_dataset_epoch

    def __iter__(self) -> Iterator[int]:
        if self.defer_dataset_epoch:
            dataset_set_epoch = getattr(self.dataset, "set_epoch", None)
            if callable(dataset_set_epoch):
                dataset_set_epoch(self.epoch)
        yield from super().__iter__()


def _resolve_persistent_workers(loader_config: DataLoaderConfig) -> bool:
    if loader_config.persistent_workers is None:
        return loader_config.num_workers > 0
    return loader_config.persistent_workers


def _build_data_loader(
    *,
    dataset: Any,
    loader_config: DataLoaderConfig,
    process: ProcessContext,
    random_seed: int,
    sampler: Sampler[int] | None,
    drop_last: bool,
    collate_fn: CollateFunction | None,
    persistent_workers: bool,
) -> DataLoader[Any]:
    pin_memory = loader_config.pin_memory
    if pin_memory is None:
        pin_memory = process.device.type == "cuda"

    generator = torch.Generator()
    generator.manual_seed(random_seed + process.global_rank)

    return DataLoader(
        dataset,
        batch_size=loader_config.per_process_batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=loader_config.num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=drop_last,
        worker_init_fn=_seed_data_loader_worker,
        generator=generator,
    )


def _seed_data_loader_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def move_batch_to_device(batch: Any, device: torch.device) -> Any:
    """Recursively move tensor leaves onto the device.

    Mappings, tuples, namedtuples, and lists are rebuilt with moved
    leaves; any other value passes through unchanged.
    """
    if isinstance(batch, torch.Tensor):
        return batch.to(device=device, non_blocking=True)
    if isinstance(batch, Mapping):
        return {
            key: move_batch_to_device(value, device) for key, value in batch.items()
        }
    if isinstance(batch, tuple):
        moved_values = tuple(move_batch_to_device(value, device) for value in batch)
        if hasattr(batch, "_fields"):
            return type(batch)(*moved_values)
        return moved_values
    if isinstance(batch, list):
        return [move_batch_to_device(value, device) for value in batch]
    return batch
