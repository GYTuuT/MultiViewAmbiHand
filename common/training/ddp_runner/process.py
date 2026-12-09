"""Distributed process context and rank-local device identity."""

from __future__ import annotations

import os
import random
import socket
from dataclasses import dataclass, field
from datetime import timedelta
from types import TracebackType
import numpy as np
import torch
import torch.distributed as dist

__all__ = ["ProcessContext"]


@dataclass(slots=True)
class ProcessContext:
    """Own process-group lifetime and rank-local device identity.

    The context treats launcher environment variables as the authority for
    distributed identity and a caller-provided PyTorch initialization URL as the
    authority for rendezvous. A world size of one selects a local device without
    initializing a process group, so the same entry script remains debugger
    friendly.

    Parameters
    ----------
    global_rank : int
        Rank across the complete worker group.
    local_rank : int
        Rank within the current node and CUDA device index when CUDA is active.
    world_size : int
        Number of participating worker processes.
    device : torch.device
        Device owned by the current process.
    is_distributed : bool
        Whether collectives are active for a multi-process group.
    is_main_process : bool
        Whether this process owns user-facing logs and artifact writes.

    Notes
    -----
    Call :meth:`close` or use the object as a context manager. Only process groups
    created by :meth:`from_environment` are destroyed by this object.
    """

    global_rank: int
    local_rank: int
    world_size: int
    device: torch.device
    is_distributed: bool
    is_main_process: bool
    _owns_process_group: bool = field(repr=False, default=False)

    @classmethod
    def from_environment(
        cls,
        timeout_seconds: int,
        process_group_initialization_method: str = "env://",
    ) -> ProcessContext:
        """Initialize rank and device state from the current process environment.

        Parameters
        ----------
        timeout_seconds : int
            Timeout applied when a multi-process group is initialized.
        process_group_initialization_method : str, default="env://"
            PyTorch rendezvous URL forwarded to process-group initialization.
            Ignored when ``WORLD_SIZE`` is one. The external launcher must make
            the endpoint available to every participating worker.

        Returns
        -------
        ProcessContext
            Context describing the current process and any active process group.

        Raises
        ------
        RuntimeError
            If a multi-process environment omits required rank variables or
            requests an unavailable CUDA device.

        Side Effects
        ------------
        Selects the rank-local CUDA device and initializes a process group when
        ``WORLD_SIZE`` is greater than one.
        """
        if dist.is_initialized():
            world_size = dist.get_world_size()
            global_rank = dist.get_rank()
            local_rank = int(os.environ.get("LOCAL_RANK", global_rank))
            device = _select_process_device(local_rank)
            return cls(
                global_rank=global_rank,
                local_rank=local_rank,
                world_size=world_size,
                device=device,
                is_distributed=world_size > 1,
                is_main_process=global_rank == 0,
                _owns_process_group=False,
            )

        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size <= 0:
            raise RuntimeError("WORLD_SIZE must be positive")

        if world_size == 1:
            device = _select_process_device(local_rank=0)
            return cls(
                global_rank=0,
                local_rank=0,
                world_size=1,
                device=device,
                is_distributed=False,
                is_main_process=True,
                _owns_process_group=False,
            )

        missing = [name for name in ("RANK", "LOCAL_RANK") if name not in os.environ]
        if missing:
            names = ", ".join(missing)
            raise RuntimeError(
                f"distributed execution requires environment variables: {names}"
            )

        global_rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        device = _select_process_device(local_rank)
        backend = "nccl" if device.type == "cuda" else "gloo"
        if device.type == "cuda":
            dist.init_process_group(
                backend=backend,
                init_method=process_group_initialization_method,
                rank=global_rank,
                world_size=world_size,
                timeout=timedelta(seconds=timeout_seconds),
                device_id=device,
            )
        else:
            dist.init_process_group(
                backend=backend,
                init_method=process_group_initialization_method,
                rank=global_rank,
                world_size=world_size,
                timeout=timedelta(seconds=timeout_seconds),
            )

        return cls(
            global_rank=global_rank,
            local_rank=local_rank,
            world_size=world_size,
            device=device,
            is_distributed=True,
            is_main_process=global_rank == 0,
            _owns_process_group=True,
        )

    def seed_random_generators(self, random_seed: int) -> int:
        """Seed process-local Python, NumPy, and PyTorch random generators.

        Distinct rank offsets prevent data augmentation and stochastic model
        operations from sharing random streams across workers.

        Parameters
        ----------
        random_seed : int
            Run-level base seed.

        Returns
        -------
        int
            Rank-specific seed applied by this process.

        Side Effects
        ------------
        Mutates the global Python, NumPy, PyTorch CPU, and available CUDA random
        generator states.
        """
        process_seed = random_seed + self.global_rank
        random.seed(process_seed)
        np.random.seed(process_seed % (2**32))
        torch.manual_seed(process_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(process_seed)
        return process_seed

    def gather_process_info(self) -> list[dict[str, int | str]]:
        """Collect training-process identities for the startup summary.

        Every rank must call this once before rank-zero reporting. Records are
        ordered by global rank and contain rank, host, device, PID, parent PID,
        and OS process-group ID. IDs describe the current Linux process
        namespace; they do not enumerate DataLoader workers or track liveness.

        Side Effects
        ------------
        Joins an object all-gather when distributed. Local execution performs
        no communication.
        """
        local_info: dict[str, int | str] = {
            "rank": self.global_rank,
            "host": socket.gethostname(),
            "device": str(self.device),
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "pgid": os.getpgrp(),
        }
        if not self.is_distributed:
            return [local_info]
        processes: list[dict[str, int | str]] = [{} for _ in range(self.world_size)]
        dist.all_gather_object(processes, local_info)
        return processes

    def any_rank_true(self, local_flag: bool | torch.Tensor) -> bool:
        """Reduce a bool or scalar boolean tensor, then read the global decision."""
        if not self.is_distributed:
            return bool(local_flag)
        flag_tensor = torch.as_tensor(
            local_flag, dtype=torch.int32, device=self.device
        )
        dist.all_reduce(flag_tensor, op=dist.ReduceOp.MAX)
        return bool(flag_tensor.item())

    def barrier(self) -> None:
        """Synchronize participating ranks when distributed execution is active."""
        if not self.is_distributed:
            return
        if self.device.type == "cuda":
            dist.barrier(device_ids=[self.local_rank])
        else:
            dist.barrier()

    def close(self) -> None:
        """Destroy the process group when this context created it."""
        if self._owns_process_group and dist.is_initialized():
            dist.destroy_process_group()
            self._owns_process_group = False

    def __enter__(self) -> ProcessContext:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def _select_process_device(local_rank: int) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")

    device_count = torch.cuda.device_count()
    if local_rank < 0 or local_rank >= device_count:
        raise RuntimeError(
            f"LOCAL_RANK {local_rank} is outside {device_count} visible CUDA devices"
        )
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)
