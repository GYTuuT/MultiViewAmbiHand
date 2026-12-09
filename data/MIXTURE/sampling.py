"""Apportion training visits and refill the shared epoch index in source order."""

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from torch import Tensor

from .recipe import Branch


def training_visit_counts(
    branches: Mapping[str, Branch], epoch_size: int, include_left: bool
) -> dict[str, int]:
    """Allocate in full recipe order, then transfer excluded branches' integer visits."""
    weights = [branch.weight for branch in branches.values()]
    if not any(weights):
        raise ValueError(
            "training mixture needs at least one positive branch weight"
        )
    counts = dict(
        zip(
            branches,
            allocate_sample_counts(epoch_size, weights).tolist(),
            strict=True,
        )
    )
    if not include_left:
        for name, branch in branches.items():
            target = branch.transfer_visits_to
            if target is not None:
                if (
                    target not in branches
                    or branches[target].transfer_visits_to is not None
                ):
                    raise ValueError(
                        f"branch {name!r} needs an enabled transfer target, got {target!r}"
                    )
                counts[target] += counts.pop(name)
    return counts


def fill_epoch_visits(
    epoch_indices: Tensor,
    cumulative_sizes: Sequence[int],
    counts: Sequence[int],
    sampling_seed: int,
    epoch: int,
    *,
    moment_groups: Mapping[int, tuple[NDArray[np.int64], NDArray[np.int64]]]
    | None = None,
) -> None:
    """Write concatenated candidate indices in place so persistent workers see the epoch."""
    rng = np.random.default_rng(np.random.SeedSequence([sampling_seed, epoch]))
    visits = epoch_indices.numpy()
    visit_start = source_start = 0
    for source_idx, (count, source_end) in enumerate(
        zip(counts, cumulative_sizes, strict=True)
    ):
        if moment_groups is not None and source_idx in moment_groups:
            rows, offsets = moment_groups[source_idx]
            selected = sample_moment_rows(rows, offsets, count, rng)
        else:
            selected = sample_rows(source_end - source_start, count, rng)
        visits[visit_start : visit_start + count] = selected + source_start
        visit_start += count
        source_start = source_end


def allocate_sample_counts(size: int, weights: Sequence[float]) -> NDArray[np.int64]:
    """Apportion all visits by weight, assigning largest fractional remainders."""
    proportions = np.asarray(weights, dtype=np.float64)
    quotas = size * proportions / proportions.sum()
    counts = np.floor(quotas).astype(np.int64)
    remainder = size - int(counts.sum())
    counts[np.argsort(-(quotas - counts), kind="stable")[:remainder]] += 1
    return counts


def sample_rows(
    size: int, count: int, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Visit every row in shuffled cycles before repeating any row."""
    selected = np.empty(count, dtype=np.int64)
    for start in range(0, count, size):
        take = min(size, count - start)
        selected[start : start + take] = rng.permutation(size)[:take]
    return selected


def group_moment_rows(
    frame_indexmap: NDArray[np.int64],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Group local rows by sequence and source frame, pooling camera views."""
    rows = np.lexsort((frame_indexmap[:, 2], frame_indexmap[:, 0]))
    moments = frame_indexmap[rows][:, (0, 2)]
    boundaries = np.flatnonzero(np.any(moments[1:] != moments[:-1], axis=1)) + 1
    offsets = np.concatenate(([0], boundaries, [len(rows)])).astype(np.int64)
    return rows, offsets


def sample_moment_rows(
    rows: NDArray[np.int64],
    offsets: NDArray[np.int64],
    count: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Balance visits across moments, shuffling views within each moment."""
    moment_count = len(offsets) - 1
    visits = np.full(moment_count, count // moment_count, dtype=np.int64)
    visits[rng.permutation(moment_count)[: count % moment_count]] += 1
    selected = np.empty(count, dtype=np.int64)
    position = 0
    for start, end, take in zip(offsets[:-1], offsets[1:], visits, strict=False):
        local_rows = sample_rows(int(end - start), int(take), rng)
        selected[position : position + take] = rows[start + local_rows]
        position += int(take)
    return selected
