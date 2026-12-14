"""Exact K-best Viterbi paths with a ranked predecessor lattice."""

from collections.abc import Iterable, Sequence

import torch
from torch import Tensor

from .paths import KBestPathResult, PathResult, PathTransition, SegmentPaths

__all__ = ["plan_k_best_paths"]


def _ranked_max(values: Tensor, k: int) -> tuple[Tensor, Tensor]:
    if k == 1:
        scores, indices = values.max(dim=0, keepdim=True)
        return scores, indices
    indices = values.argsort(dim=0, descending=True, stable=True)[:k]
    return values.gather(0, indices), indices


def plan_k_best_paths(
    unary_scores: Sequence[Tensor | None],
    transitions: Iterable[Tensor | PathTransition | None],
    *,
    motion_weight: float,
    k: int,
    dtype: torch.dtype = torch.float32,
) -> KBestPathResult:
    """Resolve exact K-best paths independently within each continuous segment.

    Keep up to k histories at every node, including histories sharing an
    endpoint. Both predecessor node and predecessor rank permit independent
    traceback. This is exact for the supplied first-order additive scores.

    Parameters
    ----------
    unary_scores : sequence
        CPU floating tensors (M_t,), with M_t >= 1, or None for failed rows.
        Larger scores are better. Inputs are not mutated.
    transitions : iterable
        One CPU (M_previous, M_current) tensor or PathTransition per row after
        row zero. None starts a new segment; edges touching failed rows are
        ignored. PathTransition optionally supplies physical-source diagnostics.
    motion_weight : float
        Expected nonnegative edge multiplier, applied once per transition.
    dtype : torch.dtype
        Floating dtype for empty/failed outputs without scores to infer from.
        Nonempty offline paths infer precision from their unary tensors.
    k : int
        Positive maximum number of distinct histories per node and paths per
        segment. Fewer paths are returned when fewer exist.

    Returns
    -------
    KBestPathResult
        Ranked paths, full predecessor lattice, and a legacy single-path view.

    Raises
    ------
    ValueError
        If k is less than one.

    Notes
    -----
    Ties prefer the earlier predecessor node, then its earlier history rank;
    final ties prefer the earlier endpoint, then rank. K=1 preserves the legacy
    max-before-unary arithmetic and tie order. Storage scales with T*M*k for
    the lattice, excluding optional per-source diagnostics and input scores.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    dtype = next((value.dtype for value in unary_scores if value is not None), dtype)
    count = len(unary_scores)
    chosen = torch.full((count,), -1, dtype=torch.long)
    segments = torch.full_like(chosen, -1)
    pointers: list[Tensor] = []
    ranks: list[Tensor] = []
    cumulative: list[Tensor] = []
    paths: list[SegmentPaths] = []
    incoming: list[Tensor] = []
    incoming_sources: list[Tensor] = []
    selected_sources = [torch.empty(0, dtype=dtype) for _ in range(count)]
    selected_motion = torch.zeros(count, dtype=dtype)
    segment = -1
    start = 0

    def finish(last: int) -> None:
        if last < start:
            return
        scores, endpoints = _ranked_max(cumulative[last].reshape(-1), k)
        node = endpoints // cumulative[last].shape[1]
        rank = endpoints % cumulative[last].shape[1]
        indices = torch.empty(len(endpoints), last - start + 1, dtype=torch.long)
        for row in range(last, start - 1, -1):
            indices[:, row - start] = node
            node, rank = pointers[row][node, rank], ranks[row][node, rank]
        paths.append(SegmentPaths(start, last + 1, indices, scores))
        chosen[start : last + 1] = indices[0]
        for row in range(last, start - 1, -1):
            selected_motion[row] = incoming[row][chosen[row]]
            selected_sources[row] = incoming_sources[row][chosen[row]]

    edges = iter(transitions)
    for t, unary in enumerate(unary_scores):
        transition = None if t == 0 else next(edges)
        edge = (
            transition.scores
            if isinstance(transition, PathTransition)
            else transition
        )
        connects = (
            t > 0
            and unary is not None
            and unary_scores[t - 1] is not None
            and edge is not None
        )
        if not connects:
            finish(t - 1)
            start = t
        if unary is None:
            pointers.append(torch.empty(0, 0, dtype=torch.long))
            ranks.append(torch.empty(0, 0, dtype=torch.long))
            cumulative.append(torch.empty(0, 0, dtype=dtype))
            incoming.append(torch.empty(0, dtype=dtype))
            incoming_sources.append(torch.empty(0, 0, dtype=dtype))
            start = t + 1
            continue
        if connects and edge is not None:
            previous = cumulative[t - 1]
            values, flat_predecessor = _ranked_max(
                (previous[:, :, None] + motion_weight * edge[:, None, :]).flatten(
                    0, 1
                ),
                k,
            )
            predecessor = (flat_predecessor // previous.shape[1]).T
            cumulative.append(values.T + unary[:, None])
            pointers.append(predecessor)
            ranks.append((flat_predecessor % previous.shape[1]).T)
            incoming.append(edge[predecessor[:, 0], torch.arange(len(unary))])
            incoming_sources.append(
                transition.per_view_support[
                    predecessor[:, 0], torch.arange(len(unary))
                ]
                if isinstance(transition, PathTransition)
                else unary.new_empty(len(unary), 0)
            )
        else:
            segment += 1
            cumulative.append(unary[:, None].clone())
            pointers.append(torch.full((len(unary), 1), -1, dtype=torch.long))
            ranks.append(torch.full((len(unary), 1), -1, dtype=torch.long))
            incoming.append(torch.zeros_like(unary))
            incoming_sources.append(unary.new_empty(len(unary), 0))
        segments[t] = segment
    finish(count - 1)
    best = PathResult(
        chosen,
        segments,
        [value[:, 0] if value.numel() else value.flatten() for value in pointers],
        [value[:, 0] if value.numel() else value.flatten() for value in cumulative],
        selected_motion,
        selected_sources,
    )
    return KBestPathResult(best, paths, pointers, ranks, cumulative)
