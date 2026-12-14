"""Rank-one Viterbi path planning over segmented rows."""

from collections.abc import Iterable, Sequence

import torch
from torch import Tensor

from .kbest import plan_k_best_paths
from .paths import PathResult, PathTransition

__all__ = ["plan_path", "plan_component_paths"]


def plan_path(
    unary_scores: Sequence[Tensor | None],
    transitions: Iterable[Tensor | PathTransition | None],
    *,
    motion_weight: float,
    dtype: torch.dtype = torch.float32,
) -> PathResult:
    """Resolve one best path with the shared ranked Viterbi recurrence.

    Parameters
    ----------
    unary_scores, transitions, motion_weight
        See plan_k_best_paths for CPU score, failure, and segmentation semantics.

    Returns
    -------
    PathResult
        Single best path per segment and one-dimensional node diagnostics.
        Ties choose the first candidate in input order.
    """
    return plan_k_best_paths(
        unary_scores, transitions, motion_weight=motion_weight, k=1, dtype=dtype
    ).best


def plan_component_paths(
    unary_scores: Sequence[Tensor | None],
    transitions: Iterable[PathTransition | None],
    *,
    motion_weight: float,
    components: int,
    dtype: torch.dtype = torch.float32,
) -> tuple[PathResult, ...]:
    """Solve independent rank-one paths in one batched recurrence.

    Parameters
    ----------
    unary_scores, transitions
        CPU scores (F,M_t), edges (F,M_previous,M_current), and optional
        per-source supports (F,M_previous,M_current,E). None retains the
        shared failed-row and segment boundaries of plan_path.
    dtype : torch.dtype
        Precision for an entirely failed or empty sequence; otherwise inferred.
    motion_weight, components
        Edge multiplier and independent component count F.

    Returns
    -------
    tuple[PathResult, ...]
        One path per component. Max-before-unary arithmetic, first-index ties,
        diagnostics and O(T*F*M) retained lattice match separate plan_path calls.
    """
    dtype = next((value.dtype for value in unary_scores if value is not None), dtype)
    count = len(unary_scores)
    chosen = torch.full((components, count), -1, dtype=torch.long)
    segments = torch.full((count,), -1, dtype=torch.long)
    pointers: list[Tensor] = []
    cumulative: list[Tensor] = []
    incoming: list[Tensor] = []
    sources: list[Tensor] = []
    selected_motion = torch.zeros(components, count, dtype=dtype)
    selected_sources = [
        torch.empty(components, 0, dtype=dtype) for _ in range(count)
    ]
    component = torch.arange(components)
    segment, start = -1, 0

    def finish(last: int) -> None:
        if last < start:
            return
        index = cumulative[last].argmax(-1)
        for row in range(last, start - 1, -1):
            chosen[:, row] = index
            selected_motion[:, row] = incoming[row][component, index]
            selected_sources[row] = sources[row][component, index]
            index = pointers[row][component, index]

    edges = iter(transitions)
    for t, unary in enumerate(unary_scores):
        edge = None if t == 0 else next(edges)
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
            pointers.append(torch.empty(components, 0, dtype=torch.long))
            cumulative.append(torch.empty(components, 0, dtype=dtype))
            incoming.append(torch.empty(components, 0, dtype=dtype))
            sources.append(torch.empty(components, 0, 0, dtype=dtype))
            start = t + 1
            continue
        if connects and edge is not None:
            values, previous = (
                cumulative[t - 1][..., None] + motion_weight * edge.scores
            ).max(-2)
            cumulative.append(values + unary)
            pointers.append(previous)
            current = torch.arange(unary.shape[-1])
            incoming.append(edge.scores[component[:, None], previous, current])
            sources.append(
                edge.per_view_support[component[:, None], previous, current]
            )
        else:
            segment += 1
            cumulative.append(unary.clone())
            pointers.append(torch.full_like(unary, -1, dtype=torch.long))
            incoming.append(torch.zeros_like(unary))
            sources.append(unary.new_empty(*unary.shape, 0))
        segments[t] = segment
    finish(count - 1)
    return tuple(
        PathResult(
            chosen[f],
            segments.clone(),
            [v[f] for v in pointers],
            [v[f] for v in cumulative],
            selected_motion[f],
            [v[f] for v in selected_sources],
        )
        for f in range(components)
    )
