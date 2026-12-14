"""Path-planning value objects shared by offline, online and hand selection."""

from dataclasses import dataclass

from torch import Tensor

__all__ = [
    "PathTransition",
    "PathResult",
    "SegmentPaths",
    "KBestPathResult",
    "PathCommit",
]


@dataclass(frozen=True, eq=False)
class PathTransition:
    """CPU edge scores and their optional per-view diagnostic supports."""

    scores: Tensor
    per_view_support: Tensor


@dataclass(frozen=True, eq=False)
class PathResult:
    """CPU path indices, segment IDs and per-node recurrence diagnostics.

    Failed rows have index/segment -1 and empty recurrence arrays. A segment
    start has predecessor -1 and zero incoming motion score. Cumulative
    scores are unshifted and include the current unary exactly once.
    """

    indices: Tensor
    segment_ids: Tensor
    predecessors: list[Tensor]
    cumulative_scores: list[Tensor]
    motion_scores: Tensor
    motion_per_view: list[Tensor]


@dataclass(frozen=True, eq=False)
class SegmentPaths:
    """Ranked distinct candidate sequences for one uninterrupted segment.

    Attributes
    ----------
    start, stop : int
        Half-open row bounds in the input sequence.
    indices : Tensor
        CPU int64 candidate indices, shape (P, stop-start), with P <= k.
        Paths may share prefixes or endpoints; identical paths are not repeated.
    scores : Tensor
        CPU cumulative energy scores, shape (P,), highest first.
    """

    start: int
    stop: int
    indices: Tensor
    scores: Tensor


@dataclass(frozen=True, eq=False)
class KBestPathResult:
    """Independent segment hypotheses and their ranked predecessor lattice.

    Attributes
    ----------
    best : PathResult
        Rank-one path with the existing one-dimensional node diagnostics.
    paths : list[SegmentPaths]
        K-best paths per valid segment, without cross-segment combinations.
    predecessors, predecessor_ranks : list[Tensor]
        CPU int64 arrays (M_t, R_t) identifying the previous node and its rank.
        R_t <= k counts actual histories per node; segment starts have rank
        count one and predecessors -1. Failed rows have shape (0, 0).
    cumulative_scores : list[Tensor]
        CPU energy scores (M_t, R_t), ordered by descending score per node.
        Each unary is counted once; scores are not normalized or shifted.
    """

    best: PathResult
    paths: list[SegmentPaths]
    predecessors: list[Tensor]
    predecessor_ranks: list[Tensor]
    cumulative_scores: list[Tensor]


@dataclass(frozen=True, eq=False)
class PathCommit:
    """An irrevocable online selection in the input row's candidate space.

    Attributes
    ----------
    row_index, candidate_index, segment_id : int
        Row position across push calls, selected candidate, and continuous
        segment. Failed rows have candidate_index=segment_id=-1.
    motion_score : float
        Unweighted incoming edge score; zero at segment starts and failed rows.
    motion_per_view : Tensor
        CPU selected incoming physical-source scores, or an empty tensor.
    """

    row_index: int
    candidate_index: int
    segment_id: int
    motion_score: float
    motion_per_view: Tensor
