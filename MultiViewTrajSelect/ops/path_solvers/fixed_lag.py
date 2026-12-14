"""Bounded Viterbi commitment for online trajectory selection."""

from typing import cast

import torch
from torch import Tensor

from .kbest import plan_k_best_paths
from .paths import PathCommit, PathTransition
from .viterbi import plan_component_paths

__all__ = ["FixedLagViterbi", "FixedLagFingerPaths"]


class FixedLagViterbi:
    """Commit one path with bounded lookahead and a fixed committed prefix.

    Cached scores are solved again from the last committed candidate so paths
    pruned under an older boundary can re-enter the exact conditional K-best.
    No committed result is revised. Optimality is conditional on that prefix
    and the available window, not the future complete sequence.

    Parameters
    ----------
    lag_frames : int
        Nonnegative number of incoming rows to wait before committing a node.
        A solve contains at most lag_frames+1 uncommitted nodes. Zero yields
        greedy selection conditioned on the last committed candidate.
    k : int
        Positive number of histories retained per candidate. Only the best
        path is committed; k does not change rank-one optimality.
    motion_weight : float
        Expected nonnegative multiplier for the cached CPU edge scores.

    dtype : torch.dtype
        Precision for failed-row diagnostics before any real score is available.

    Raises
    ------
    ValueError
        If lag_frames is negative or k is less than one.

    Notes
    -----
    Memory is bounded by the window's scores and ranked lattice. Re-solving
    processes O((lag_frames+1)*M*M*k) extensions plus ranking work. Expensive
    pose and edge scoring belongs to the caller and is not repeated here.
    """

    def __init__(
        self,
        *,
        lag_frames: int,
        k: int,
        motion_weight: float,
        dtype: torch.dtype = torch.float32,
    ):
        self._dtype = dtype
        if lag_frames < 0:
            raise ValueError("lag_frames must be nonnegative")
        if k < 1:
            raise ValueError("k must be at least 1")
        self._lag_frames = lag_frames
        self._k = k
        self._motion_weight = motion_weight
        self._unary: list[Tensor] = []
        self._transitions: list[Tensor | PathTransition | None] = []
        self._anchor: int | None = None
        self._next_row = 0
        self._segment = -1

    def push(
        self, unary: Tensor | None, transition: Tensor | PathTransition | None
    ) -> list[PathCommit]:
        """Accept a row and release selections whose lookahead is complete.

        Parameters
        ----------
        unary : Tensor or None
            CPU floating (M,) current-node scores, or None for a failed row.
        transition : Tensor, PathTransition or None
            CPU incoming edge from the previous pushed row, with the same
            semantics as plan_k_best_paths. None breaks the segment. Ignored
            on the first row, after flush, or adjacent to a failed row.

        Returns
        -------
        list[PathCommit]
            Zero or one normal commit, or multiple ordered commits on a break.
            A failed row follows the flushed preceding segment.

        Side Effects
        ------------
        Advances this stream's row position and bounded buffer. Buffered input
        tensors are cloned; callers may reuse or modify their input storage.
        """
        emitted: list[PathCommit] = []
        if unary is None or transition is None:
            emitted.extend(self.flush())
        if unary is None:
            emitted.append(
                PathCommit(
                    self._next_row, -1, -1, 0.0, torch.empty(0, dtype=self._dtype)
                )
            )
        else:
            if not self._unary and self._anchor is None:
                self._segment += 1
                transition = None
            if isinstance(transition, PathTransition):
                transition = PathTransition(
                    transition.scores.clone(), transition.per_view_support.clone()
                )
            elif transition is not None:
                transition = transition.clone()
            self._unary.append(unary.clone())
            self._transitions.append(transition)
        self._next_row += 1
        if len(self._unary) > self._lag_frames:
            emitted.extend(self._commit(all_rows=False))
        return emitted

    def flush(self) -> list[PathCommit]:
        """Commit the remaining best suffix and close the current segment.

        Returns
        -------
        list[PathCommit]
            Remaining rows in input order, using all currently available
            evidence even when fewer than lag_frames future rows exist.
            Repeated flush calls on an empty buffer return an empty list.

        Side Effects
        ------------
        Clears buffered scores and the committed boundary. Later push calls
        start a new segment while row and segment numbering continue.
        """
        emitted = self._commit(all_rows=True) if self._unary else []
        self._anchor = None
        return emitted

    def _commit(self, *, all_rows: bool) -> list[PathCommit]:
        offset = int(self._anchor is not None)
        unary = list(self._unary)
        transitions = self._transitions[1:]
        if self._anchor is not None:
            edge = self._transitions[0]
            anchor_slice = slice(self._anchor, self._anchor + 1)
            if isinstance(edge, PathTransition):
                boundary = PathTransition(
                    edge.scores[anchor_slice], edge.per_view_support[anchor_slice]
                )
            else:
                boundary = cast(Tensor, edge)[anchor_slice]
            unary.insert(0, unary[0].new_zeros(1))
            transitions.insert(0, boundary)
        best = plan_k_best_paths(
            unary,
            transitions,
            motion_weight=self._motion_weight,
            k=self._k,
            dtype=self._dtype,
        ).best
        count = len(self._unary) if all_rows else 1
        start = self._next_row - len(self._unary)
        emitted = [
            PathCommit(
                start + row,
                int(best.indices[row + offset]),
                self._segment,
                float(best.motion_scores[row + offset]),
                best.motion_per_view[row + offset].clone(),
            )
            for row in range(count)
        ]
        self._anchor = emitted[-1].candidate_index
        del self._unary[:count]
        del self._transitions[:count]
        return emitted


class FixedLagFingerPaths:
    """Solve five independent rank-one finger paths over a shared fixed-lag window.

    Each row supplies CPU projection scores (5, M) and optionally incoming
    Motion scores (5, M_previous, M). Missing edges break all five paths.
    Each emitted tuple holds one row's five choices in MANO finger order.
    """

    def __init__(
        self, *, lag_frames: int, motion_weight: float, dtype: torch.dtype
    ) -> None:
        self._lag_frames = lag_frames
        self._motion_weight = motion_weight
        self._dtype = dtype
        self._unary: list[Tensor] = []
        self._edges: list[PathTransition | None] = []
        self._boundary: list[int] | None = None
        self._next_row = 0
        self._segment = -1

    def push(
        self, unary: Tensor | None, scores: Tensor | None
    ) -> list[tuple[PathCommit, ...]]:
        """Buffer one anchor-committed row and return newly committed finger choices."""
        emitted = self.flush() if unary is None or scores is None else []
        row = self._next_row
        self._next_row += 1
        if unary is None:
            emitted.append(
                tuple(
                    PathCommit(row, -1, -1, 0.0, torch.empty(0, dtype=self._dtype))
                    for _ in range(5)
                )
            )
            return emitted

        edge = None
        if not self._unary and self._boundary is None:
            self._segment += 1
        elif scores is not None:
            edge = PathTransition(scores.clone(), scores.new_empty(*scores.shape, 0))
        self._unary.append(unary.clone())
        self._edges.append(edge)
        if len(self._unary) > self._lag_frames:
            emitted.extend(self._commit(1))
        return emitted

    def flush(self) -> list[tuple[PathCommit, ...]]:
        """Release the remaining suffix and close its segment."""
        emitted = self._commit(len(self._unary)) if self._unary else []
        self._boundary = None
        return emitted

    def _commit(self, count: int) -> list[tuple[PathCommit, ...]]:
        unary = list(self._unary)
        edges = self._edges[1:]
        offset = int(self._boundary is not None)
        if self._boundary is not None:
            # Each finger starts at its own committed predecessor with zero energy.
            incoming = cast(PathTransition, self._edges[0]).scores
            boundary = incoming[torch.arange(5), self._boundary].unsqueeze(1)
            edges.insert(
                0, PathTransition(boundary, boundary.new_empty(*boundary.shape, 0))
            )
            unary.insert(0, unary[0].new_zeros(5, 1))
        paths = plan_component_paths(
            unary,
            edges,
            motion_weight=self._motion_weight,
            components=5,
            dtype=self._dtype,
        )
        start = self._next_row - len(self._unary)
        emitted = [
            tuple(
                PathCommit(
                    start + row,
                    int(path.indices[row + offset]),
                    self._segment,
                    float(path.motion_scores[row + offset]),
                    path.motion_per_view[row + offset].clone(),
                )
                for path in paths
            )
            for row in range(count)
        ]
        self._boundary = [commit.candidate_index for commit in emitted[-1]]
        del self._unary[:count]
        del self._edges[:count]
        return emitted
