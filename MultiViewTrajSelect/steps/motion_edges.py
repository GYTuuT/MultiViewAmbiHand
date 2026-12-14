"""Align Motion observations and score incoming transitions for the hand paths."""

from collections.abc import Callable, Iterator, Sequence
from typing import Literal

import torch
from torch import Tensor

from common.utils.geometry.rotation_conversions_native import matrix_to_quaternion

from ..inputs import MotionDeltaSamples
from ..ops.motion.kernel_score import (
    score_consensus_endpoints,
    score_motion_delta_views,
)
from ..ops.motion.view_alignment import motion_delta_to_reference
from ..ops.motion.view_consensus import fit_raw_motion_consensus_batch
from ..ops.path_solvers.paths import PathTransition
from .candidate_pool import ScoredPosePool

__all__ = [
    "build_sequence_motion_evidence",
    "build_single_view_motion_evidence",
    "iter_motion_transitions",
    "prepare_motion_endpoints",
    "score_incoming_hand_motion",
    "build_incoming_motion_evidence",
]

_CONSENSUS_EDGE_BATCH_SIZE = 128


def pack_motion_deltas(samples: MotionDeltaSamples) -> Tensor:
    """Pack a source-camera root slot followed by the fifteen finger slots."""
    return torch.cat(
        (samples.root_delta.unsqueeze(-2), samples.root_relative_delta), dim=-2
    )


def align_motion_samples(
    samples: MotionDeltaSamples,
    pair_valid: Tensor,
    previous_camera_rotations: Tensor,
    current_camera_rotations: Tensor,
) -> Tensor:
    """Align sparse increments in physical view order using both endpoint rotations."""
    views = torch.where(pair_valid)[0]
    return motion_delta_to_reference(
        pack_motion_deltas(samples).to(current_camera_rotations),
        previous_camera_rotations[views],
        current_camera_rotations[views],
    )


def build_incoming_motion_evidence(
    samples: MotionDeltaSamples | None,
    pair_valid: Tensor,
    previous_camera_rotations: Tensor | None,
    current_camera_rotations: Tensor,
    *,
    outlier_fraction: float,
) -> Tensor | None:
    """Fuse the newly arrived increments using the previous frame's camera axes."""
    if previous_camera_rotations is None or samples is None or not pair_valid.any():
        return None
    deltas = align_motion_samples(
        samples, pair_valid, previous_camera_rotations, current_camera_rotations
    )
    return fit_raw_motion_consensus_batch(
        deltas.unsqueeze(0), outlier_fraction=outlier_fraction
    )[0]


def build_sequence_motion_evidence(
    read_deltas: Callable[[int], MotionDeltaSamples],
    pair_valid: Tensor,
    cameras: Tensor,
    root_segment_ids: Tensor,
    *,
    outlier_fraction: float,
) -> list[Tensor | None]:
    """Fit independent consensuses to authorized edges, then gate DP by segment.

    All observation-authorized edges are read once, including ones subsequently
    masked by path policy. Output has T-1 entries in incoming-row order.
    """
    edges: list[Tensor | None] = []
    for start in range(1, len(pair_valid), _CONSENSUS_EDGE_BATCH_SIZE):
        stop = min(start + _CONSENSUS_EDGE_BATCH_SIZE, len(pair_valid))
        block: list[Tensor | None] = [None] * (stop - start)
        groups: dict[int, list[tuple[int, Tensor]]] = {}
        for t in range(start, stop):
            if not pair_valid[t].any():
                continue
            delta = align_motion_samples(
                read_deltas(t),
                pair_valid[t],
                cameras[t - 1, :, :3, :3],
                cameras[t, :, :3, :3],
            )
            if len(delta) <= 1:
                block[t - start] = delta.clone()
            else:
                groups.setdefault(len(delta), []).append((t - start, delta))
        for entries in groups.values():
            fitted = fit_raw_motion_consensus_batch(
                torch.stack([delta for _, delta in entries]),
                outlier_fraction=outlier_fraction,
            )
            for (index, _), consensus in zip(entries, fitted, strict=True):
                block[index] = consensus
        edges.extend(
            delta if root_segment_ids[t] == root_segment_ids[t - 1] else None
            for t, delta in enumerate(block, start)
        )
    return edges


def build_single_view_motion_evidence(
    read_deltas: Callable[[Tensor], MotionDeltaSamples],
    pair_valid: Tensor,
    identity_segment_ids: Tensor,
    candidate_available: Tensor,
    *,
    motion_edge_batch_size: int,
    device: torch.device,
) -> list[Tensor | None]:
    """Keep single-view source support on eligible same-identity edges.

    Read each block in increasing row order. Source-camera increments already
    have the reference used by single-view candidates.
    """
    edges: list[Tensor | None] = [None] * max(0, len(pair_valid) - 1)
    for start in range(1, len(pair_valid), motion_edge_batch_size):
        stop = min(start + motion_edge_batch_size, len(pair_valid))
        times = [
            t
            for t in range(start, stop)
            if candidate_available[t - 1]
            and candidate_available[t]
            and pair_valid[t].any()
            and identity_segment_ids[t] == identity_segment_ids[t - 1]
        ]
        if times:
            samples = pack_motion_deltas(read_deltas(torch.tensor(times))).to(device)
            for row, t in enumerate(times):
                views = torch.where(pair_valid[t])[0].to(device)
                edges[t - 1] = samples[row].index_select(0, views).cpu()
    return edges


def prepare_motion_endpoints(
    nodes: Sequence[ScoredPosePool | None],
    motion_evidence: Sequence[Tensor | None],
    device: torch.device,
    frame_batch_size: int,
) -> dict[int, Tensor]:
    """Cache CPU wxyz factors once for each row on a single-consensus edge."""
    matrices: dict[int, Tensor] = {}
    for t, value in enumerate(motion_evidence):
        previous, current = nodes[t], nodes[t + 1]
        if (
            previous is not None
            and current is not None
            and value is not None
            and value.shape[:2] == (1, 1)
        ):
            matrices[t] = previous.motion_factors
            matrices[t + 1] = current.motion_factors
    groups: dict[int, list[int]] = {}
    for t, factors in matrices.items():
        groups.setdefault(len(factors), []).append(t)
    endpoints: dict[int, Tensor] = {}
    for group in groups.values():
        for start in range(0, len(group), frame_batch_size):
            rows = group[start : start + frame_batch_size]
            batch = torch.stack([matrices[t] for t in rows]).to(device)
            quaternions = matrix_to_quaternion(batch).cpu()
            endpoints.update(zip(rows, quaternions, strict=True))
    return endpoints


def iter_motion_transitions(
    nodes: Sequence[ScoredPosePool | None],
    motion_evidence: Sequence[Tensor | None],
    *,
    device: torch.device,
    motion_weight: float,
    bandwidth_rad: float,
    edge_block_size: int,
    frame_batch_size: int,
    keep_source_scores: bool,
    component: Literal["anchor", "fingers"],
    endpoints: dict[int, Tensor] | None = None,
) -> Iterator[PathTransition | None]:
    """Yield one scored transition or segment break per incoming edge, in time order."""
    fingers = component == "fingers"
    for start in range(1, len(nodes), frame_batch_size):
        stop = min(start + frame_batch_size, len(nodes))
        samples = motion_evidence[start - 1 : stop - 1]
        scored: list[PathTransition | None] = [None] * len(samples)
        groups: dict[tuple[int, ...], list[tuple[int, Tensor, Tensor, Tensor]]] = {}
        for offset, value in enumerate(samples):
            previous, current = (nodes[start + offset - 1], nodes[start + offset])
            if previous is None or current is None or value is None:
                continue
            sizes = (len(previous.projection_score), len(current.projection_score))
            if motion_weight == 0:
                zeros = _zero_motion_scores(
                    previous, current, (5,) if fingers else ()
                )
                scored[offset] = PathTransition(
                    zeros, zeros.new_empty(*zeros.shape, 0)
                )
            else:
                groups.setdefault((*sizes, *value.shape), []).append(
                    (offset, previous.motion_factors, current.motion_factors, value)
                )
        for group in groups.values():
            observed = torch.stack([entry[3] for entry in group]).to(device)
            if endpoints is not None and observed.shape[1:3] == (1, 1):
                previous_batch = torch.stack(
                    [endpoints[start + entry[0] - 1] for entry in group]
                ).to(device)
                current_batch = torch.stack(
                    [endpoints[start + entry[0]] for entry in group]
                ).to(device)
                total = score_consensus_endpoints(
                    previous_batch,
                    current_batch,
                    observed[:, 0, 0],
                    bandwidth_rad=bandwidth_rad,
                    edge_block_size=edge_block_size,
                    component=component,
                ).cpu()
                support = total.unsqueeze(-1)
            else:
                support = score_motion_delta_views(
                    torch.stack([entry[1] for entry in group]).to(device),
                    torch.stack([entry[2] for entry in group]).to(device),
                    observed,
                    bandwidth_rad=bandwidth_rad,
                    edge_block_size=edge_block_size,
                    include_fingers=fingers,
                )
                if fingers:
                    support = support[:, 1:]
                total = support.mean(-1).cpu()
            per_view_support = (
                support.cpu() if keep_source_scores else support[..., :0].cpu()
            )
            for row, entry in enumerate(group):
                scored[entry[0]] = PathTransition(total[row], per_view_support[row])
        yield from scored


def _zero_motion_scores(
    previous: ScoredPosePool, current: ScoredPosePool, components: tuple[int, ...]
) -> Tensor:
    """Keep an observed edge connected when its contribution has zero weight."""
    return current.projection_score.new_zeros(
        *components, len(previous.projection_score), len(current.projection_score)
    )


def score_incoming_hand_motion(
    previous: ScoredPosePool | None,
    current: ScoredPosePool | None,
    consensus: Tensor | None,
    previous_endpoint: Tensor | None,
    *,
    motion_weight: float,
    device: torch.device,
    bandwidth_rad: float,
    candidate_pair_block_size: int,
) -> tuple[PathTransition | None, Tensor | None, Tensor | None]:
    """Return CPU anchor/finger scores and the current device endpoint for the next edge."""
    if previous is None or current is None or consensus is None:
        return None, None, None
    current_endpoint = None
    if motion_weight == 0:
        scores = _zero_motion_scores(previous, current, (6,))
    elif consensus.shape[:2] == (1, 1):
        if previous_endpoint is None:
            previous_endpoint = matrix_to_quaternion(
                previous.motion_factors.to(device)
            )
        current_endpoint = matrix_to_quaternion(current.motion_factors.to(device))
        scores = score_consensus_endpoints(
            previous_endpoint,
            current_endpoint,
            consensus[0, 0].to(device),
            component="all",
            bandwidth_rad=bandwidth_rad,
            edge_block_size=candidate_pair_block_size,
        ).cpu()
    else:
        scores = (
            score_motion_delta_views(
                previous.motion_factors.to(device),
                current.motion_factors.to(device),
                consensus.to(device),
                bandwidth_rad=bandwidth_rad,
                edge_block_size=candidate_pair_block_size,
                include_fingers=True,
            )
            .mean(-1)
            .cpu()
        )
    anchor = PathTransition(scores[0], scores.new_empty(*scores.shape[1:], 0))
    return anchor, scores[1:], current_endpoint
