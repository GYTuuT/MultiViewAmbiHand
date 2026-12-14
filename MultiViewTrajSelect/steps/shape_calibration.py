"""Physical-hand shape calibration in neutral MANO mesh geometry.

The metric is initialized once from a loaded MANO resource. Offline calibration
uses a time-balanced trimmed center; AdaptiveShapeStream fits a causal Huber
center until stable. Neither fitter decodes MANO in its update loop. Input rows
belong to one confirmed hand identity, independently of motion discontinuities.
"""

from collections import deque
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ..ops.mano import HandModel

__all__ = [
    "ShapeEstimate",
    "AdaptiveShapeStream",
    "shape_distance",
    "aggregate_offline_shape",
]


@dataclass(frozen=True, eq=False)
class ShapeEstimate:
    """CPU shape snapshot and the evidence for this calibration step.

    beta is (10,) in the input dtype, or None without observations. state is
    unavailable, provisional, calibrating, frozen or offline. diagnostics uses
    local input row/view addresses; execution adapters restore source addresses.
    Online fit records describe the current update, not the entire EMA history.
    Retain successive records to reconstruct that history outside the stream.
    """

    beta: Tensor | None
    state: str
    diagnostics: dict[str, Any]

    @property
    def valid(self) -> bool:
        """Whether a shape estimate exists, independently of calibration state."""
        return self.beta is not None


def shape_distance(
    delta: NDArray[np.float32 | np.float64], gram: NDArray[np.float32 | np.float64]
) -> NDArray[np.float32 | np.float64]:
    """Return neutral-mesh RMS in mm for beta differences (...,10)."""
    return np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", delta, gram, delta), 0))


def _center(values, weights, gram, *, huber: bool, initial=None):
    current = (
        np.average(values, axis=0, weights=weights)
        if initial is None
        else initial.copy()
    )
    # Distances are millimetres; cancellation scales with the mesh displacement.
    scale = max(1.0, float(shape_distance(values, gram).max()))
    resolution = 4 * np.finfo(values.dtype).eps * scale
    coincident_tolerance = max(1e-10, resolution)
    step_tolerance = max(1e-7 if huber else 1e-8, resolution)
    converged = False
    _iteration = 0
    for _iteration in range(100):
        residual = shape_distance(values - current, gram)
        if huber:
            factors = weights * 1.0 / np.maximum(residual, 1.0)
            target = np.average(values, axis=0, weights=factors)
        else:
            coincident = residual < coincident_tolerance
            other = ~coincident
            if not np.any(other):
                converged = True
                break
            factors = weights[other] / residual[other]
            target = np.average(values[other], axis=0, weights=factors)
            if np.any(coincident):
                force = float(
                    shape_distance(
                        np.sum(factors[:, None] * (values[other] - current), axis=0),
                        gram,
                    )
                )
                mass = weights[coincident].sum()
                if force <= mass:
                    converged = True
                    break
                target = (1 - mass / force) * target + (mass / force) * current
        change = float(shape_distance(target - current, gram))
        current = target
        if change < step_tolerance:
            converged = True
            break
    return current, _iteration + 1, converged


def aggregate_offline_shape(
    shapes: Tensor, valid: Tensor, is_right: Tensor, hand: HandModel
) -> ShapeEstimate:
    """Fit one fixed shape from a complete physical-hand track.

    Parameters
    ----------
    shapes, valid : Tensor
        Original beta (T,V,10) and authorized observation mask (T,V).
        Pose/root availability does not modify this mask.
    is_right, hand
        Per-observation handedness and the decoder providing the neutral-mesh metric.

    Returns
    -------
    ShapeEstimate
        Time-balanced mean after trimming 25 percent around a geometric median.
        support_indices (N,2) addresses retained local rows/views; weights sum to
        one and give each retained time equal mass. Empty input is unavailable.
    """
    mask = valid.cpu().numpy()
    rows, views = np.where(mask)
    if not len(rows):
        return ShapeEstimate(None, "unavailable", {})
    gram = hand.shape_metric(bool(is_right[rows[0], views[0]]))
    values = shapes.cpu().numpy()[mask]
    weights = np.reciprocal(mask.sum(1)[rows].astype(values.dtype))
    center, iterations, converged = _center(values, weights, gram, huber=False)
    remove = int(np.floor(len(values) * 0.25 + 0.5))
    keep = np.argsort(shape_distance(values - center, gram), kind="stable")[
        : len(values) - remove
    ]
    counts = np.bincount(rows[keep], minlength=len(mask))
    retained_weights = np.reciprocal(counts[rows[keep]].astype(values.dtype))
    retained_weights /= retained_weights.sum()
    beta = np.sum(values[keep] * retained_weights[:, None], axis=0)
    return ShapeEstimate(
        torch.from_numpy(beta).to(dtype=shapes.dtype),
        "offline",
        {
            "observed_indices": np.column_stack((rows, views)),
            "support_indices": np.column_stack((rows[keep], views[keep])),
            "weights": retained_weights,
            "initial_center": center,
            "iterations": iterations,
            "converged": converged,
        },
    )


class AdaptiveShapeStream:
    """Calibrate one physical hand from causal multiview beta observations.

    Each accepted time has unit base weight. A four-second Huber window (1 mm)
    feeds a 0.35-second EMA. Freeze requires one second since initialization,
    ten supported times and 0.5 seconds of center stability within 0.25 mm,
    with output also within 0.25 mm. Frozen estimates never reopen. Only the
    current window and center history are retained, not emitted diagnostics.

    Parameters
    ----------
    gram : numpy.ndarray
        CPU input-dtype neutral-mesh metric (10,10) for this hand's MANO model.
    """

    def __init__(self, gram: NDArray[np.float32 | np.float64]) -> None:
        self.gram = gram
        self._observations: deque[
            tuple[float, int, NDArray[np.float32 | np.float64]]
        ] = deque()
        self._centers: deque[tuple[float, NDArray[np.float32 | np.float64]]] = (
            deque()
        )
        self._current: NDArray[np.float32 | np.float64] | None = None
        self._center: NDArray[np.float32 | np.float64] | None = None
        self._started: float | None = None
        self._previous_seconds: float | None = None
        self._updates = 0
        self._frozen_row = -1
        self._frozen_seconds = float("nan")
        self._snapshot: Tensor | None = None
        self._support = 0
        self._variation = float("nan")
        self._gap = float("nan")

    def step(self, shapes: Tensor, seconds: float, row: int) -> ShapeEstimate:
        """Accept authorized (V,10) beta and return an independent CPU snapshot.

        seconds is native acquisition time; row is its input index. Missing and
        single-view rows advance time but do not fit or freeze. View indices in
        update diagnostics are local to each row's authorized input views.
        """
        elapsed = (
            0.0
            if self._previous_seconds is None
            else seconds - self._previous_seconds
        )
        self._previous_seconds = seconds
        detail: dict[str, Any] = {}
        if self._frozen_row < 0:
            values = shapes.cpu().numpy()
            changed = False
            if len(values) and self._current is None:
                self._current = values.mean(0)
                changed = True
                detail["support_indices"] = np.array([[row, 0]], dtype=np.int64)
            if len(values) >= 2:
                if self._started is None:
                    self._started = seconds
                self._updates += 1
                self._observations.append((seconds, row, values.copy()))
                while self._observations[0][0] < seconds - 4.0:
                    self._observations.popleft()
                all_values = np.concatenate(
                    [entry[2] for entry in self._observations]
                )
                weights = np.concatenate(
                    [
                        np.full(len(entry[2]), 1 / len(entry[2]), dtype=values.dtype)
                        for entry in self._observations
                    ]
                )
                self._center, iterations, converged = _center(
                    all_values, weights, self.gram, huber=True, initial=self._center
                )
                alpha = (
                    1.0 if self._updates == 1 else float(-np.expm1(-elapsed / 0.35))
                )
                self._current = (
                    self._center.copy()
                    if self._updates == 1
                    else (1 - alpha)
                    * cast(NDArray[np.float32 | np.float64], self._current)
                    + alpha * self._center
                )
                self._centers.append((seconds, self._center.copy()))
                while (
                    len(self._centers) > 1 and self._centers[1][0] <= seconds - 0.5
                ):
                    self._centers.popleft()
                self._variation = float(
                    shape_distance(
                        np.stack([entry[1] for entry in self._centers])
                        - self._center,
                        self.gram,
                    ).max()
                )
                self._gap = float(
                    shape_distance(self._current - self._center, self.gram)
                )
                self._support = len(self._observations)
                residual = shape_distance(all_values - self._center, self.gram)
                robust_weights = weights * (1 / np.maximum(residual, 1.0))
                detail.update(
                    support_indices=np.array(
                        [
                            (index, view)
                            for _, index, samples in self._observations
                            for view in range(len(samples))
                        ],
                        dtype=np.int64,
                    ),
                    weights=robust_weights / robust_weights.sum(),
                    alpha=alpha,
                    iterations=iterations,
                    converged=converged,
                    stability_span_seconds=seconds - self._centers[0][0],
                )
                if (
                    seconds - self._started >= 1.0 - 1e-9
                    and self._support >= 10
                    and seconds - self._centers[0][0] >= 0.5 - 1e-9
                    and self._variation <= 0.25
                    and self._gap <= 0.25
                ):
                    self._frozen_row = row
                    self._frozen_seconds = seconds
                    self._observations.clear()
                    self._centers.clear()
                changed = True
            if changed:
                self._snapshot = torch.tensor(self._current, dtype=shapes.dtype)
        state = (
            "frozen"
            if self._frozen_row >= 0
            else "calibrating"
            if self._updates
            else "provisional"
            if self._snapshot is not None
            else "unavailable"
        )
        detail.update(
            accepted_updates=self._updates,
            window_support=self._support,
            center=np.full(10, np.nan, dtype=self.gram.dtype)
            if self._center is None
            else self._center.copy(),
            center_change_mm=self._variation,
            follow_gap_mm=self._gap,
            frozen_row=self._frozen_row,
            frozen_seconds=self._frozen_seconds,
        )
        return ShapeEstimate(
            None if self._snapshot is None else self._snapshot.clone(), state, detail
        )
