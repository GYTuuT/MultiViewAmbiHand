"""Read and normalize the interaction targets attached to native MANO vertices."""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ..scripts.build_proximity_field.proximity_field_h5 import (
    FIELD_NAMES,
    VERTEX_COUNT,
    ProximityFieldReader,
)

__all__ = [
    "DEFAULT_PROXIMITY_THRESHOLDS_M",
    "INTERACTION_PROXIMITY_KEYS",
    "InteractionProximityReader",
    "empty_interaction_proximity_targets",
    "validate_proximity_thresholds",
]

DEFAULT_PROXIMITY_THRESHOLDS_M = (0.0, 0.025)

INTERACTION_PROXIMITY_KEYS = (
    "interaction_proximity_field",
    "interaction_proximity_valid",
)


def validate_proximity_thresholds(
    thresholds_m: tuple[float, float],
) -> tuple[float, float]:
    """Return the ordered contact and no-contact thresholds for enabled targets."""
    contact_m, no_contact_m = thresholds_m
    if not 0.0 <= contact_m < no_contact_m <= 0.25:
        raise ValueError(
            "proximity_thresholds_m must satisfy "
            f"0 <= contact_m < no_contact_m <= 0.25, got {thresholds_m!r}"
        )
    return contact_m, no_contact_m


def empty_interaction_proximity_targets(
    shape: tuple[int, ...] = (),
) -> dict[str, Tensor]:
    """Return unavailable targets with optional leading axes shared by both keys."""
    return {
        "interaction_proximity_field": torch.zeros(
            (*shape, VERTEX_COUNT), dtype=torch.float32
        ),
        "interaction_proximity_valid": torch.zeros(shape, dtype=torch.bool),
    }


class InteractionProximityReader(ProximityFieldReader):
    """Read normalized targets from the formal H5 paired with native GroundTruth.

    ``proximity_thresholds_m`` contains the complete-contact and no-contact
    distances in metres. The underlying reader checks the source image table
    at initialization and opens process-local handles on demand. For truth
    stored without an image table, pass its reader's ``source_frame_names``.
    """

    def __init__(
        self,
        path: Path,
        ground_truth_path: Path,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
        *,
        source_frame_names: tuple[str, ...] | None = None,
    ) -> None:
        self._contact_m, self._no_contact_m = validate_proximity_thresholds(
            proximity_thresholds_m
        )
        super().__init__(
            path, ground_truth_path, source_frame_names=source_frame_names
        )

    def read_interaction_proximity_field(
        self, annotation_idx: int | str, hand_slot: str
    ) -> dict[str, Tensor]:
        """Return one native image and hand slot's normalized targets on CPU.

        The image is addressed by its annotation row or full native image key.
        The float32 field has shape ``(778,)`` in original MANO vertex order.
        The scalar boolean is true when either relation is eligible for this
        image and hand slot. An unavailable field is filled with zeros.
        """
        distances_m = []
        for relation in FIELD_NAMES:
            field = (
                self.read_by_frame_name(annotation_idx, hand_slot, relation)
                if isinstance(annotation_idx, str)
                else self.read(annotation_idx, hand_slot, relation)
            )
            if field.valid:
                distances_m.append(np.maximum(field.distance_m, 0.0))
        if not distances_m:
            return empty_interaction_proximity_targets()

        nearest_m = np.minimum.reduce(distances_m).astype(np.float64)
        bounded_m = np.clip(nearest_m, self._contact_m, self._no_contact_m)
        proximity = (self._no_contact_m - bounded_m) / (
            self._no_contact_m - self._contact_m
        )
        return {
            "interaction_proximity_field": torch.from_numpy(
                proximity.astype(np.float32)
            ),
            "interaction_proximity_valid": torch.tensor(True, dtype=torch.bool),
        }
