"""Read and write proximity fields indexed by physical frame and source image."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin
from common.utils.io.h5_store import (
    DatasetCreationOptions,
    H5ReadWriteStore,
    open_h5_readonly,
    write_h5_tree,
)

__all__ = [
    "FIELD_NAMES",
    "VERTEX_COUNT",
    "ImageProximityField",
    "PhysicalFieldWriter",
    "ProximityFieldReader",
]

FIELD_NAMES = ("hand_object", "hand_hand")
VERTEX_COUNT = 778
_DISTANCE_LIMIT_M = np.float32(0.25)
_IMAGE_KEY_BATCH_SIZE = 8192


@dataclass(frozen=True)
class ImageProximityField:
    """One hand's stored distance with validity for the requested image."""

    distance_m: NDArray[np.float32]
    valid: bool
    sign_complete: bool


class ProximityFieldReader(ProcessLocalH5HandleMixin):
    """Address a formal proximity H5 using its source GroundTruth image indices."""

    def __init__(self, path: str | Path, ground_truth_path: str | Path) -> None:
        super().__init__(path)
        with (
            open_h5_readonly(path) as annotations,
            open_h5_readonly(ground_truth_path) as source,
        ):
            names = annotations.get_dataset("metadata/frame_names")
            if names.shape != source.get_dataset("metadata/frame_names").shape:
                raise ValueError("Proximity and GroundTruth image counts differ")
            for start in range(0, len(names), _IMAGE_KEY_BATCH_SIZE):
                images = slice(start, start + _IMAGE_KEY_BATCH_SIZE)
                if not np.array_equal(
                    annotations.read("metadata/frame_names", images, asstr=True),
                    source.read("metadata/frame_names", images, asstr=True),
                ):
                    raise ValueError(
                        f"Proximity and GroundTruth image keys differ in {images}"
                    )
            self.hand_slots: tuple[str, ...] = tuple(
                annotations.read("metadata/hand_slots", asstr=True)
            )
            self._distance_index_path = (
                "metadata/image_to_distance_index"
                if "metadata/image_to_distance_index" in annotations
                else "metadata/image_to_physical_frame_index"
            )

    @cached_property
    def _image_index_by_name(self) -> dict[str, int]:
        names = self.h5_handle.read("metadata/frame_names", asstr=True)
        return {name: index for index, name in enumerate(names)}

    def read_by_frame_name(
        self,
        frame_name: str,
        hand_slot: str,
        field: Literal["hand_object", "hand_hand"],
    ) -> ImageProximityField:
        """Use a native image key from a different view of the source, such as HO3Dv3-Mv."""
        return self.read(self._image_index_by_name[frame_name], hand_slot, field)

    def read(
        self,
        annotation_idx: int,
        hand_slot: str,
        field: Literal["hand_object", "hand_hand"],
    ) -> ImageProximityField:
        """Return distances in original MANO vertex order for a source image."""
        if annotation_idx < 0:
            raise IndexError(
                f"GroundTruth image index cannot be negative: {annotation_idx}"
            )
        slot = self.hand_slots.index(hand_slot)
        store = self.h5_handle
        if not bool(store.read(f"{field}/valid", (annotation_idx, slot))):
            return ImageProximityField(
                np.full(VERTEX_COUNT, np.nan, dtype=np.float32), False, False
            )
        distance_index = int(store.read(self._distance_index_path, annotation_idx))
        return ImageProximityField(
            store.read(f"{field}/distance_m", (distance_index, slot)),
            True,
            bool(store.read(f"{field}/sign_complete", (annotation_idx, slot))),
        )


class PhysicalFieldWriter:
    """Stream distances and independent per-image eligibility masks."""

    def __init__(
        self,
        store: H5ReadWriteStore,
        frame_names: NDArray[np.object_],
        sequence_names: NDArray[np.object_],
        hand_slots: tuple[str, ...],
        physical_frame_indexmap: NDArray[np.int32],
        image_to_physical_frame_index: NDArray[np.int32],
        reference_image_indices: NDArray[np.int32],
        source_valid: NDArray[np.bool_],
        *,
        image_to_distance_index: NDArray[np.int32] | None = None,
    ) -> None:
        self._store = store
        self._num_frames = (
            len(physical_frame_indexmap)
            if image_to_distance_index is None
            else len(image_to_distance_index)
        )
        self._next_frame = 0
        self._written_images = np.zeros(len(frame_names), dtype=np.bool_)
        metadata = {
            "frame_names": frame_names,
            "sequence_names": sequence_names,
            "hand_slots": np.asarray(hand_slots, dtype=np.str_),
            "physical_frame_indexmap": physical_frame_indexmap,
            "image_to_physical_frame_index": image_to_physical_frame_index,
        }
        if image_to_distance_index is None:
            metadata["physical_frame_reference_image_index"] = (
                reference_image_indices
            )
        else:
            metadata["image_to_distance_index"] = image_to_distance_index
        write_h5_tree(store, "metadata", metadata)
        store.create_dataset("source_valid", data=source_valid)
        for name, expected in metadata.items():
            path = f"metadata/{name}"
            for start in range(0, len(expected), _IMAGE_KEY_BATCH_SIZE):
                selection = slice(start, start + _IMAGE_KEY_BATCH_SIZE)
                actual = store.read(
                    path, selection, asstr=expected.dtype.kind in "OU"
                )
                if not np.array_equal(actual, expected[selection]):
                    raise ValueError(
                        f"Proximity metadata readback failed for {path}"
                    )
        if not np.array_equal(store.read("source_valid"), source_valid):
            raise ValueError("Proximity source eligibility readback failed")
        # Preserve missing distances for any relation or slice that is never written.
        distance_options = DatasetCreationOptions(fillvalue=np.float32(np.nan))
        for field in FIELD_NAMES:
            store.create_dataset(
                f"{field}/distance_m",
                shape=(self._num_frames, len(hand_slots), VERTEX_COUNT),
                dtype=np.float32,
                options=distance_options,
            )
            for flag in ("valid", "sign_complete"):
                store.create_dataset(
                    f"{field}/{flag}", shape=source_valid.shape, dtype=np.bool_
                )

    def write(
        self,
        distance_start: int,
        image_indices: NDArray[np.int64],
        distance_m: NDArray[np.float32],
        valid: NDArray[np.bool_],
        sign_complete: NDArray[np.bool_],
    ) -> None:
        """Write and read back one sequence's fields, with relation as the first axis."""
        num_frames = distance_m.shape[1]
        distance_stop = distance_start + num_frames
        if distance_start != self._next_frame or distance_stop > self._num_frames:
            raise ValueError(
                "Sequence distances do not follow the stored distance order"
            )
        # Coverage must be independent of validity, since an image may have no usable field.
        if self._written_images[image_indices].any():
            raise ValueError("Source image repeated in the proximity output")
        self._written_images[image_indices] = True
        order = np.argsort(image_indices)
        sorted_images = image_indices[order]
        image_selection = (
            slice(int(sorted_images[0]), int(sorted_images[-1]) + 1)
            if sorted_images[-1] - sorted_images[0] + 1 == len(sorted_images)
            else sorted_images
        )
        distance_selection = slice(distance_start, distance_stop)
        for i, field in enumerate(FIELD_NAMES):
            distance_path = f"{field}/distance_m"
            if valid[i].any():
                clipped = np.clip(
                    distance_m[i], -_DISTANCE_LIMIT_M, _DISTANCE_LIMIT_M
                )
                self._store.write(
                    distance_path, clipped, distance_selection, flush=False
                )
                if not np.array_equal(
                    self._store.read(distance_path, distance_selection),
                    clipped,
                    equal_nan=True,
                ):
                    raise ValueError(
                        f"Proximity distance readback failed for {field}"
                    )
            for flag, values in (
                ("valid", valid[i, order]),
                ("sign_complete", sign_complete[i, order]),
            ):
                path = f"{field}/{flag}"
                if values.any():
                    self._store.write(path, values, image_selection, flush=False)
                if not np.array_equal(
                    self._store.read(path, image_selection), values
                ):
                    raise ValueError(f"Proximity flag readback failed for {path}")
        self._next_frame = distance_stop

    def finish(self) -> None:
        """Require every source image and planned distance before the atomic commit."""
        if self._next_frame != self._num_frames or not self._written_images.all():
            raise ValueError("Incomplete proximity field coverage")
