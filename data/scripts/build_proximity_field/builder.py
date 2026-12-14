"""Plan physical frames, build source sequences, and install one H5."""

from __future__ import annotations

import errno
import multiprocessing
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.typing import NDArray
from tqdm import tqdm

from common.utils.io.h5_store import atomic_replace_h5, open_h5_readonly
from data._base.index import _DatasetIndexBase

from .proximity_field_h5 import FIELD_NAMES, VERTEX_COUNT, PhysicalFieldWriter
from .scene import (
    ProximityQueries,
    SceneReader,
    verify_shared_scene,
    verify_triangle_distances,
)

__all__ = ["build_proximity_field"]


@dataclass(frozen=True)
class _PhysicalFramePlan:
    """Physical frame identities and their source images in grouped order."""

    physical_keys: NDArray[np.int32]
    image_to_physical: NDArray[np.int32]
    reference_image_indices: NDArray[np.int32]
    images_by_physical: NDArray[np.int64]
    physical_frame_offsets: NDArray[np.int64]


@dataclass(frozen=True)
class SequenceTask:
    """One source sequence's proximity queries for a worker process.

    Attributes
    ----------
    name : str
        Native source sequence name.
    distance_start : int
        Position of the sequence's first distance in the output array.
    image_indices : numpy.ndarray
        Source image indices used by this sequence. Shape: (num_images,).
    image_offsets : numpy.ndarray
        Offsets into ``image_indices`` for each query, with a final stop offset.
        A query covers a physical frame or a single image.
    reference_image_indices : numpy.ndarray
        Image providing the native scene for each query. A value of -1 marks
        the absence of any eligible hand.
    source_valid : numpy.ndarray
        Source hand eligibility for each image. Shape:
        (num_images, num_hand_slots).
    audit_positions : tuple of int
        Sequence-local query positions checked independently with Trimesh.
    """

    name: str
    distance_start: int
    image_indices: NDArray[np.int64]
    image_offsets: NDArray[np.int64]
    reference_image_indices: NDArray[np.int32]
    source_valid: NDArray[np.bool_]
    audit_positions: tuple[int, ...]


@dataclass(frozen=True)
class SequenceResult:
    """Distances and per-image eligibility produced by a worker.

    Attributes
    ----------
    distance_m : numpy.ndarray
        Untruncated metres in relation, query, hand-slot, vertex order.
        Shape: (2, num_queries, num_hand_slots, VERTEX_COUNT).
    valid : numpy.ndarray
        Per-image field availability in the same relation order. Shape:
        (2, num_images, num_hand_slots).
    sign_complete : numpy.ndarray
        Whether the field is available for the image and all target surfaces
        support inside queries. Shape:
        (2, num_images, num_hand_slots).
    missing_objects : collections.Counter
        Count of physical frames grouped by unavailable object input.
    """

    distance_m: NDArray[np.float32]
    valid: NDArray[np.bool_]
    sign_complete: NDArray[np.bool_]
    missing_objects: Counter[str]


@torch.inference_mode()
def _compute_sequence(
    reader: SceneReader, queries: ProximityQueries, task: SequenceTask
) -> SequenceResult:
    """Compute both fields and run enabled scene audits for one sequence."""
    num_frames = len(task.reference_image_indices)
    num_slots = task.source_valid.shape[1]
    distance_m = np.full(
        (2, num_frames, num_slots, VERTEX_COUNT), np.nan, np.float32
    )
    valid = np.zeros((2, len(task.image_indices), num_slots), dtype=bool)
    sign_complete = np.zeros_like(valid)
    missing_objects: Counter[str] = Counter()
    eligible_frames = np.flatnonzero(task.reference_image_indices >= 0)
    # Audit every Trimesh sample across views as well as each sequence's ends.
    cross_view_frames = set(task.audit_positions)
    if len(eligible_frames):
        cross_view_frames.update(
            {
                int(eligible_frames[0]),
                int(eligible_frames[len(eligible_frames) // 2]),
                int(eligible_frames[-1]),
            }
        )

    for frame_position in eligible_frames:
        first_image, stop_image = task.image_offsets[
            frame_position : frame_position + 2
        ]
        view_source_valid = task.source_valid[first_image:stop_image]
        hands_needed = view_source_valid.any(axis=0)
        # Hand-hand requires at least one view where both slots are eligible.
        pair_mask = view_source_valid & view_source_valid.all(axis=1, keepdims=True)
        paired = num_slots == 2 and bool(pair_mask.any())
        reference_image = int(task.reference_image_indices[frame_position])
        scene = reader.read(reference_image, hands_needed)
        if scene.missing_object_reason is not None:
            missing_objects[scene.missing_object_reason] += 1
        fields = queries.compute(scene, paired)
        context = f"{task.name}, source image {reference_image}"

        if frame_position in cross_view_frames:
            frame_images = task.image_indices[first_image:stop_image]
            other_images = frame_images[frame_images != reference_image]
            if len(other_images):
                for other_image in np.unique(other_images[[0, -1]]):
                    candidate = reader.read(int(other_image), hands_needed)
                    # Some sources omit fits for evaluation images or invalid cameras.
                    if any(
                        needed and hand is None
                        for needed, hand in zip(
                            hands_needed, candidate.hands, strict=True
                        )
                    ):
                        continue
                    verify_shared_scene(
                        scene,
                        candidate,
                        fields,
                        queries.compute(candidate, paired),
                        f"{context}, images {reference_image} and {other_image}",
                    )
        if frame_position in task.audit_positions:
            verify_triangle_distances(scene, fields, context)

        for relation, (relation_valid, hand_fields) in enumerate(
            zip((view_source_valid, pair_mask), fields, strict=True)
        ):
            for slot, field in enumerate(hand_fields):
                if field is None:
                    continue
                if not np.isfinite(field.distance_m).all():
                    raise ValueError(
                        f"{context}: non-finite distances for hand {slot}"
                    )
                distance_m[relation, frame_position, slot] = field.distance_m
                valid[relation, first_image:stop_image, slot] = relation_valid[
                    :, slot
                ]
                if field.sign_complete:
                    sign_complete[relation, first_image:stop_image, slot] = (
                        relation_valid[:, slot]
                    )
    return SequenceResult(distance_m, valid, sign_complete, missing_objects)


_worker_reader: SceneReader
_worker_queries: ProximityQueries | None


def _initialize_worker(
    open_reader: Callable[[], SceneReader], reuse_surfaces_across_sequences: bool
) -> None:
    global _worker_reader, _worker_queries
    torch.set_num_threads(1)
    _worker_reader = open_reader()
    _worker_queries = ProximityQueries() if reuse_surfaces_across_sequences else None


def _run_worker_task(task: SequenceTask) -> SequenceResult:
    return _compute_sequence(
        _worker_reader, _worker_queries or ProximityQueries(), task
    )


def _run_sequences(
    tasks: Iterator[SequenceTask],
    open_reader: Callable[[], SceneReader],
    workers: int,
    reuse_surfaces_across_sequences: bool = True,
) -> Iterator[tuple[SequenceTask, SequenceResult]]:
    """Yield bounded sequence results in source order from one or more workers."""
    if workers == 1:
        torch.set_num_threads(1)
        reader = open_reader()
        try:
            queries = ProximityQueries() if reuse_surfaces_across_sequences else None
            for task in tasks:
                yield (
                    task,
                    _compute_sequence(reader, queries or ProximityQueries(), task),
                )
        finally:
            reader.close()
        return

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_worker,
        initargs=(open_reader, reuse_surfaces_across_sequences),
    ) as pool:
        pending: deque[tuple[SequenceTask, Future[SequenceResult]]] = deque()
        for _ in range(workers):
            task = next(tasks, None)
            if task is None:
                break
            pending.append((task, pool.submit(_run_worker_task, task)))

        while pending:
            task, future = pending.popleft()
            try:
                result = future.result()
            except OSError as error:
                if error.errno not in {errno.EAGAIN, errno.ESTALE, errno.ETIMEDOUT}:
                    raise
                tqdm.write(f"Retrying {task.name} after transient IO error: {error}")
                result = pool.submit(_run_worker_task, task).result()
            yield task, result

            following = next(tasks, None)
            if following is not None:
                pending.append((following, pool.submit(_run_worker_task, following)))


def _plan_physical_frames(
    frame_indexmap: NDArray[np.integer], source_valid: NDArray[np.bool_]
) -> _PhysicalFramePlan:
    # Camera identity is excluded from the physical key.
    physical_keys, image_to_physical, images_per_physical = np.unique(
        frame_indexmap[:, (0, 2)], axis=0, return_inverse=True, return_counts=True
    )
    physical_keys = physical_keys.astype(np.int32, copy=False)
    image_to_physical = image_to_physical.astype(np.int32, copy=False)
    source_image_indices = np.arange(len(frame_indexmap), dtype=np.int32)
    hand_counts = source_valid.sum(axis=1, dtype=np.int8)
    # Prefer the view with the most eligible hands, then the lowest image index.
    best_hand_counts = np.zeros(len(physical_keys), dtype=np.int8)
    np.maximum.at(best_hand_counts, image_to_physical, hand_counts)
    candidates = hand_counts == best_hand_counts[image_to_physical]
    reference_image_indices = np.full(
        len(physical_keys), len(frame_indexmap), dtype=np.int32
    )
    np.minimum.at(
        reference_image_indices,
        image_to_physical[candidates],
        source_image_indices[candidates],
    )
    reference_image_indices[best_hand_counts == 0] = -1
    return _PhysicalFramePlan(
        physical_keys=physical_keys,
        image_to_physical=image_to_physical,
        reference_image_indices=reference_image_indices,
        images_by_physical=np.argsort(image_to_physical, kind="stable"),
        physical_frame_offsets=np.r_[0, images_per_physical.cumsum()],
    )


def _audit_frames(
    frame_names: NDArray[np.object_],
    plan: _PhysicalFramePlan,
    pilot_examples: tuple[str, ...],
) -> set[int]:
    eligible_frames = np.flatnonzero(plan.reference_image_indices >= 0)
    audit_physical_frames = set(
        plan.image_to_physical[np.isin(frame_names, pilot_examples)].tolist()
    )
    if len(eligible_frames):
        audit_physical_frames.update(
            np.random.default_rng(0)
            .choice(
                eligible_frames, size=min(len(eligible_frames), 5), replace=False
            )
            .tolist()
        )
    return audit_physical_frames


def _split_image_indices(
    frame_names: NDArray[np.object_], split_dir: Path
) -> dict[str, NDArray[np.int64] | slice]:
    split_files = sorted(split_dir.rglob("*.txt"))
    if not split_files:
        return {"all": slice(None)}

    image_name_to_index = {name: i for i, name in enumerate(frame_names)}
    return {
        path.relative_to(split_dir).with_suffix("").as_posix(): np.asarray(
            [
                image_name_to_index[key]
                for key in path.read_text(encoding="utf-8").splitlines()
                if key
            ],
            dtype=np.int64,
        )
        for path in split_files
    }


def _sequence_tasks(
    plan: _PhysicalFramePlan,
    sequence_names: NDArray[np.object_],
    source_valid: NDArray[np.bool_],
    audit_physical_frames: set[int],
    share_across_views: bool,
) -> Iterator[SequenceTask]:
    sequence_starts = np.unique(plan.physical_keys[:, 0], return_index=True)[1]
    sequence_stops = np.r_[sequence_starts[1:], len(plan.physical_keys)]
    sorted_audit_frames = sorted(audit_physical_frames)
    for start, stop in zip(
        sequence_starts.tolist(), sequence_stops.tolist(), strict=True
    ):
        first_image, stop_image = plan.physical_frame_offsets[[start, stop]]
        sequence_images = plan.images_by_physical[first_image:stop_image]
        sequence_valid = source_valid[sequence_images]
        if share_across_views:
            distance_start = start
            image_offsets = (
                plan.physical_frame_offsets[start : stop + 1] - first_image
            )
            references = plan.reference_image_indices[start:stop]
            audit_positions = tuple(
                frame - start
                for frame in sorted_audit_frames
                if start <= frame < stop
            )
        else:
            distance_start = int(first_image)
            image_offsets = np.arange(len(sequence_images) + 1, dtype=np.int64)
            references = np.where(
                sequence_valid.any(axis=1), sequence_images, -1
            ).astype(np.int32)
            audit_positions = tuple(
                np.flatnonzero(
                    np.isin(
                        plan.image_to_physical[sequence_images], sorted_audit_frames
                    )
                ).tolist()
            )
        yield SequenceTask(
            name=str(sequence_names[plan.physical_keys[start, 0]]),
            distance_start=distance_start,
            image_indices=sequence_images,
            image_offsets=image_offsets,
            reference_image_indices=references,
            source_valid=sequence_valid,
            audit_positions=audit_positions,
        )


def build_proximity_field(
    *,
    ground_truth_path: Path,
    output_path: Path,
    hand_slots: tuple[str, ...],
    open_reader: Callable[[], SceneReader],
    workers: int,
    source_valid: NDArray[np.bool_] | None = None,
    split_dir: Path | None = None,
    pilot_examples: tuple[str, ...] = (),
    share_across_views: bool = True,
    source_index: _DatasetIndexBase | None = None,
    reuse_surfaces_across_sequences: bool = True,
) -> None:
    """Build one dataset's proximity H5.

    The builder groups source images by physical frame, chooses one native
    scene per frame or image, computes both proximity relations, and streams validated
    results into an atomically installed H5. Cross-view and independent
    Trimesh checks run before a sequence is written.

    Parameters
    ----------
    ground_truth_path : pathlib.Path
        Packed GroundTruth H5 supplying frame names, sequence names, physical
        addresses, and split files.
    output_path : pathlib.Path
        Destination proximity H5, which must differ from the GroundTruth.
    hand_slots : tuple of str
        Native source hand-slot names in stored axis order.
    open_reader : callable
        Factory returning a process-local ``SceneReader``.
    workers : int
        Number of spawned worker processes. One runs in the caller process.
    source_valid : numpy.ndarray or None, default=None
        Per-image, per-slot source eligibility. Shape:
        (num_images, num_hand_slots). All entries default to true.
    split_dir : pathlib.Path or None, default=None
        Directory of split manifests belonging to this GroundTruth artifact.
        Defaults to the sibling ``splits`` directory. Coverage uses the full
        artifact when the directory contains no manifests.
    pilot_examples : tuple of str, default=()
        Source image keys selecting physical frames for independent Trimesh
        checks. Shared fields use the selected reference image. Per-image fields
        check each eligible image of the sampled frames.
    share_across_views : bool, default=True
        Save a shared distance for each physical frame. Disable for independent
        native fits whose geometry differs between views.
    source_index : _DatasetIndexBase or None, default=None
        Complete index in the source reader's image order for a GroundTruth
        without stored identity tables. Otherwise read those tables from H5.
    reuse_surfaces_across_sequences : bool, default=True
        Keep rigid surface queries for the worker lifetime. Disable when object
        geometry is sequence-specific and there are many distinct assets.

    Side Effects
    ------------
    Reports build stages, physical-frame progress, and split coverage.
    Replaces ``output_path`` only after all sequences and readback checks complete.

    Raises
    ------
    ValueError
        If the output path aliases GroundTruth or sampled views violate the
        geometry, distance, sign, or coverage contract.
    """
    if ground_truth_path.resolve() == output_path.resolve():
        raise ValueError("The proximity output must be separate from GroundTruth")

    started = perf_counter()
    print(f"Reading GroundTruth metadata from {ground_truth_path}", flush=True)
    if source_index is None:
        with open_h5_readonly(ground_truth_path) as source:
            frame_names = source.read("metadata/frame_names", asstr=True)
            sequence_names = source.read("metadata/sequence_names", asstr=True)
            frame_indexmap = source.read("metadata/frame_indexmap")
    else:
        frame_names = np.asarray(source_index.frame_names, dtype=object)
        sequence_names = np.asarray(source_index.sequence_names, dtype=object)
        frame_indexmap = source_index.frame_indexmap
    if source_valid is None:
        source_valid = np.ones((len(frame_names), len(hand_slots)), dtype=bool)
    print(f"Planning physical frames for {len(frame_names):,} images", flush=True)
    plan = _plan_physical_frames(frame_indexmap, source_valid)
    print(
        f"Preparing audit samples and splits for {len(plan.physical_keys):,} physical frames",
        flush=True,
    )
    audit_physical_frames = _audit_frames(frame_names, plan, pilot_examples)
    split_image_indices = _split_image_indices(
        frame_names,
        ground_truth_path.parent / "splits" if split_dir is None else split_dir,
    )
    tasks = _sequence_tasks(
        plan, sequence_names, source_valid, audit_physical_frames, share_across_views
    )
    image_to_distance_index = None
    if not share_across_views:
        image_to_distance_index = np.empty(len(frame_names), dtype=np.int32)
        image_to_distance_index[plan.images_by_physical] = np.arange(
            len(frame_names), dtype=np.int32
        )

    missing_objects: Counter[str] = Counter()
    print("Preparing temporary H5 and checking its metadata", flush=True)
    with atomic_replace_h5(output_path) as store:
        writer = PhysicalFieldWriter(
            store,
            frame_names,
            sequence_names,
            hand_slots,
            plan.physical_keys,
            plan.image_to_physical,
            plan.reference_image_indices,
            source_valid,
            image_to_distance_index=image_to_distance_index,
        )
        with tqdm(
            total=len(plan.physical_keys)
            if share_across_views
            else len(frame_names),
            desc=(
                "Compute, check and write physical frames"
                if share_across_views
                else "Compute, check and write images"
            ),
            unit="frame" if share_across_views else "image",
            mininterval=1.0,
            dynamic_ncols=True,
        ) as progress:
            for task, result in _run_sequences(
                tasks, open_reader, workers, reuse_surfaces_across_sequences
            ):
                writer.write(
                    task.distance_start,
                    task.image_indices,
                    result.distance_m,
                    result.valid,
                    result.sign_complete,
                )
                missing_objects.update(result.missing_objects)
                progress.update(len(task.reference_image_indices))

        print("Checking output coverage and reporting splits", flush=True)
        writer.finish()

        usable_masks = [store.read(f"{field}/valid") for field in FIELD_NAMES]
        sign_masks = [store.read(f"{field}/sign_complete") for field in FIELD_NAMES]
        for split, indices in split_image_indices.items():
            usable = [int(mask[indices].sum()) for mask in usable_masks]
            signed = [int(mask[indices].sum()) for mask in sign_masks]
            split_source_valid = source_valid[indices]
            eligible = int(split_source_valid.sum())
            print(
                f"{split}: {len(split_source_valid)} images, {eligible} eligible hands, "
                f"hand-object {usable[0]} ({signed[0]} complete signs), "
                f"hand-hand {usable[1]} ({signed[1]} complete signs)",
                flush=True,
            )

        print("Installing proximity H5", flush=True)

    print(
        f"{output_path}: {len(frame_names)} images, "
        f"{len(plan.physical_keys)} physical frames, "
        f"{output_path.stat().st_size / 2**30:.3f} GiB, "
        f"{perf_counter() - started:.1f} s, "
        f"physical frames missing object inputs: {dict(missing_objects)}",
        flush=True,
    )
