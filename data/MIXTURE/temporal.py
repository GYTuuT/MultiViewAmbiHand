"""Provide configurable training and test mixtures of temporal chunk datasets."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import ConcatDataset

from common.training import SingleWarpSequenceAugmentor
from .._base.frame import build_frame_pipeline
from .._base.interaction_proximity import (
    DEFAULT_PROXIMITY_THRESHOLDS_M,
    INTERACTION_PROXIMITY_KEYS,
    empty_interaction_proximity_targets,
    validate_proximity_thresholds,
)
from .._base.joint_supervision import sanitize_supervision_targets
from .._base.temporal import _TemporalChunkDataset
from .recipe import TEMPORAL_RECIPE, read_recipe
from .sampling import fill_epoch_visits, training_visit_counts


class TemporalMixtureDataset(ConcatDataset[dict[str, Tensor]]):
    """Provide a budgeted training mixture or an ordered test concatenation.

    The recipe declares ordered branches, constructor parameters, training
    weights and optional integer-budget transfers. Test reads concatenate the
    selected branches in declaration order. Training weights count visits,
    including repeated rows and rows with invalid supervision.

    Parameters
    ----------
    mode : {"train", "test"}, default="train"
        Mixture role used to select the branch list.
    chunk_size : int, default=16
        Current-frame window shared by every branch.
    memory_capacity : int, default=6
        Visual-history length shared by every branch.
    resolution : int, default=256
        Square model-input resolution in pixels.
    num_hypotheses : int, default=100
        Number of pose hypotheses on the current axis.
    bbox_expansion : float, default=1.5
        Bounding-box expansion used by crop and resize.
    augment_pipeline : collections.abc.Sequence[str], default=(...)
        Frame augmentation blocks replayed across each training window.
        The default applies geometry, JPEG simulation, illuminant casts,
        color jitter, and noise in that order.
    train_epoch_size : int, default=200000
        Training chunk visits per epoch, independent of ``chunk_size``.
        Ignored in test mode.
    sampling_seed : int, default=3407
        Shared sampling seed, identical on every rank and independent of
        per-branch augmentation seeds. Ignored in test mode.
    reverse_probability, history_shortening_probability, stride_probability : float
        Train-only temporal probabilities, each disabled by default. Sources
        reverse windows, hide oldest prefix observations, or lower the
        frame rate synchronously across history and current.
    stride_min_fps : float, default=5.0
        Minimum target frame rate; slower sources retain their original rate.
    window_shift_radius : int, default=0
        Maximum train window anchor displacement in source sampling intervals.

    recipe_path : str or pathlib.Path
        JSON recipe with ordered train/test branches. Defaults to the packaged recipe.
    include_proximity_field : bool, default=False
        Include normalized contact targets on the current axis. Branches
        without annotations yield zeros with false validity flags.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Shared complete-contact and no-contact distances in metres.

    Notes
    -----
    Call ``set_epoch`` before iterating each training epoch; the runner's
    sampler hook does this automatically. It rebuilds the shared visit table
    and forwards the epoch to every source's augmentation replay, including
    in persistent workers. Each source is visited in full shuffled chunk
    cycles before any chunk repeats; unlike the frame mixture no
    moment-balanced sampling applies because a chunk already is one
    camera-timeline window. Temporal augmentation preserves those visit
    budgets but can overlap current windows. ``coverage`` counts the base
    layout, before augmentation and visit sampling. ``chunk_metadata`` takes
    a source-concatenation chunk index, not a training visit index, and returns
    that source's actual selection in the current epoch. Metadata appends
    ``dataset_idx`` and ``dataset_name`` labels; ``sample_metadata`` groups
    its output by source order. ``len(self)`` in test mode is the total chunk
    count. Test sources always retain their unaugmented ordered layout.
    """

    standard_output_keys: tuple[str, ...] = (
        "history_image",
        "history_root_rmt",
        "history_hand_rmt",
        "history_valid",
        "history_observation_valid",
        "history_pose_supervision_valid",
        "image",
        "is_right",
        "joint_supervision_valid",
        "joint_heatmap_valid",
        "hand_supervision_valid",
        "root_rmt",
        "hand_rmt",
        "multi_rmt",
        "hand_shape",
        "hand_trans",
        "root_depth",
        "joint3d",
        "joint2d",
        "proj_K",
        "image_size",
        "ori_ind",
        "chunk_idx",
    )

    def __init__(
        self,
        mode: Literal["train", "test"] = "train",
        chunk_size: int = 16,
        memory_capacity: int = 6,
        resolution: int = 256,
        num_hypotheses: int = 100,
        bbox_expansion: float = 1.5,
        train_epoch_size: int = 200_000,
        sampling_seed: int = 3407,
        reverse_probability: float = 0.0,
        history_shortening_probability: float = 0.0,
        window_shift_radius: int = 0,
        stride_probability: float = 0.0,
        stride_min_fps: float = 5.0,
        *,
        augment_pipeline: Sequence[str] = (
            "geometric",
            "jpeg",
            "illumination",
            "color",
            "noise",
        ),
        recipe_path: str | Path = TEMPORAL_RECIPE,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        self._include_proximity_field = include_proximity_field
        if include_proximity_field:
            proximity_thresholds_m = validate_proximity_thresholds(
                proximity_thresholds_m
            )
            self.standard_output_keys += INTERACTION_PROXIMITY_KEYS

        branches, include_left = read_recipe(recipe_path, mode)
        train_sample_counts = (
            training_visit_counts(branches, train_epoch_size, include_left)
            if mode == "train"
            else {}
        )
        self.source_names = tuple(
            train_sample_counts if mode == "train" else branches
        )
        self.separate_metric_sources = frozenset(
            name
            for name in self.source_names
            if branches[name].source.wild_validation_only
        )
        common_config: dict[str, Any] = {
            "chunk_size": chunk_size,
            "memory_capacity": memory_capacity,
            "resolution": resolution,
            "num_hypotheses": num_hypotheses,
            "bbox_expansion": bbox_expansion,
        }
        temporal_augmentation: dict[str, Any] = {
            "reverse_probability": reverse_probability,
            "history_shortening_probability": history_shortening_probability,
            "window_shift_radius": window_shift_radius,
            "stride_probability": stride_probability,
            "stride_min_fps": stride_min_fps,
        }
        if mode == "train":
            temporal_augmentation["sequence_augmentor"] = (
                SingleWarpSequenceAugmentor(
                    build_frame_pipeline(
                        mode,
                        resolution,
                        bbox_expansion,
                        augment_pipeline,
                        "temporal mixture",
                    )
                )
            )
        datasets = []
        for name in self.source_names:
            branch = branches[name]
            params = common_config.copy()
            if not branch.source.wild_validation_only:
                params.update(temporal_augmentation)
            params.update(branch.params)
            if (
                include_proximity_field
                and branch.source.supports_interaction_proximity
            ):
                params["include_proximity_field"] = True
                params["proximity_thresholds_m"] = proximity_thresholds_m
            if mode == "train":
                params["augmentation_seed"] = int(
                    np.random.SeedSequence(
                        [sampling_seed, branch.ordinal]
                    ).generate_state(1)[0]
                )
            datasets.append(
                branch.source.temporal(data_dir=branch.source.root, **params)
            )
        super().__init__(datasets)
        self.mode = mode
        self.sampling_seed = sampling_seed
        self.train_sample_counts = train_sample_counts
        self.cumulative_sample_sizes = np.cumsum(
            [len(dataset.frame_dataset) for dataset in self.sources]
        ).tolist()
        self._epoch_indices: torch.Tensor | None = None
        if mode == "train":
            self._epoch_indices = torch.empty(
                train_epoch_size, dtype=torch.int64
            ).share_memory_()
            self.set_epoch(0)

    def __len__(self) -> int:
        """Return chunk visits per epoch or all ordered test chunks."""
        if self._epoch_indices is not None:
            return len(self._epoch_indices)
        return super().__len__()

    @property
    def sources(self) -> tuple[_TemporalChunkDataset, ...]:
        """Return the per-branch temporal datasets behind the concatenation."""
        return cast("tuple[_TemporalChunkDataset, ...]", tuple(self.datasets))

    def set_epoch(self, epoch: int) -> None:
        """Rebuild training visits and advance every source's augmentation."""
        if self._epoch_indices is None:
            return
        fill_epoch_visits(
            self._epoch_indices,
            self.cumulative_sizes,
            tuple(self.train_sample_counts.values()),
            self.sampling_seed,
            epoch,
        )
        for dataset in self.sources:
            dataset.set_epoch(epoch)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """Return one chunk visit projected onto the standard output keys."""
        if self._epoch_indices is not None:
            index = int(self._epoch_indices[index].item())
        sample = super().__getitem__(index)
        sanitize_supervision_targets(sample)
        if (
            self._include_proximity_field
            and "interaction_proximity_field" not in sample
        ):
            sample.update(
                empty_interaction_proximity_targets(sample["ori_ind"].shape)
            )
        return {key: sample[key] for key in self.standard_output_keys}

    @property
    def coverage(self) -> dict[str, dict[str, int]]:
        """Return each source's chunk coverage keyed by branch name."""
        return {
            name: dataset.coverage
            for name, dataset in zip(self.source_names, self.sources, strict=True)
        }

    def chunk_metadata(self, chunk_idx: int) -> dict[str, Any]:
        """Return one source chunk's metadata with its dataset labels."""
        source_idx = int(
            np.searchsorted(
                np.asarray(self.cumulative_sizes), chunk_idx, side="right"
            )
        )
        start = 0 if source_idx == 0 else int(self.cumulative_sizes[source_idx - 1])
        metadata = self.sources[source_idx].chunk_metadata(chunk_idx - start)
        return {
            **metadata,
            "dataset_idx": source_idx,
            "dataset_name": self.source_names[source_idx],
        }

    def sample_metadata(self, sample_indices: NDArray[np.int64]) -> dict[str, Any]:
        """Describe source rows across branches, grouped by source order.

        ``sample_indices`` addresses the concatenated frame-row space whose
        boundaries are ``cumulative_sample_sizes``; arrays concatenate in
        source order while ``sequence_names`` and ``view_names`` interleave
        the same way.
        """
        sample_indices = np.asarray(sample_indices, dtype=np.int64)
        boundaries = np.asarray(self.cumulative_sample_sizes, dtype=np.int64)
        dataset_indices = np.searchsorted(boundaries, sample_indices, side="right")
        forwarded: list[dict[str, Any]] = []
        labels: list[int] = []
        for source_idx, dataset in enumerate(self.sources):
            local = sample_indices[dataset_indices == source_idx]
            if not len(local):
                continue
            offset = 0 if source_idx == 0 else int(boundaries[source_idx - 1])
            forwarded.append(dataset.sample_metadata(local - offset))
            labels.extend([source_idx] * len(local))
        merged: dict[str, Any] = {
            key: np.concatenate([part[key] for part in forwarded])
            if forwarded
            else np.empty(0, dtype=np.int64)
            for key in ("sample_indices", "annotation_indices", "frame_indices")
        }
        merged["hand_names"] = (
            np.concatenate([part["hand_names"] for part in forwarded])
            if forwarded
            else np.empty(0, dtype="<U1")
        )
        merged["sequence_names"] = tuple(
            name for part in forwarded for name in part["sequence_names"]
        )
        merged["view_names"] = tuple(
            name for part in forwarded for name in part["view_names"]
        )
        merged["dataset_indices"] = np.asarray(labels, dtype=np.int64)
        merged["dataset_names"] = np.asarray(
            [self.source_names[label] for label in labels]
        )
        return merged
