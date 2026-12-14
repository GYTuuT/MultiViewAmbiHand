"""Provide configurable training and test mixtures of model-frame datasets."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from torch.utils.data import ConcatDataset

from .._base.interaction_proximity import (
    DEFAULT_PROXIMITY_THRESHOLDS_M,
    INTERACTION_PROXIMITY_KEYS,
    empty_interaction_proximity_targets,
    validate_proximity_thresholds,
)
from .._base.joint_supervision import sanitize_supervision_targets
from .recipe import FRAME_RECIPE, read_recipe
from .sampling import fill_epoch_visits, group_moment_rows, training_visit_counts


class FrameMixtureDataset(ConcatDataset[dict[str, torch.Tensor]]):
    """Provide a budgeted training mixture or an ordered test concatenation.

    The recipe declares ordered branches, constructor parameters, training
    weights and optional integer-budget transfers. Test reads concatenate the
    selected branches in declaration order. Training weights count visits,
    including repeated rows and rows with invalid supervision.

    Parameters
    ----------
    mode : {"train", "test"}, default="train"
        Mixture role used to select the source list and dataset split mapping.
    resolution : int, default=256
        Square model-input resolution in pixels.
    num_hypotheses : int, default=100
        Number of pose and root-depth hypotheses.
    bbox_expansion : float, default=1.5
        Bounding-box expansion used by crop and resize.
    augment_pipeline : collections.abc.Sequence[str], default=(...)
        Training augmentations shared by all sources. The default applies
        geometry, JPEG simulation, illuminant casts, color jitter, and noise
        in that order.
    train_epoch_size : int, default=2500000
        Total training visits before sampler and batch tail handling. Ignored
        in test mode. Counts include visits without valid hand supervision.
    sampling_seed : int, default=3407
        Shared sampling seed, identical on every rank and independent of
        process or worker augmentation seeds. Ignored in test mode.

    recipe_path : str or pathlib.Path
        JSON recipe with ordered train/test branches. Defaults to the packaged recipe.
    test_source_names : sequence of str or None
        Test branches to construct, in evaluation order. Defaults to all recipe
        test branches and has no effect on training.
    include_proximity_field : bool, default=False
        Include normalized contact targets. Branches without annotations
        yield zeros with a false validity flag.
    proximity_thresholds_m : tuple of float, default=(0.0, 0.025)
        Shared complete-contact and no-contact distances in metres.

    Notes
    -----
    Call ``set_epoch`` before iterating each training epoch; the current DDP
    runner does this automatically. Persistent workers share the index buffer.
    The source datasets and ``cumulative_sizes`` describe the candidate pool;
    ``len(self)`` describes the training visit budget. ``train_sample_counts``
    reports that budget by branch. No full-image validity scan is performed
    during construction; recalibrate the budget if measured validity changes.
    """

    standard_output_keys: tuple[str, ...] = (
        "image",
        "is_right",
        "joint_supervision_valid",
        "joint_heatmap_valid",
        "hand_supervision_valid",
        "root_rmt",
        "hand_rmt",
        "multi_rmt",
        "multi_depth",
        "hand_shape",
        "hand_trans",
        "root_depth",
        "joint3d",
        "joint2d",
        "proj_K",
        "image_size",
    )

    def __init__(
        self,
        mode: Literal["train", "test"] = "train",
        resolution: int = 256,
        num_hypotheses: int = 100,
        bbox_expansion: float = 1.5,
        augment_pipeline: Sequence[str] = (
            "geometric",
            "jpeg",
            "illumination",
            "color",
            "noise",
        ),
        train_epoch_size: int = 2_500_000,
        sampling_seed: int = 3407,
        *,
        recipe_path: str | Path = FRAME_RECIPE,
        test_source_names: Sequence[str] | None = None,
        include_proximity_field: bool = False,
        proximity_thresholds_m: tuple[float, float] = DEFAULT_PROXIMITY_THRESHOLDS_M,
    ) -> None:
        self._include_proximity_field = include_proximity_field
        if include_proximity_field:
            proximity_thresholds_m = validate_proximity_thresholds(
                proximity_thresholds_m
            )
            self.standard_output_keys += INTERACTION_PROXIMITY_KEYS

        common_config: dict[str, Any] = {
            "resolution": resolution,
            "num_hypotheses": num_hypotheses,
            "bbox_expansion": bbox_expansion,
        }
        branches, include_left = read_recipe(recipe_path, mode)
        if mode == "test" and test_source_names is not None:
            branches = {name: branches[name] for name in test_source_names}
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
        datasets = []
        moment_groups = {}
        for source_idx, name in enumerate(self.source_names):
            branch = branches[name]
            params = common_config.copy()
            if not branch.source.wild_validation_only:
                params["augment_pipeline"] = augment_pipeline
            params.update(branch.params)
            if (
                include_proximity_field
                and branch.source.supports_interaction_proximity
            ):
                params["include_proximity_field"] = True
                params["proximity_thresholds_m"] = proximity_thresholds_m
            dataset = branch.source.frame(data_dir=branch.source.root, **params)
            datasets.append(dataset)
            if mode == "train" and branch.source.balance_frame_moments:
                moment_groups[source_idx] = group_moment_rows(
                    dataset.index.frame_indexmap
                )
        self._moment_groups = moment_groups
        super().__init__(datasets)
        self.sampling_seed = sampling_seed
        self._epoch_indices: torch.Tensor | None = None
        self.train_sample_counts: dict[str, int] = train_sample_counts
        if mode == "train":
            self._epoch_indices = torch.empty(
                train_epoch_size, dtype=torch.int64
            ).share_memory_()
            self.set_epoch(0)

    def __len__(self) -> int:
        """Return training visits per epoch or all ordered test samples."""
        if self._epoch_indices is not None:
            return len(self._epoch_indices)
        return super().__len__()

    def set_epoch(self, epoch: int) -> None:
        """Update training visits after the preceding iterator is exhausted."""
        if self._epoch_indices is None:
            return
        fill_epoch_visits(
            self._epoch_indices,
            self.cumulative_sizes,
            tuple(self.train_sample_counts.values()),
            self.sampling_seed,
            epoch,
            moment_groups=self._moment_groups,
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return one source sample projected onto the standard output keys."""
        if self._epoch_indices is not None:
            index = int(self._epoch_indices[index].item())
        sample = super().__getitem__(index)
        sanitize_supervision_targets(sample)
        if (
            self._include_proximity_field
            and "interaction_proximity_field" not in sample
        ):
            sample.update(empty_interaction_proximity_targets())
        return {key: sample[key] for key in self.standard_output_keys}
