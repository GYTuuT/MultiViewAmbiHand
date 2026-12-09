"""Shared evaluation loop for the full-weight single-view Swarm entries."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from common.training.ddp_runner import EvaluationBatchOutput
from data.MIXTURE import FrameMixtureDataset, TemporalMixtureDataset
from data.MIXTURE.evaluation import (
    SourceLabeledTestMixture,
    split_evaluation_step_by_source,
)
from data.MIXTURE.recipe import FRAME_RECIPE, TEMPORAL_RECIPE

from ...factory import create_heatmap_trans, create_pose_dynamics
from ...HeatmapTrans import HeatmapTrans
from ...PoseDynamics import PoseDynamics
from ...training.configs import (
    FrameDataConfig,
    HeatmapTransModelConfig,
    PoseDynamicsModelConfig,
    TemporalDataConfig,
)

__all__ = [
    "EvaluationRuntimeConfig",
    "EvaluationDataset",
    "build_frame_test_dataset",
    "build_heatmap_trans_model",
    "build_pose_dynamics_model",
    "build_temporal_test_dataset",
    "run_full_evaluation",
]

type EvaluationBatchFn = Callable[[nn.Module, dict[str, Any]], EvaluationBatchOutput]
type EvaluationDataset = Literal[
    "DexYCB", "Arctic-P1", "Arctic-P2", "HO3Dv3-Mv", "OakInk", "WildValidation"
]

_DATASET_BRANCHES: dict[EvaluationDataset, tuple[str, ...]] = {
    "DexYCB": ("DexYCB",),
    "Arctic-P1": ("Arctic-p1",),
    "Arctic-P2": ("Arctic-p2",),
    "HO3Dv3-Mv": ("HO3Dv3-Mv",),
    "OakInk": ("OakInk",),
    # The packaged recipe evaluates both mirrored validation branches.
    "WildValidation": ("WildValidation-right", "WildValidation-left"),
}


@dataclass(frozen=True, slots=True)
class EvaluationRuntimeConfig:
    """Select the inference device and single-dataset loader resources."""

    device: str = "cuda:0"
    precision: Literal["float32", "bfloat16-mixed"] = "float32"
    batch_size: int = 32
    num_workers: int = 4
    seed: int = 3407


def build_heatmap_trans_model(config: HeatmapTransModelConfig) -> HeatmapTrans:
    """Build the network described by one HeatmapTrans run configuration."""
    return create_heatmap_trans(
        **asdict(config), pretrained_backbone_source=None, freeze_backbone=True
    )


def build_pose_dynamics_model(config: PoseDynamicsModelConfig) -> PoseDynamics:
    """Build the network described by one PoseDynamics run configuration."""
    return create_pose_dynamics(
        **asdict(config), pretrained_backbone_source=None, freeze_backbone=True
    )


def build_frame_test_dataset(
    data: FrameDataConfig, *, dataset: EvaluationDataset
) -> SourceLabeledTestMixture:
    """Construct one recipe-configured frame test dataset with source labels."""
    return SourceLabeledTestMixture(
        FrameMixtureDataset(
            mode="test",
            resolution=data.resolution,
            num_hypotheses=data.num_hypotheses,
            bbox_expansion=data.bbox_expansion,
            augment_pipeline=data.augment_pipeline,
            sampling_seed=data.sampling_seed,
            recipe_path=data.recipe_path or FRAME_RECIPE,
            test_source_names=_DATASET_BRANCHES[dataset],
        )
    )


def build_temporal_test_dataset(
    data: TemporalDataConfig, *, dataset: EvaluationDataset, memory_capacity: int
) -> SourceLabeledTestMixture:
    """Construct one recipe-configured Motion test dataset with source labels."""
    recipe_path = Path(data.recipe_path or TEMPORAL_RECIPE)
    with TemporaryDirectory() as directory:
        document = json.loads(recipe_path.read_text(encoding="utf-8"))
        test_rows = {row["name"]: row for row in document["test"]}
        document["test"] = [test_rows[name] for name in _DATASET_BRANCHES[dataset]]
        selected_recipe = Path(directory) / "test_recipe.json"
        selected_recipe.write_text(json.dumps(document), encoding="utf-8")
        mixture = TemporalMixtureDataset(
            mode="test",
            chunk_size=data.chunk_size,
            memory_capacity=memory_capacity,
            resolution=data.resolution,
            num_hypotheses=data.num_hypotheses,
            bbox_expansion=data.bbox_expansion,
            sampling_seed=data.sampling_seed,
            recipe_path=selected_recipe,
        )
    return SourceLabeledTestMixture(mixture)


def run_full_evaluation(
    *,
    model: nn.Module,
    weights: Path,
    dataset: Dataset[dict[str, Any]],
    evaluation_batch_fn: EvaluationBatchFn,
    separate_metric_sources: frozenset[str],
    runtime: EvaluationRuntimeConfig,
    description: str,
) -> dict[str, float]:
    """Strictly load one export and report source and overall metric means."""
    device = torch.device(runtime.device)
    torch.manual_seed(runtime.seed)
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    del state
    model.to(device).eval()

    loader = DataLoader(
        dataset,
        batch_size=runtime.batch_size,
        shuffle=False,
        num_workers=runtime.num_workers,
        pin_memory=device.type == "cuda",
    )
    source_step = split_evaluation_step_by_source(
        evaluation_batch_fn, separate_metric_sources=separate_metric_sources
    )
    totals: dict[str, float] = {}
    counts: dict[str, float] = {}
    print(
        f"Evaluating {description} from {weights} on {device} ({runtime.precision})",
        flush=True,
    )
    with (
        torch.inference_mode(),
        tqdm(loader, desc=description, unit="batch", dynamic_ncols=True) as batches,
    ):
        for batch in batches:
            moved = {
                name: (
                    value.to(device, non_blocking=True)
                    if isinstance(value, Tensor)
                    else value
                )
                for name, value in batch.items()
            }
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=runtime.precision == "bfloat16-mixed",
            ):
                output = source_step(model, moved)
            for name, contribution in output.metrics.items():
                totals[name] = totals.get(name, 0.0) + _scalar(contribution.total)
                counts[name] = counts.get(name, 0.0) + _scalar(contribution.count)

    metrics = {
        name: total / counts[name]
        for name, total in totals.items()
        if counts[name] > 0
    }
    print(f"\n{description}")
    for name in sorted(metrics):
        print(f"  {name}: {metrics[name]:.6f}  count={counts[name]:g}")
    return metrics


def _scalar(value: Tensor | float | int) -> float:
    """Convert one additive statistic to a host float."""
    return (
        float(value.detach().item()) if isinstance(value, Tensor) else float(value)
    )
