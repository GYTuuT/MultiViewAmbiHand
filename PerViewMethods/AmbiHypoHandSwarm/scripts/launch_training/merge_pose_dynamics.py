"""Export one PoseDynamics model from a Stage 1 run and its two branches."""

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.getcwd())

import torch

from PerViewMethods.AmbiHypoHandSwarm.factory import create_pose_dynamics
from PerViewMethods.AmbiHypoHandSwarm.feature_extractor import BackboneType
from PerViewMethods.AmbiHypoHandSwarm.training.checkpoints import (
    merge_pose_dynamics_state_dicts,
)
from PerViewMethods.AmbiHypoHandSwarm.training.run_directories import (
    backbone_run_root,
    create_run_directory,
    select_export_run,
)


@dataclass
class ExportConfig:
    """Select the three exports that contribute to one merged model.

    Every field left as ``None`` requires exactly one exported run of that
    stage in the run directory of ``backbone_type``. Name the runs explicitly
    when that directory holds several.
    """

    stage1_directory: Path | None = None
    sampler_run_name: str | None = None
    motion_run_name: str | None = None
    backbone_type: BackboneType = "vit_base"


def main() -> None:
    config = ExportConfig()
    run_root = backbone_run_root(config.backbone_type)
    baseline = config.stage1_directory or select_export_run(run_root, "pose_stage1")
    sampler = select_export_run(run_root, "pose_sampler", config.sampler_run_name)
    motion = select_export_run(run_root, "motion", config.motion_run_name)
    stage1_weights = baseline / "model_weights.pt"
    sampler_weights = sampler / "model_weights.pt"
    motion_weights = motion / "model_weights.pt"
    stage1_state, sampler_state, motion_state = (
        torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        for weights in (stage1_weights, sampler_weights, motion_weights)
    )
    # Resuming Stage 1 replaces its export in place. A branch exported before
    # that resume keeps the previous frozen frame model.
    for directory, branch in ((sampler, sampler_state), (motion, motion_state)):
        for name, tensor in stage1_state.items():
            if name.startswith(("frame_pose.", "mano.")) and not torch.equal(
                tensor, branch[name]
            ):
                raise ValueError(
                    f"{directory} has different frozen Stage 1 weights at {name}"
                )
    merged = merge_pose_dynamics_state_dicts(
        stage1_state, sampler_state, motion_state
    )
    model = create_pose_dynamics(
        backbone_type=config.backbone_type,
        pretrained_backbone_source=None,
        flow_steps=3,
    )
    model.load_state_dict(merged, strict=True)
    output_directory = create_run_directory(run_root, "pose_dynamics")
    weights = output_directory / "model_weights.pt"
    sources = {
        "pose_stage1": str(stage1_weights),
        "pose_sampler": str(sampler_weights),
        "motion": str(motion_weights),
    }
    with TemporaryDirectory(dir=output_directory) as directory:
        temporary = Path(directory)
        torch.save(model.state_dict(), temporary / weights.name)
        (temporary / "weight_sources.json").write_text(
            json.dumps(sources, indent=2, sort_keys=True) + "\n"
        )
        (temporary / weights.name).replace(weights)
        (temporary / "weight_sources.json").replace(
            output_directory / "weight_sources.json"
        )
    print(weights)
