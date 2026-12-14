"""Bind ordered JSON mixture branches to repository datasets and their data roots."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ProjectPathManager import PROJECT_PATH_MANAGER
from .._base.frame import _FrameDatasetBase
from .._base.temporal import _TemporalChunkDataset
from ..Arctic.dataset_frame import ArcticFrameDataset
from ..Arctic.dataset_temporal import ArcticTemporalChunkDataset
from ..Contact4D.dataset_frame import Contact4DFrameDataset
from ..Contact4D.dataset_temporal import Contact4DTemporalChunkDataset
from ..DexYCB.dataset_frame import DexycbFrameDataset
from ..DexYCB.dataset_temporal import DexycbTemporalChunkDataset
from ..EgoEMG.dataset_frame import EgoEMGFrameDataset
from ..EgoEMG.dataset_temporal import EgoEMGTemporalChunkDataset
from ..H2O3D.dataset_frame import H2O3DTrainFrameDataset
from ..H2O3D.dataset_temporal import H2O3DTrainTemporalChunkDataset
from ..HO3Dv3_Mv.dataset_frame import Ho3dv3MvFrameDataset
from ..HO3Dv3_Mv.dataset_temporal import Ho3dv3MvTemporalChunkDataset
from ..HOT3D.dataset_frame import HOT3DFrameDataset
from ..HOT3D.dataset_temporal import HOT3DTemporalChunkDataset
from ..HRDexDB.dataset_frame import HRDexDBFrameDataset
from ..HRDexDB.dataset_temporal import HRDexDBTemporalChunkDataset
from ..HanCo.dataset_frame import HancoFrameDataset
from ..HanCo.dataset_temporal import HancoTemporalChunkDataset
from ..InterHand.dataset_frame import (
    InterHandSingleFrameDataset,
    InterHandSingleFrameDatasetExpand,
)
from ..InterHand.dataset_temporal import (
    InterHandInteractTemporalChunkDataset,
    InterHandSingleTemporalChunkDataset,
)
from ..OakInk.dataset_frame import OakInkFrameDataset
from ..OakInk.dataset_temporal import OakInkTemporalChunkDataset
from ..OakInk2.dataset_frame import OakInk2FrameDataset
from ..OakInk2.dataset_temporal import OakInk2TemporalChunkDataset
from ..ReInterHand.dataset_frame import ReInterHandFrameDataset
from ..ReInterHand.dataset_temporal import ReInterHandTemporalChunkDataset
from ..SHOW3D.dataset_frame import SHOW3DFrameDataset
from ..SHOW3D.dataset_temporal import SHOW3DTemporalChunkDataset
from ..SynGraspXL.dataset_frame import SynGraspXLFrameDataset
from ..SynGraspXL.dataset_temporal import SynGraspXLTemporalChunkDataset
from ..TACO.dataset_frame import TACOFrameDataset
from ..TACO.dataset_temporal import TACOTemporalChunkDataset

from ..WildValidation import (
    WildValidationFrameDataset,
    WildValidationTemporalChunkDataset,
)

_RECIPE_DIRECTORY = Path(__file__).with_name("recipes")

FRAME_RECIPE = _RECIPE_DIRECTORY / "frame.json"
TEMPORAL_RECIPE = _RECIPE_DIRECTORY / "temporal.json"
INTERACTION_PROXIMITY_FRAME_RECIPE = (
    _RECIPE_DIRECTORY / "interaction_proximity_frame.json"
)
INTERACTION_PROXIMITY_TEMPORAL_RECIPE = (
    _RECIPE_DIRECTORY / "interaction_proximity_temporal.json"
)


@dataclass(frozen=True)
class SourceBinding:
    """A dataset installation and the frame/chunk constructors consuming it."""

    root: Path
    frame: Callable[..., _FrameDatasetBase[Any]]
    temporal: Callable[..., _TemporalChunkDataset]
    balance_frame_moments: bool = False
    wild_validation_only: bool = False
    supports_interaction_proximity: bool = False


SOURCES = {
    "Arctic": SourceBinding(
        PROJECT_PATH_MANAGER.arctic.root,
        ArcticFrameDataset,
        ArcticTemporalChunkDataset,
        supports_interaction_proximity=True,
    ),
    "DexYCB": SourceBinding(
        PROJECT_PATH_MANAGER.dexycb.root,
        DexycbFrameDataset,
        DexycbTemporalChunkDataset,
        supports_interaction_proximity=True,
    ),
    "HO3Dv3-Mv": SourceBinding(
        PROJECT_PATH_MANAGER.ho3dv3.root,
        Ho3dv3MvFrameDataset,
        Ho3dv3MvTemporalChunkDataset,
        supports_interaction_proximity=True,
    ),
    "OakInk": SourceBinding(
        PROJECT_PATH_MANAGER.oakink.root,
        OakInkFrameDataset,
        OakInkTemporalChunkDataset,
        supports_interaction_proximity=True,
    ),
    "HanCo": SourceBinding(
        PROJECT_PATH_MANAGER.hanco.root, HancoFrameDataset, HancoTemporalChunkDataset
    ),
    "H2O3D": SourceBinding(
        PROJECT_PATH_MANAGER.h2o3d.root,
        H2O3DTrainFrameDataset,
        H2O3DTrainTemporalChunkDataset,
        supports_interaction_proximity=True,
    ),
    "InterHand": SourceBinding(
        PROJECT_PATH_MANAGER.interhand.root,
        InterHandSingleFrameDataset,
        InterHandSingleTemporalChunkDataset,
        balance_frame_moments=True,
    ),
    "InterHandInteract": SourceBinding(
        PROJECT_PATH_MANAGER.interhand.root,
        InterHandSingleFrameDatasetExpand,
        InterHandInteractTemporalChunkDataset,
        balance_frame_moments=True,
        supports_interaction_proximity=True,
    ),
    "ReInterHand": SourceBinding(
        PROJECT_PATH_MANAGER.reinterhand.root,
        ReInterHandFrameDataset,
        ReInterHandTemporalChunkDataset,
        balance_frame_moments=True,
        supports_interaction_proximity=True,
    ),
    "HOT3D": SourceBinding(
        PROJECT_PATH_MANAGER.hot3d.root,
        HOT3DFrameDataset,
        HOT3DTemporalChunkDataset,
        supports_interaction_proximity=True,
    ),
    "OakInk2": SourceBinding(
        PROJECT_PATH_MANAGER.oakink2.root,
        OakInk2FrameDataset,
        OakInk2TemporalChunkDataset,
        supports_interaction_proximity=True,
    ),
    "SHOW3D": SourceBinding(
        PROJECT_PATH_MANAGER.show3d.root,
        SHOW3DFrameDataset,
        SHOW3DTemporalChunkDataset,
        supports_interaction_proximity=True,
    ),
    "TACO": SourceBinding(
        PROJECT_PATH_MANAGER.taco.root,
        TACOFrameDataset,
        TACOTemporalChunkDataset,
        supports_interaction_proximity=True,
    ),
    "SynGraspXL": SourceBinding(
        PROJECT_PATH_MANAGER.syngraspxl.root,
        SynGraspXLFrameDataset,
        SynGraspXLTemporalChunkDataset,
        supports_interaction_proximity=True,
    ),
    "HRDexDB": SourceBinding(
        PROJECT_PATH_MANAGER.hrdexdb.root,
        HRDexDBFrameDataset,
        HRDexDBTemporalChunkDataset,
        supports_interaction_proximity=True,
    ),
    "Contact4D": SourceBinding(
        PROJECT_PATH_MANAGER.contact4d.root,
        Contact4DFrameDataset,
        Contact4DTemporalChunkDataset,
    ),
    "EgoEMG": SourceBinding(
        PROJECT_PATH_MANAGER.egoemg.root,
        EgoEMGFrameDataset,
        EgoEMGTemporalChunkDataset,
    ),
    "WildValidation": SourceBinding(
        PROJECT_PATH_MANAGER.wild_validation.root,
        WildValidationFrameDataset,
        WildValidationTemporalChunkDataset,
        wild_validation_only=True,
    ),
}


@dataclass(frozen=True)
class Branch:
    """One configured branch; ordinal is its position before training-budget transfers."""

    source: SourceBinding
    ordinal: int
    params: dict[str, Any]
    weight: float
    transfer_visits_to: str | None


def read_recipe(
    path: str | Path, mode: Literal["train", "test"]
) -> tuple[dict[str, Branch], bool]:
    """Read the ordered role-specific branch list without opening dataset artifacts."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    include_left = document["include_bimanual_left"]
    if not isinstance(include_left, bool):
        raise ValueError(f"{path}: include_bimanual_left must be a JSON boolean")
    branches: dict[str, Branch] = {}
    for ordinal, row in enumerate(document[mode]):
        name = row["name"]
        if name in branches:
            raise ValueError(f"{path}: repeated {mode} branch {name!r}")
        source = SOURCES[row["source"]]
        if mode == "train" and source.wild_validation_only:
            raise ValueError(
                f"{path}: {name!r} uses a wild-validation-only source in train"
            )
        weight = row["weight"] if mode == "train" else 0.0
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"{path}: invalid weight {weight!r} for {name!r}")
        branches[name] = Branch(
            source,
            ordinal,
            row.get("params", {}),
            weight,
            row.get("transfer_visits_to"),
        )
    return branches, include_left
