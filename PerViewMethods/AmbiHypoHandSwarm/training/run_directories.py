"""Name and locate Swarm runs inside the per-backbone run directory.

Every stage trained with one backbone writes its runs side by side under one
``AmbiHypoHandSwarm-<Backbone>`` directory. A run is therefore identified by
its stage and launch time, not by its position in a tree of stages.
"""

from datetime import datetime
from pathlib import Path

from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["backbone_run_root", "create_run_directory", "select_export_run"]


def _pascal_case(name: str) -> str:
    """Join the underscore-separated parts of ``name`` in PascalCase."""
    return "".join(part.capitalize() for part in name.split("_"))


def backbone_run_root(backbone: str) -> Path:
    """Return the run directory shared by every stage trained with ``backbone``.

    The directory sits beside the other methods under the project run root and
    carries the backbone as a PascalCase suffix, for example
    ``PerViewMethods/AmbiHypoHandSwarm-VitBase`` for ``vit_base``. All stages
    of one backbone live there together, so the source of a stage's initial
    weights is recorded in its run configuration instead of its location.
    """
    suffix = _pascal_case(backbone)
    return (
        PROJECT_PATH_MANAGER.run_root
        / "PerViewMethods"
        / f"AmbiHypoHandSwarm-{suffix}"
    )


def create_run_directory(run_root: Path, name: str) -> Path:
    """Reserve a new ``<Name>-<time>`` run directory under ``run_root``.

    ``name`` is a snake_case identifier such as a training stage, and the
    directory uses its PascalCase form: ``pose_stage1`` gives
    ``PoseStage1-261126144534``. The time is the local launch time to the
    second. Launching the same ``name`` again within that second appends
    ``-2``, ``-3`` and so on, so two launches never share a directory.
    """
    stage_name = _pascal_case(name)
    timestamp = datetime.now().strftime("%y%m%d%H%M%S")
    directory = run_root / f"{stage_name}-{timestamp}"
    number = 1
    while True:
        try:
            directory.mkdir(parents=True, exist_ok=False)
            return directory
        except FileExistsError:
            number += 1
            directory = run_root / f"{stage_name}-{timestamp}-{number}"


def select_export_run(
    run_root: Path, stage: str, run_name: str | None = None
) -> Path:
    """Return the run of ``stage`` under ``run_root`` that exports its weights.

    Only directories named ``<Stage>-<time>`` count, with ``<Stage>`` the
    PascalCase form of ``stage``, so a run of another stage is never selected.
    An export is a ``model_weights.pt`` directly inside such a directory.

    Parameters
    ----------
    run_root : Path
        Run directory shared by the runs of one backbone.
    stage : str
        Training stage identifier, such as ``"pose_stage1"``.
    run_name : str | None, default=None
        Name of one run directory. Without it, ``stage`` must have exactly one
        export.

    Raises
    ------
    FileNotFoundError
        If no run matches.
    ValueError
        If ``run_name`` is omitted and more than one run matches.
    """
    stage_name = _pascal_case(stage)
    runs = sorted(
        weights.parent
        for weights in run_root.glob(f"{stage_name}-[0-9]*/model_weights.pt")
        if weights.is_file()
        and (run_name is None or weights.parent.name == run_name)
    )
    if not runs:
        raise FileNotFoundError(
            f"No export matching {run_name or stage_name!r} in {run_root}"
        )
    if len(runs) > 1:
        raise ValueError(
            f"Select one run in {run_root}: {', '.join(run.name for run in runs)}"
        )
    return runs[0]
