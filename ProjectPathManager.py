"""Project-local path registry.

Centralised, lazily-initialised singleton that records every machine-specific
root directory used by the project.  Edit the field defaults below when the
repository is deployed to a machine with a different directory layout.

Relative paths are resolved relative to the *repository root* (the directory
that contains this file).  Absolute paths are left as-is.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "PROJECT_PATH_MANAGER",
    "DatasetPaths",
    "ProjectPathManager",
    "get_project_path_manager",
]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_THIS_FILE_DIR = Path(__file__).resolve().parent

# Fields that must be resolved to ``repo_root``-relative paths at init time.
_RESOLVABLE_FIELDS: tuple[str, ...] = (
    "data_root",
    "run_root",
    "cache_root",
    "benchmark_cache_root",
    "perframe_output_dir",
    "persequence_output_dir",
    "pretrained_backbone_root",
    "wilor_checkpoint_root",
    "sapiens2_checkpoint_root",
    "da3_checkpoint_root",
)


# ---------------------------------------------------------------------------
# DatasetPaths
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetPaths:
    """Per-dataset path bundle: dataset root + HDF5 input folders.

    Returned by :class:`ProjectPathManager` per-dataset properties such as
    ``dexycb``, ``ho3dv3``, ``arctic``, ``oakink``, ``oakink2``, ``contact4d``,
    ``hanco``, ``h2o3d``, ``taco``, ``egoemg``,
    ``interhand``, ``reinterhand``, ``hot3d``, ``show3d`` and ``syngraspxl``.
    Access the annotation landing folder via ``<dataset>.annotation_dir``
    and the dataset root via ``<dataset>.root``; per-frame prediction
    exports live under :attr:`ProjectPathManager.perframe_output_dir`.

    Attributes
    ----------
    root : Path
        Absolute, resolved dataset root directory.
    """

    root: Path

    @property
    def annotation_dir(self) -> Path:
        """``<root>/H5Annotation`` — GT / camera annotation HDF5."""
        return self.root / "H5Annotation"


# ---------------------------------------------------------------------------
# ProjectPathManager
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectPathManager:
    """Machine-specific path roots, resolved at construction time.

    Attributes
    ----------
    repo_root :
        Root directory of this repository.  Defaults to the directory that
        contains ``ProjectPathManager.py``.
    data_root :
        Parent directory of all dataset folders.
    run_root :
        Directory for training/evaluation run outputs.
    cache_root :
        Directory for cached intermediate artefacts.
    benchmark_cache_root :
        External directory that receives the ``MultiViewOpt`` benchmark
        prepare outputs, execution caches, and results, split by condition
        package name under the repository's active benchmark root.
    perframe_output_dir :
        External cache directory that receives every per-frame prediction
        export written by ``PerFrameMethods/``, one HDF5 file each.
    persequence_output_dir :
        External cache directory for sequence predictions, one HDF5 per dataset.
    pretrained_backbone_root :
        Directory that stores pre-trained backbone weights.
    dinov3_checkpoint_root :
        Directory that stores full Torch checkpoints of DINOv3 ViT.
    wilor_checkpoint_root :
        Directory that stores WiLoR checkpoints and auxiliary snapshot files.
    sapiens2_checkpoint_root :
        Directory that stores Sapiens2 checkpoints and auxiliary snapshot files.
    da3_checkpoint_root :
        Directory that stores Depth Anything 3 pretrained models.
    """

    # ── root directories ────────────────────────────────────────────────
    repo_root: Path = Path(".")
    data_root: Path = Path("/mnt/d/LinuxWorkData/Dataset")
    run_root: Path = Path("_rundir")
    cache_root: Path = Path("_cache")

    # ── external / absolute roots ───────────────────────────────────────
    benchmark_cache_root: Path = Path(
        "/mnt/d/LinuxWorkData/Caches_MultiViewAmbi/MultiViewOptAsset"
    )
    perframe_output_dir: Path = Path(
        "/mnt/d/LinuxWorkData/Caches_MultiViewAmbi/PerFrameOutputs"
    )
    persequence_output_dir: Path = Path(
        "/mnt/d/LinuxWorkData/Caches_MultiViewAmbi/PerSequenceOutputs"
    )
    pretrained_backbone_root: Path = Path("checkpoints/pretrained_backbone")
    wilor_checkpoint_root: Path = Path(
        "/mnt/d/LinuxWorkData/NetworkPretrained/WiLoR"
    )
    sapiens2_checkpoint_root: Path = Path(
        "/mnt/d/LinuxWorkData/NetworkPretrained/Sapiens2"
    )
    dinov3_checkpoint_root: Path = Path(
        "/mnt/d/LinuxWorkData/NetworkPretrained/ViT-DinoV3"
    )
    da3_checkpoint_root: Path = Path(
        "/mnt/d/LinuxWorkData/NetworkPretrained/DepthAnything3"
    )

    # ── post-init resolution ────────────────────────────────────────────

    def __post_init__(self) -> None:
        """Resolve *repo_root* first, then resolve every other field
        relative to it (unless the value is already absolute)."""
        repo_root = Path(self.repo_root).expanduser()
        if not repo_root.is_absolute():
            repo_root = _THIS_FILE_DIR / repo_root
        repo_root = repo_root.resolve()
        object.__setattr__(self, "repo_root", repo_root)

        for name in _RESOLVABLE_FIELDS:
            path = Path(getattr(self, name)).expanduser()
            if not path.is_absolute():
                path = repo_root / path
            path = path.resolve()
            object.__setattr__(self, name, path)

    # ── derived properties ──────────────────────────────────────────────

    @property
    def mano_model_dir(self) -> Path:
        """``<repo_root>/checkpoints/mano_models``"""
        return self.repo_root / "checkpoints" / "mano_models"

    @property
    def armano_model_dir(self) -> Path:
        """``<repo_root>/checkpoints/armano_models``"""
        return self.repo_root / "checkpoints" / "armano_models"

    @property
    def nimble_model_dir(self) -> Path:
        """``<repo_root>/checkpoints/nimble_models``"""
        return self.repo_root / "checkpoints" / "nimble_models"

    # ── per-dataset path bundles ───────────────────────────────────────
    # Each dataset exposes a :class:`DatasetPaths` bundle grouping the
    # dataset root with its HDF5 annotation landing folder.  Callers access
    # ``PATH_MNG.<dataset>.root`` / ``.annotation_dir``.

    @property
    def dexycb(self) -> DatasetPaths:
        """DexYCB paths rooted at ``<data_root>/DexYCB``."""
        return DatasetPaths(self.data_root / "DexYCB")

    @property
    def ho3dv3(self) -> DatasetPaths:
        """HO3Dv3 paths rooted at ``<data_root>/HO3Dv3``."""
        return DatasetPaths(self.data_root / "HO3Dv3")

    @property
    def arctic(self) -> DatasetPaths:
        """ARCTIC paths rooted at ``<data_root>/ARCTIC``."""
        return DatasetPaths(self.data_root / "ARCTIC")

    @property
    def oakink(self) -> DatasetPaths:
        """OakInk paths rooted at ``<data_root>/OakInk``."""
        return DatasetPaths(self.data_root / "OakInk")

    @property
    def oakink2(self) -> DatasetPaths:
        """OakInk2 paths rooted at ``<data_root>/OakInk2``."""
        return DatasetPaths(self.data_root / "OakInk2")

    @property
    def contact4d(self) -> DatasetPaths:
        """Contact4D Exo paths rooted at ``<data_root>/Contact4D``."""
        return DatasetPaths(self.data_root / "Contact4D")

    @property
    def egoemg(self) -> DatasetPaths:
        """Prepared EgoEMG paths rooted at ``<data_root>/EgoEMG``."""
        return DatasetPaths(self.data_root / "EgoEMG")

    @property
    def taco(self) -> DatasetPaths:
        """TACO five-view training subset rooted at ``<data_root>/TACO``."""
        return DatasetPaths(self.data_root / "TACO")

    @property
    def hrdexdb(self) -> DatasetPaths:
        """HRDexDB Human preparation and annotations under ``<data_root>/HRDexDB``."""
        return DatasetPaths(self.data_root / "HRDexDB")

    @property
    def wild_validation(self) -> DatasetPaths:
        """Independent wild validation clips, RGB, and offline pose labels."""
        return DatasetPaths(self.data_root / "WildValidation")

    @property
    def show3d(self) -> DatasetPaths:
        """Training-only 100-scene SHOW3D subset rooted at ``SHOW3D``."""
        return DatasetPaths(self.data_root / "SHOW3D")

    @property
    def hanco(self) -> DatasetPaths:
        """HanCo paths rooted at ``<data_root>/HanCo``."""
        return DatasetPaths(self.data_root / "HanCo")

    @property
    def syngraspxl(self) -> DatasetPaths:
        """Synthetic right-hand paths rooted at ``<data_root>/SynGraspXL``."""
        return DatasetPaths(self.data_root / "SynGraspXL")

    @property
    def h2o3d(self) -> DatasetPaths:
        """H2O3D paths rooted at ``<data_root>/H2O3D``."""
        return DatasetPaths(self.data_root / "H2O3D")

    @property
    def interhand(self) -> DatasetPaths:
        """InterHand2.6M paths rooted at its 5-fps source directory."""
        return DatasetPaths(self.data_root / "InterHand")

    @property
    def reinterhand(self) -> DatasetPaths:
        """ReInterHand paths rooted at ``<data_root>/ReInterHand``."""
        return DatasetPaths(self.data_root / "ReInterHand")

    @property
    def hot3d(self) -> DatasetPaths:
        """HOT3D paths rooted at ``<data_root>/HOT3D``."""
        return DatasetPaths(self.data_root / "HOT3D")


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

_PROJECT_PATH_MANAGER_SINGLETON: ProjectPathManager | None = None


def get_project_path_manager() -> ProjectPathManager:
    """Return the process-wide :class:`ProjectPathManager` singleton.

    The underlying ``ProjectPathManager`` instance is created on the **first**
    call; every subsequent call returns the same cached object.  This is
    safe to call from any thread after process start-up.
    """
    global _PROJECT_PATH_MANAGER_SINGLETON
    if _PROJECT_PATH_MANAGER_SINGLETON is None:
        _PROJECT_PATH_MANAGER_SINGLETON = ProjectPathManager()
    return _PROJECT_PATH_MANAGER_SINGLETON


# Module-level convenience alias – ``from ProjectPathManager import PROJECT_PATH_MANAGER``
# continues to work as before.
PROJECT_PATH_MANAGER = get_project_path_manager()
