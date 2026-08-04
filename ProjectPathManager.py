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
    "cache_root",
    "pretrained_backbone_root",
)


# ---------------------------------------------------------------------------
# DatasetPaths
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetPaths:
    """Per-dataset path bundle: dataset root + HDF5 input folders.

    Returned by :class:`ProjectPathManager` per-dataset properties such as
    ``dexycb``, ``ho3dv3``, ``arctic`` and ``oakink``.  Access landing folders via
    ``<dataset>.annotation_dir`` and ``<dataset>.prediction_dir``; access the
    dataset root via ``<dataset>.root``.

    The landing folders are ``H5Annotation`` (GT/camera annotations) and
    ``H5PredCollection`` (per-frame predictions).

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

    @property
    def prediction_dir(self) -> Path:
        """``<root>/H5PredCollection`` — per-frame prediction HDF5."""
        return self.root / "H5PredCollection"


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
    cache_root :
        Directory for cached intermediate artefacts.
    pretrained_backbone_root :
        Directory that stores pre-trained backbone weights.
    dinov3_checkpoint_root :
        Directory that stores full Torch checkpoints of DINOv3 ViT.
    """

    # ── root directories ────────────────────────────────────────────────
    repo_root: Path = Path(".")
    data_root: Path = Path("/home/gyting/WorkData/Dataset")
    cache_root: Path = Path("_cache")

    # ── external / absolute roots ───────────────────────────────────────
    pretrained_backbone_root: Path = Path(
        "checkpoints/pretrained_backbone"
    )
    dinov3_checkpoint_root: Path = Path(
        "/home/gyting/WorkData/NetworkPretrained/ViT-DinoV3"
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

    # ── per-dataset path bundles ───────────────────────────────────────
    # Each dataset exposes a :class:`DatasetPaths` bundle grouping the
    # dataset root with its HDF5 input folders.  Callers access
    # ``PATH_MNG.<dataset>.root`` / ``.annotation_dir`` / ``.prediction_dir``.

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
