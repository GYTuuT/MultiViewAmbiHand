"""Load the CPU and CUDA MANO inference operators on first use."""

import os
import subprocess
import sys
from pathlib import Path
from threading import Lock

import torch

from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["load_backend"]

_LIBRARY_DIR = Path(__file__).resolve().parent
_LOAD_LOCK = Lock()
_LOADED: set[str] = set()


def load_backend(device_type: str) -> None:
    """Load the kernels for *device_type*, building a missing or unloadable library.

    The CPU library registers both operator schemas, so CUDA loads it first.
    """
    if device_type in _LOADED:
        return
    with _LOAD_LOCK:
        if device_type == "cuda":
            _load_library("cpu")
        _load_library(device_type)


def _load_library(device_type: str) -> None:
    if device_type in _LOADED:
        return
    library = _LIBRARY_DIR / f"mano_lbs_{device_type}.so"
    try:
        torch.ops.load_library(str(library))
    except OSError:
        env = os.environ.copy()
        env["PATH"] = os.pathsep.join(
            (str(Path(sys.executable).parent), env["PATH"])
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "common.kinematics.mano.native.build",
                device_type,
            ],
            cwd=PROJECT_PATH_MANAGER.repo_root,
            env=env,
            check=True,
        )
        torch.ops.load_library(str(library))
    _LOADED.add(device_type)
