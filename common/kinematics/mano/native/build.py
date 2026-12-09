"""Build the local MANO operator library for one device using the project environment."""

import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())

from pathlib import Path
from tempfile import TemporaryDirectory

from torch.utils.cpp_extension import load

from common.kinematics.mano.native import _LIBRARY_DIR


def build(device_type: str) -> None:
    """Compile the selected backend and publish its library after successful linking."""
    source = {"cpu": "cpu.cpp", "cuda": "cuda.cu"}[device_type]
    name = f"mano_lbs_{device_type}"
    with TemporaryDirectory(prefix=".build-", dir=_LIBRARY_DIR) as work:
        load(
            name=name,
            sources=[str(_LIBRARY_DIR / source)],
            build_directory=work,
            extra_cflags=["-O3", "-fopenmp", "-ffp-contract=off"],
            extra_cuda_cflags=["-O3"],
            is_python_module=False,
        )
        library = Path(work) / f"{name}.so"
        library.replace(_LIBRARY_DIR / library.name)


if __name__ == "__main__":
    build(sys.argv[1])
