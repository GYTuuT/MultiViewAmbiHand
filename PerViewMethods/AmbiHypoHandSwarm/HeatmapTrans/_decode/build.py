"""Build the optional CPU and CUDA heatmap decoder libraries."""

import os
import shutil
import sys

sys.path.insert(0, os.getcwd())

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from torch.utils.cpp_extension import load

_SOURCE_DIR = Path(__file__).resolve().parent


def install(output_dir: Path, *, cpu: bool, cuda: bool) -> None:
    """Build selected backends into *output_dir* for the current environment."""
    if not cpu and not cuda:
        raise ValueError("At least one backend must be selected")
    if shutil.which("ninja") is None:
        os.environ["PATH"] = os.pathsep.join(
            filter(None, (str(Path(sys.executable).parent), os.environ.get("PATH")))
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".build-", dir=output_dir) as work:
        libraries: list[Path] = []
        sources = tuple(
            item
            for enabled, item in (
                (cpu, ("cpu", "cpu.cpp")),
                (cuda, ("cuda", "cuda.cu")),
            )
            if enabled
        )
        for device, source in sources:
            build_dir = Path(work) / device
            build_dir.mkdir()
            library = load(
                name=f"heatmap_decode_{device}",
                sources=[str(_SOURCE_DIR / source)],
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "-lineinfo"],
                build_directory=str(build_dir),
                with_cuda=device == "cuda",
                is_python_module=False,
            )
            libraries.append(Path(cast(str, library)))

        for library in libraries:
            destination = output_dir / library.name
            library.replace(destination)
            print(destination)


def main() -> None:
    """Compile the requested backends and install them beside their sources."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu-only", action="store_true", help="Build only the C++ backend."
    )
    args = parser.parse_args()
    install(_SOURCE_DIR, cpu=True, cuda=not args.cpu_only)


if __name__ == "__main__":
    main()
