"""Build and install the native filtering shared libraries."""

import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import cast

from torch.utils.cpp_extension import load

_SOURCE_DIR = Path(__file__).resolve().parent
# The CPU library defines the schemas and the differentiable Composite
# implementations; the CUDA library only registers GPU kernels.
_CPU_SOURCES = (
    "tensor/one_euro.cpp",
    "tensor/gaussian.cpp",
    "tensor/kalman.cpp",
    "tensor/rotation.cpp",
)
_CUDA_SOURCES = ("fused/kernels.cu",)


def install(output_dir: Path, *, cpu: bool, cuda: bool) -> tuple[Path, ...]:
    """Build, load, and publish the selected libraries for this environment."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Stage under the output directory so Path.replace publishes each library
    # atomically on the same filesystem.
    with TemporaryDirectory(prefix=".build-", dir=output_dir) as work:
        staged = []
        if cpu:
            staged.append(
                _stage(
                    Path(work),
                    name="temporal_filtering_cpu",
                    sources=_CPU_SOURCES,
                    cuda=False,
                )
            )
        if cuda:
            staged.append(
                _stage(
                    Path(work),
                    name="temporal_filtering_cuda",
                    sources=_CUDA_SOURCES,
                    cuda=True,
                )
            )
        return tuple(
            library.replace(output_dir / library.name) for library in staged
        )


def _stage(
    directory: Path, *, name: str, sources: tuple[str, ...], cuda: bool
) -> Path:
    library = load(
        name=name,
        sources=[str(_SOURCE_DIR / source) for source in sources],
        # -O2 keeps host builds close to ATen; --fmad=false disables FMA
        # contraction so the CUDA path matches the reference numerics.
        extra_cflags=None if cuda else ["-O2"],
        extra_cuda_cflags=["-O3", "--fmad=false"] if cuda else None,
        extra_include_paths=[str(_SOURCE_DIR)],
        with_cuda=cuda,
        # Raw torch.ops library, not a Python extension.
        is_python_module=False,
    )
    destination = directory / f"{name}.so"
    copyfile(cast(str, library), destination)
    return destination


def main() -> None:
    """Install CPU and CUDA libraries, or either one on request."""
    parser = ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument(
        "--cpu-only", action="store_true", help="Build the CPU library only."
    )
    backend.add_argument(
        "--cuda-only", action="store_true", help="Build the CUDA library only."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_SOURCE_DIR,
        help="Directory for the compiled libraries.",
    )
    args = parser.parse_args()
    for library in install(
        args.output_dir.resolve(), cpu=not args.cuda_only, cuda=not args.cpu_only
    ):
        print(library)


if __name__ == "__main__":
    main()
