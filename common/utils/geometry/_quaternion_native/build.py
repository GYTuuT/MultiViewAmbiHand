"""Build and install shared libraries for the native quaternion operators."""

import os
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
            name = f"quaternion_ops_native_{device}"
            build_dir = Path(work) / device
            build_dir.mkdir()
            library = load(
                name=name,
                sources=[str(_SOURCE_DIR / source)],
                extra_cflags=["-O3", "-ffp-contract=off", "-fno-math-errno"],
                extra_cuda_cflags=["-O3", "--fmad=false"],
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
    """Compile the requested backends and install them beside their sources by default."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu-only", action="store_true", help="Build the CPU library only."
    )
    parser.add_argument(
        "--cuda-only", action="store_true", help="Build the CUDA library only."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_SOURCE_DIR,
        help="Directory for the compiled libraries.",
    )
    args = parser.parse_args()
    if args.cpu_only and args.cuda_only:
        parser.error("--cpu-only and --cuda-only cannot be combined")
    install(
        args.output_dir.resolve(), cpu=not args.cuda_only, cuda=not args.cpu_only
    )


if __name__ == "__main__":
    main()
