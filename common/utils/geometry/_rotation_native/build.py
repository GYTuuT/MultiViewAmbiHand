"""Build the CPU and CUDA libraries for rotation conversion inference."""

import os
import sys

sys.path.insert(0, os.getcwd())

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from torch.utils.cpp_extension import load

_SOURCE_DIR = Path(__file__).resolve().parent


def main() -> None:
    """Compile selected backends and atomically install each local shared library."""
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cpu-only", action="store_true")
    group.add_argument("--cuda-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=_SOURCE_DIR)
    args = parser.parse_args()
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for backend, source in (("cpu", "cpu.cpp"), ("cuda", "cuda.cu")):
        if (args.cpu_only and backend == "cuda") or (
            args.cuda_only and backend == "cpu"
        ):
            continue
        name = f"rotation_conversions_native_{backend}"
        with TemporaryDirectory(prefix=".build-", dir=directory) as work:
            load(
                name=name,
                sources=[str(_SOURCE_DIR / source)],
                # Disable automatic multiply-add fusion. CPU norm3 uses explicit
                # std::fma to match the reference rounding for contiguous components.
                # -fno-math-errno avoids errno handling around libm calls.
                extra_cflags=[
                    "-O3",
                    "-fopenmp",
                    "-ffp-contract=off",
                    "-fno-math-errno",
                ],
                extra_cuda_cflags=["-O3", "--fmad=false"],
                build_directory=work,
                with_cuda=backend == "cuda",
                is_python_module=False,
            )
            library = Path(work) / f"{name}.so"
            print(library.replace(directory / library.name))


if __name__ == "__main__":
    main()
