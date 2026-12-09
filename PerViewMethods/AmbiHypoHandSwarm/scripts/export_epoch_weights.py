"""Replace a run's exported weights with one epoch checkpoint's EMA state.

The runner rewrites ``model_weights.pt`` at every save, so a run only publishes
its latest epoch. This entry republishes an earlier epoch from its checkpoint
and leaves checkpoints, logs and metrics untouched.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.getcwd())

import torch


@dataclass(frozen=True, slots=True)
class ExportConfig:
    """Locate one run and the completed epoch to publish from it.

    Parameters
    ----------
    run_directory : Path | None, default=None
        Directory holding ``checkpoints/`` and ``model_weights.pt``. Must be
        set explicitly; this entry does not search the run root.
    epoch_number : int, default=10
        Completed epoch number to export. The number names
        ``checkpoints/after_epoch_XXXX.pt`` and matches the ``epoch_number``
        field in ``metrics.jsonl``.
    """

    run_directory: Path | None = None
    epoch_number: int = 10


def main() -> None:
    """Write the chosen epoch's EMA weights as the run's ``model_weights.pt``.

    Side Effects
    -------------
    Replaces ``model_weights.pt`` in the selected run directory through a
    temporary file in the same directory.

    Notes
    -----
    Expects a checkpoint from a run with EMA enabled, where the runner exports
    the averaged network. With EMA disabled the field is ``None`` and this
    entry is not supported.
    """
    config = ExportConfig()
    if config.run_directory is None:
        raise ValueError(
            "Set ExportConfig.run_directory to the run directory holding "
            "checkpoints/after_epoch_XXXX.pt."
        )
    run = config.run_directory
    checkpoint = torch.load(
        run / "checkpoints" / f"after_epoch_{config.epoch_number:04d}.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    ema_state = checkpoint["ema_model_state"]
    # The checkpoint keeps the whole averaging wrapper, whose parameters sit
    # under ``module.`` beside an update count that is not part of the network.
    exported = {
        name.removeprefix("module."): value
        for name, value in ema_state.items()
        if name != "n_averaged"
    }
    output = run / "model_weights.pt"
    with TemporaryDirectory(dir=run) as directory:
        temporary = Path(directory) / output.name
        torch.save(exported, temporary)
        temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
