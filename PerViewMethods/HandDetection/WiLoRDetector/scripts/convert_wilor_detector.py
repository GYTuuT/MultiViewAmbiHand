"""Convert the trusted original WiLoR checkpoint to a tensor-only state dictionary."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, os.getcwd())

from PerViewMethods.HandDetection.WiLoRDetector import DEFAULT_WILOR_CHECKPOINT_PATH
from ProjectPathManager import PROJECT_PATH_MANAGER


def convert_detector_weights(source_path: Path, output_path: Path) -> None:
    """Extract the detector state without changing parameter keys or dtypes.

    Parameters
    ----------
    source_path : pathlib.Path
        Trusted WiLoR ``detector.pt``. Its serialized model requires that
        Ultralytics be installed in the conversion environment.
    output_path : pathlib.Path
        Destination for the locally generated, tensor-only checkpoint. The
        completed file replaces any existing destination atomically.
    """
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
    detector = checkpoint["ema"] or checkpoint["model"]
    state_dict = dict(detector.state_dict())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as temporary_dir:
        temporary_path = Path(temporary_dir) / output_path.name
        torch.save(state_dict, temporary_path)
        temporary_path.replace(output_path)


if __name__ == "__main__":
    convert_detector_weights(
        PROJECT_PATH_MANAGER.wilor_checkpoint_root / "detector.pt",
        DEFAULT_WILOR_CHECKPOINT_PATH,
    )
    print(DEFAULT_WILOR_CHECKPOINT_PATH)
