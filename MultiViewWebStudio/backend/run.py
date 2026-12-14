"""Frozen sampled pixels, camera clocks and published stage paths for one run."""

import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ProjectPathManager import PROJECT_PATH_MANAGER

from .artifacts import write_json
from .capture.calibration import Camera

__all__ = ["Capture", "STUDIO_RUN_ROOT"]

STUDIO_RUN_ROOT = PROJECT_PATH_MANAGER.run_root / "MultiViewWebStudio"


@dataclass
class Capture:
    """A folder with frozen images, sample metadata and atomically published stages."""

    folder: Path
    manifest: dict[str, Any]
    outputs: dict[str, Path] = field(default_factory=dict)

    @classmethod
    def open(cls, folder: Path) -> "Capture":
        """Read the real run that was previously extracted into folder."""
        capture = cls(folder, json.loads((folder / "samples.json").read_text()))
        capture.refresh()
        return capture

    def refresh(self) -> None:
        """Reload published stage paths while retaining one coherent snapshot."""
        mapping = json.loads((self.folder / "outputs.json").read_text())
        self.outputs = {name: self.folder / entry for name, entry in mapping.items()}

    def record(self, outputs: dict[str, Path] | None = None) -> None:
        """Publish the stage snapshot and then expose it to local readers."""
        if outputs is None:
            outputs = self.outputs
        write_json(
            self.folder / "outputs.json",
            {
                stage: str(
                    path.relative_to(self.folder)
                    if path.is_relative_to(self.folder)
                    else path.resolve()
                )
                for stage, path in outputs.items()
            },
        )
        self.outputs = outputs

    @property
    def names(self) -> list[str]:
        return [source["camera"] for source in self.manifest["sources"]]

    @property
    def cameras(self) -> list[Camera] | None:
        return self.manifest["calibration"]

    @property
    def image_sizes_hw(self) -> list[list[int]]:
        """Return the extents consumed by inference, in camera order."""
        records = self.cameras
        if records is None:
            return [source["size"][::-1] for source in self.manifest["sources"]]
        return [camera["size"][::-1] for camera in records]

    @property
    def calibrated(self) -> bool:
        return self.cameras is not None

    @property
    def is_demo(self) -> bool:
        return self.manifest.get("is_demo", False)

    @property
    def range_s(self) -> tuple[Fraction, Fraction]:
        start, end = self.manifest["range_s"]
        return Fraction(start), Fraction(end)

    @property
    def rate(self) -> Fraction:
        return Fraction(self.manifest["fps"])

    @property
    def samples(self) -> list[dict[str, Any]]:
        return self.manifest["samples"]

    @property
    def sampled_paths(self) -> list[Path]:
        return [
            self.folder / f"camera-{v}/sampled.mp4" for v in range(len(self.names))
        ]

    @property
    def seconds(self) -> np.ndarray:
        """Shared sampling times in seconds used for fitting and temporal selection."""
        return np.array(
            [r["capture_time_s"] for r in self.samples], dtype=np.float64
        )

    @property
    def camera_seconds(self) -> np.ndarray:
        """Selected video timestamps in seconds, in sample by camera order."""
        return np.array(
            [r["capture_camera_times_s"] for r in self.samples], dtype=np.float64
        )

    @property
    def matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ordered K and camera-to-reference matrices (translation in metres)."""
        if self.cameras is None:
            raise ValueError("请先关联标定并完成抽帧与矫正")
        return (
            np.asarray([c["K"] for c in self.cameras]),
            np.asarray([c["camera_to_reference"] for c in self.cameras]),
        )

    def image(self, row: int, view: int) -> np.ndarray:
        """Read sampled BGR in the same pixels as the frozen calibration."""
        path = self.folder / f"camera-{view}/{row}.png"
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"无法读取抽帧图像 {path}")
        return image
