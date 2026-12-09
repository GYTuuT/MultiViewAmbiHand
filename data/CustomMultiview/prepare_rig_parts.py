"""Prepare decimated rig groups with source JPEG links and reversible frame IDs."""

import os
import sys

sys.path.insert(0, os.getcwd())

import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["prepare_part"]


def _write_selected_csv(
    source: Path, destination: Path, source_to_frame: dict[int, int]
) -> int:
    with source.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = cast(list[str], reader.fieldnames)
        rows = [
            {**row, "frame": str(source_to_frame[int(row["frame"])])}
            for row in reader
            if int(row["frame"]) in source_to_frame
        ]
    with destination.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def prepare_part(
    source: Path, destination: Path, start: int, stop: int, step: int
) -> dict:
    """Build one independently readable group on a contiguous processing grid.

    Source frame ``start + step * i`` becomes processing frame ``i``. Image
    paths and acquisition times retain their original meaning; camera-directory
    links reuse the parent group's JPEG bytes. This separates a decimated
    processing timeline from acquisition frame identity without changing IO.

    Parameters
    ----------
    source : Path
        Previously prepared rig group, including its quality exclusions.
    destination : Path
        New group under a candidate collection's rig_system_8_views/groups/.
        Candidate and published directories are expected at equal depth.
    start, stop : int
        Half-open original-frame interval, with start anchoring the sample phase.
    step : int
        Original frames per processing step; two converts nominal 60 to 30 FPS.

    Returns
    -------
    dict
        Counts and reversible source-frame mapping, also saved as preparation.json.

    Side Effects
    ------------
    Creates metadata and relative camera links in a new destination. Existing
    destinations raise FileExistsError; source metadata and images remain read only.
    Publication and source/reader comparison are separate from preparation.
    """
    group = json.loads((source / "group.json").read_text())
    source_to_frame = {frame: i for i, frame in enumerate(range(start, stop, step))}
    destination.mkdir(parents=True, exist_ok=False)
    image_count = _write_selected_csv(
        source / "index.csv", destination / "index.csv", source_to_frame
    )
    excluded_count = 0
    if (source / "unusable_images.csv").is_file():
        excluded_count = _write_selected_csv(
            source / "unusable_images.csv",
            destination / "unusable_images.csv",
            source_to_frame,
        )
    shutil.copyfile(source / "calib.json", destination / "calib.json")
    for camera in group["cameras"].values():
        directory = camera["source_name"]
        (destination / directory).symlink_to(
            os.path.relpath(source / directory, destination),
            target_is_directory=True,
        )
    group.update(
        name=destination.name,
        fps=group["fps"] / step,
        num_frames=len(source_to_frame),
        source_group=source.name,
        source_group_directory=str(source.absolute()),
        source_fps=group["fps"],
        source_frame_range=[start, stop],
        source_frame_step=step,
        frame_correspondence=(
            "shared processing frame i maps to original start + step * i; "
            "all cameras use the same sampling phase"
        ),
    )
    (destination / "group.json").write_text(
        json.dumps(group, ensure_ascii=False, indent=2) + "\n"
    )
    report = {
        "group": destination.name,
        "source_group_directory": str(source.absolute()),
        "source_frame_range": [start, stop],
        "source_frame_step": step,
        "num_frames": len(source_to_frame),
        "fps": group["fps"],
        "indexed_images": image_count,
        "excluded_images": excluded_count,
        "usable_images": image_count - excluded_count,
        "camera_directory_links": len(group["cameras"]),
    }
    (destination / "preparation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    return report


@dataclass
class RunConfig:
    """Choose the read-only fruit parent and candidate destination collection.

    Attributes
    ----------
    source : Path
        Complete prepared 60 FPS fruit group.
    candidate_groups : Path
        Candidate group parent; this entry creates fruit_p1 and fruit_p2 only.
    """

    source: Path = (
        PROJECT_PATH_MANAGER.data_root / "CustomData/rig_system_8_views/groups/fruit"
    )
    candidate_groups: Path = (
        PROJECT_PATH_MANAGER.data_root / "CustomData_build/rig_system_8_views/groups"
    )


def main(config: RunConfig) -> None:
    """Prepare the banana and apple candidates without publishing either group."""
    for name, start, stop in (("fruit_p1", 601, 4801), ("fruit_p2", 4801, 12351)):
        report = prepare_part(
            config.source, config.candidate_groups / name, start, stop, 2
        )
        print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(RunConfig())
