"""Read the two acquisition timestamp layouts used by rig recordings."""

import csv
from decimal import Decimal
from pathlib import Path
from typing import Any

__all__ = ["read_rig_frames", "recorded_time_us"]


def read_rig_frames(path: Path) -> list[dict[str, Any]]:
    """Preserve source columns and add integer times with their native meaning.

    Decimal millisecond timestamps have three fractional digits in camera-JPEG
    exports. Decimal conversion retains their microseconds without binary-float
    truncation. Exposure-start/end exports retain both original meanings.
    """
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, Any]] = list(reader)
    millisecond_clock = "timestamp_ms" in rows[0]
    for row in rows:
        if millisecond_clock:
            row["source_timestamp_us"] = int(Decimal(row["timestamp_ms"]) * 1000)
        else:
            row["source_start_us"] = int(row["start_us"])
            row["source_end_us"] = int(row["end_us"])
    return rows


def recorded_time_us(row: dict[str, Any]) -> int:
    """Select the recorded point timestamp or the actual exposure start."""
    return (
        row["source_timestamp_us"]
        if "source_timestamp_us" in row
        else row["source_start_us"]
    )
