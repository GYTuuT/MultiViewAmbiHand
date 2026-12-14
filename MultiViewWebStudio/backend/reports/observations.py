"""Read one observation per sampled row from a frozen stage output."""

import json
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np

from common.utils.io.h5_store import H5ReadOnlyStore, open_h5_readonly

from ..artifacts import HAND_NAMES, STAGE_FILES

__all__ = ["observation_reader", "observe"]


@contextmanager
def observation_reader(
    folder: Path, stage: str, num_views: int, *, demo: bool = False
) -> Iterator[Callable[[int], dict]]:
    """Keep one stage H5 open across a report, or read the demo's per-row JSON."""
    if demo:
        yield lambda row: json.loads((folder / f"{row}.json").read_text())
    else:
        with open_h5_readonly(folder / STAGE_FILES[stage]) as store:
            yield partial(_read_row, store, stage, num_views)


def observe(
    folder: Path, stage: str, row: int, num_views: int, *, demo: bool = False
) -> dict:
    with observation_reader(folder, stage, num_views, demo=demo) as read:
        return read(row)


def _read_row(store: H5ReadOnlyStore, stage: str, num_views: int, row: int) -> dict:
    if stage == "detection":
        offsets = store.read(
            "raw/offsets", slice(row * num_views, (row + 1) * num_views + 1)
        )
        slots = {
            name: store.read(f"slots/{name}", row, asstr=name == "bbox_source")
            for name in (
                "bbox_source",
                "bbox_xyxy",
                "raw_bbox_xyxy",
                "bbox_confidence",
                "valid",
                "detection_index",
            )
        }
        views, raw = [], []
        for view, (start, stop) in enumerate(
            zip(offsets[:-1], offsets[1:], strict=True)
        ):
            fields = [
                store.read(f"raw/{name}", slice(start, stop))
                for name in (
                    "boxes_xyxy",
                    "keypoints_xy",
                    "keypoint_scores",
                    "class_ids",
                )
            ]
            raw.append(list(zip(*fields, strict=True)))
            hands = {}
            for side, name in enumerate(HAND_NAMES):
                source = slots["bbox_source"][view, side]
                valid = slots["valid"][view, side]
                observed = slots["detection_index"][view, side] >= 0
                hands[name] = {
                    "source": "measured"
                    if observed
                    else "filled"
                    if valid
                    else "missing",
                    "box": np.rint(slots["bbox_xyxy"][view, side])
                    .astype(int)
                    .tolist()
                    if valid
                    else None,
                    "raw_box": np.rint(slots["raw_bbox_xyxy"][view, side])
                    .astype(int)
                    .tolist()
                    if observed
                    else None,
                    "score": float(slots["bbox_confidence"][view, side])
                    if observed
                    else None,
                    "box_status": source,
                }
            views.append(hands)
        return {"views": views, "raw": raw}

    if stage in ("pose", "heatmap"):
        fields = (
            ("image_to_crop", "sample0_joints_crop_px", "pair_valid")
            if stage == "pose"
            else ("image_to_crop", "heatmap_u8", "joint_crop_px", "confidence")
        )
        data = {name: store.read(name, row) for name in fields}
        valid = store.read("valid", row)
        return {
            "views": [
                {
                    name: {key: data[key][view, side] for key in fields}
                    if valid[view, side]
                    else None
                    for side, name in enumerate(HAND_NAMES)
                }
                for view in range(num_views)
            ]
        }

    def selected_hand(name: str) -> dict:

        def read(field: str):
            return store.read(f"{name}/{field}", row)

        valid = bool(read("valid"))
        quality = float(read("root_observation_quality"))
        return {
            "xyz_m": read("joints_reference_m").tolist() if valid else None,
            "pose_wxyz": read("mano_pose_reference") if valid else None,
            "betas": read("mano_betas") if valid else None,
            "root_reference_m": read("root_reference_m") if valid else None,
            "projections_px": read("projected_joints_px") if valid else None,
            "views": np.flatnonzero(read("observation_valid")).tolist(),
            "root_error_px": 8 * math.sqrt(max(0, 1 / quality - 1))
            if quality > 0
            else None,
            "candidate": int(read("anchor_index")),
            "source": (
                "observed"
                if bool(read("root_observed")) and bool(read("candidate_available"))
                else "temporal_estimate"
            )
            if valid
            else "unavailable",
        }

    return {"hands": {name: selected_hand(name) for name in HAND_NAMES}}
