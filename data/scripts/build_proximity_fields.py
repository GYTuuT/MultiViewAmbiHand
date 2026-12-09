"""Generate and audit small proximity fields from the installed GroundTruth."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.getcwd())

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from common.kinematics.mano.layers import RotVectorManolayer
from common.utils.io.h5_store import atomic_replace_h5, write_h5_tree
from data._base.index import group_multiview_cells
from data.Arctic import (
    ArcticDatasetIndex,
    ArcticGroundTruthReader,
    ArcticHandGroundTruth,
    open_arctic_ground_truth_reader,
    transform_articulated_object_vertices,
)
from data.DexYCB import (
    DexycbDatasetIndex,
    DexycbGroundTruthReader,
    open_dexycb_ground_truth_reader,
)
from data.DexYCB.dataset_reader_h5 import (
    DexycbHandGroundTruth,
    DexycbObjectGroundTruth,
)
from data.ReInterHand import (
    ReInterHandDatasetIndex,
    ReInterHandGroundTruthReader,
    ReInterHandHandGroundTruth,
    open_reinterhand_ground_truth_reader,
)
from data.scripts.build_proximity_field.proximity_field import (
    ProximityField,
    TriangleSurface,
    combine_surface_fields,
    decode_mano_mesh,
)
from ProjectPathManager import PROJECT_PATH_MANAGER

_MANO_VERTEX_COUNT = 778
_DISTANCE_LIMIT_M = 0.25
_Index = ArcticDatasetIndex | DexycbDatasetIndex | ReInterHandDatasetIndex
_Reader = (
    ArcticGroundTruthReader | DexycbGroundTruthReader | ReInterHandGroundTruthReader
)
_Hand = ArcticHandGroundTruth | DexycbHandGroundTruth | ReInterHandHandGroundTruth


@dataclass(frozen=True)
class PilotConfig:
    """Output and sampling limits for the three installed pilot datasets."""

    output_dir: Path = PROJECT_PATH_MANAGER.cache_root / "proximity_field" / "pilot"
    frames_per_sequence: int = 32
    views_per_frame: int = 3
    threads: int = 2


@dataclass(frozen=True)
class HandProximityRow:
    """Two independent fields for an original H5 image key and MANO slot."""

    frame_name: str
    hand_slot: str
    hand_object: ProximityField | None
    hand_hand: ProximityField | None


def _sample_groups(
    index: _Index, sequences: Sequence[str], frame_limit: int, view_limit: int
) -> list[list[int]]:
    """Sample physical frames and evenly spaced views, returning global rows."""
    groups = []
    for sequence in sequences:
        seq_idx = index.sequence_names.index(sequence)
        samples = np.flatnonzero(index.frame_indexmap[:, 0] == seq_idx)
        cells = group_multiview_cells(index.frame_indexmap[samples], sequence)
        ordered = [cells[key] for key in sorted(cells)]
        frame_positions = np.linspace(
            0, len(ordered) - 1, min(len(ordered), frame_limit), dtype=int
        )
        for frame_pos in frame_positions:
            views = [sample for _, sample in sorted(ordered[frame_pos].items())]
            view_positions = np.linspace(
                0, len(views) - 1, min(len(views), view_limit), dtype=int
            )
            groups.append(
                [
                    index.annotation_index(int(samples[views[i]]))
                    for i in view_positions
                ]
            )
    return groups


def _mano_mesh(
    hand: _Hand, layers: dict[str, RotVectorManolayer]
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    side = "right" if hand["is_right"] else "left"
    return decode_mano_mesh(
        layers[side], hand["mano_pose"], hand["mano_shape"], hand["mano_trans"]
    )


def _dexycb_object_field(
    reader: DexycbGroundTruthReader,
    obj: DexycbObjectGroundTruth,
    hand_vertices_camera_m: NDArray[np.float32],
    cached_surfaces: dict[int, TriangleSurface],
    threads: int,
    unavailable: Counter[str],
) -> ProximityField | None:
    if not len(obj["ycb_ids"]) or not np.isfinite(obj["transforms"]).all():
        unavailable["missing object pose"] += 1
        return None
    fields = []
    for object_id, object_to_camera in zip(
        obj["ycb_ids"].tolist(), obj["transforms"], strict=True
    ):
        if object_id not in cached_surfaces:
            prefix = f"metadata/ycb_models/{object_id}"
            if prefix not in reader.h5_handle:
                unavailable["missing object mesh"] += 1
                return None
            cached_surfaces[object_id] = TriangleSurface(
                np.asarray(
                    reader.h5_handle.read(f"{prefix}/verts"), dtype=np.float32
                ),
                np.asarray(reader.h5_handle.read(f"{prefix}/faces"), dtype=np.int32),
                threads=threads,
            )
        rotation = object_to_camera[:3, :3]
        translation_m = object_to_camera[:3, 3]
        hand_vertices_object_m = (hand_vertices_camera_m - translation_m) @ rotation
        fields.append(cached_surfaces[object_id].query(hand_vertices_object_m))
    return combine_surface_fields(fields)


def _paired_rows(
    frame_name: str,
    hands: dict[str, _Hand],
    layers: dict[str, RotVectorManolayer],
    object_surface: TriangleSurface | None,
    threads: int,
) -> list[HandProximityRow]:
    hand_meshes = {slot: _mano_mesh(hand, layers) for slot, hand in hands.items()}
    rows = []
    for slot, (vertices_camera_m, _) in hand_meshes.items():
        other_slot = "hand_right" if slot == "hand_left" else "hand_left"
        hand_hand = None
        if other_slot in hand_meshes:
            other_vertices_camera_m, other_faces = hand_meshes[other_slot]
            hand_hand = TriangleSurface(
                other_vertices_camera_m, other_faces, threads=threads
            ).query(vertices_camera_m)
        hand_object = (
            object_surface.query(vertices_camera_m)
            if object_surface is not None
            else None
        )
        rows.append(HandProximityRow(frame_name, slot, hand_object, hand_hand))
    return rows


def _read_frame_rows(
    reader: _Reader,
    annotation_idx: int,
    layers: dict[str, RotVectorManolayer],
    cached_surfaces: dict[int, TriangleSurface],
    threads: int,
    unavailable: Counter[str],
) -> list[HandProximityRow]:
    frame_name = reader.frame_name(annotation_idx)
    if isinstance(reader, DexycbGroundTruthReader):
        truth = reader.read_ground_truth(annotation_idx)
        hand_vertices_camera_m, _ = _mano_mesh(truth["hand"], layers)
        hand_object = _dexycb_object_field(
            reader,
            truth["obj"],
            hand_vertices_camera_m,
            cached_surfaces,
            threads,
            unavailable,
        )
        return [HandProximityRow(frame_name, "hand", hand_object, None)]

    hands: dict[str, _Hand] = {}
    if isinstance(reader, ReInterHandGroundTruthReader):
        truth = reader.read_ground_truth(annotation_idx)
        hands.update(hand_left=truth["hand_left"], hand_right=truth["hand_right"])
        return _paired_rows(frame_name, hands, layers, None, threads)

    truth = reader.read_ground_truth(annotation_idx)
    if reader.read_hand_validity(annotation_idx, "left"):
        hands["hand_left"] = truth["hand_left"]
    if reader.read_hand_validity(annotation_idx, "right"):
        hands["hand_right"] = truth["hand_right"]
    unavailable["ineligible source hand"] += 2 - len(hands)
    if not hands:
        return []

    obj = truth["obj"]
    object_id = obj["object_id"]
    object_surface = None
    if not np.isfinite(obj["transforms"]).all():
        unavailable["missing object pose"] += 1
    elif f"metadata/object_models/{object_id}" not in reader.h5_handle:
        unavailable["missing object mesh"] += 1
    else:
        model = reader.read_object_model(object_id)
        vertices_camera_m = transform_articulated_object_vertices(
            model["verts"], model["is_top"], obj["transforms"]
        )
        # Mixed-part triangles remain part of the posed surface.
        object_surface = TriangleSurface(
            vertices_camera_m, model["faces"], threads=threads
        )
    return _paired_rows(frame_name, hands, layers, object_surface, threads)


def _packed_field(fields: Sequence[ProximityField | None]) -> dict[str, np.ndarray]:
    distances_m = np.full(
        (len(fields), _MANO_VERTEX_COUNT), np.nan, dtype=np.float16
    )
    valid = np.zeros(len(fields), dtype=bool)
    sign_complete = np.zeros(len(fields), dtype=bool)
    for row_index, field in enumerate(fields):
        if field is not None:
            distances_m[row_index] = np.clip(
                field.distance_m, -_DISTANCE_LIMIT_M, _DISTANCE_LIMIT_M
            )
            valid[row_index] = True
            sign_complete[row_index] = field.sign_complete
    return {
        "distance_m": distances_m,
        "valid": valid,
        "sign_complete": sign_complete,
    }


def write_proximity_fields(path: Path, rows: Sequence[HandProximityRow]) -> None:
    """Atomically write the independently masked fields in original MANO order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_replace_h5(path) as store:
        write_h5_tree(
            store,
            "/",
            {
                "frame_name": np.asarray(
                    [row.frame_name for row in rows], dtype=np.str_
                ),
                "hand_slot": np.asarray(
                    [row.hand_slot for row in rows], dtype=np.str_
                ),
                "hand_object": _packed_field([row.hand_object for row in rows]),
                "hand_hand": _packed_field([row.hand_hand for row in rows]),
            },
        )


def _run_pilot(
    reader: _Reader,
    index: _Index,
    sequences: Sequence[str],
    frame_limit: int,
    view_limit: int,
    threads: int,
    path: Path,
) -> None:
    groups = _sample_groups(index, sequences, frame_limit, view_limit)
    layers = {
        side: RotVectorManolayer(
            str(PROJECT_PATH_MANAGER.mano_model_dir),
            side,
            fix_left_shapedirs=isinstance(reader, ReInterHandGroundTruthReader),
        ).eval()
        for side in ("left", "right")
    }
    unavailable: Counter[str] = Counter()
    cached_surfaces: dict[int, TriangleSurface] = {}
    rows = []
    with torch.inference_mode():
        for group in groups:
            for annotation_idx in group:
                rows.extend(
                    _read_frame_rows(
                        reader,
                        annotation_idx,
                        layers,
                        cached_surfaces,
                        threads,
                        unavailable,
                    )
                )
    write_proximity_fields(path, rows)
    print(
        f"{path}: {len(groups)} physical frames, {sum(map(len, groups))} views, "
        f"{len(rows)} source hands, missing inputs: {dict(+unavailable)}",
        flush=True,
    )


def main() -> None:
    """Run the three configured pilots using the local CPU and MANO assets."""
    config = PilotConfig()
    torch.set_num_threads(config.threads)
    reinter_capture = "m--20210701--1058--0000000--pilot--relightablehandsy--participant0--two-hands"
    sources = (
        (
            "DexYCB",
            PROJECT_PATH_MANAGER.dexycb,
            DexycbDatasetIndex.all,
            open_dexycb_ground_truth_reader,
            (
                "20200709-subject-01/20200709_141754",
                "20200709-subject-01/20200709_142321",
            ),
        ),
        (
            "Arctic",
            PROJECT_PATH_MANAGER.arctic,
            ArcticDatasetIndex.all,
            open_arctic_ground_truth_reader,
            ("s01/laptop_use_01", "s01/scissors_use_01"),
        ),
        (
            "ReInterHand",
            PROJECT_PATH_MANAGER.reinterhand,
            ReInterHandDatasetIndex.all,
            open_reinterhand_ground_truth_reader,
            (
                f"{reinter_capture}/T0001_right_clasp_left",
                f"{reinter_capture}/T0012_interlocked_finger_spread",
            ),
        ),
    )
    for name, paths, open_index, open_reader, sequences in sources:
        annotation_path = paths.annotation_dir / f"{name}_GroundTruth_packed.h5"
        index = open_index(annotation_path)
        reader = open_reader(annotation_path, paths.root)
        try:
            _run_pilot(
                reader,
                index,
                sequences,
                config.frames_per_sequence,
                config.views_per_frame,
                config.threads,
                config.output_dir / f"{name}_ProximityField.h5",
            )
        finally:
            reader.close_h5_handle()


if __name__ == "__main__":
    main()
