"""Build the packed Contact4D GroundTruth from the selected Exo views."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, os.getcwd())

import numpy as np
from tqdm import tqdm

from common.utils.io.h5_store import AtomicH5Writer, write_h5_tree
from data.Contact4D.dataset_reader_h5 import (
    HAND_SIDES,
    PACKED_NAME,
    PENDING_CROP_FILENAME,
    fisheye_parameters,
    pack_camera,
    pack_hand,
)
from data.Contact4D.frame_ops import crop_calibration, hand_projection
from ProjectPathManager import PROJECT_PATH_MANAGER


@dataclass(frozen=True)
class H5AnnotationBuildConfig:
    """Choose the install, destination and complete sequences for a trial."""

    data_dir: Path = PROJECT_PATH_MANAGER.contact4d.root
    output_path: Path = PROJECT_PATH_MANAGER.contact4d.annotation_dir / PACKED_NAME
    sequences: tuple[str, ...] | None = None


def _camera_rows(root: Path, sequence: str, view: str, frame_ids: list[int]):
    path = root / sequence / "processed_data/camera_params" / view / "rgb.npz"
    with np.load(path) as data:
        source_ids = data["frame_ids"].tolist()
        source_rows = {frame_id: row for row, frame_id in enumerate(source_ids)}
        if len(source_rows) != len(source_ids) or source_rows.keys() != set(
            frame_ids
        ):
            raise ValueError(f"{path}: frame_ids must match distinct MANO frames")
        order = [source_rows[frame_id] for frame_id in frame_ids]
        intrinsics = data["intrinsics"][order]
        world_to_cam = data["world_to_camera"][order]
        cam_to_world = data["camera_to_world"][order]
        image_wh = np.array(
            [data["image_width"].item(), data["image_height"].item()]
        )
    if (
        intrinsics.shape != (len(order), 8)
        or not np.isfinite(intrinsics).all()
        or (intrinsics[:, :2] <= 0).any()
        or not np.allclose(world_to_cam @ cam_to_world, np.eye(4), atol=1e-5)
    ):
        raise ValueError(
            f"{path}: invalid fisheye calibration or inconsistent poses"
        )
    image_dir = root / sequence / "exo" / view / "images"
    actual = {path.name for path in image_dir.glob("*.jpg")}
    expected = {f"{frame_id:05d}.jpg" for frame_id in frame_ids}
    if actual != expected:
        raise ValueError(
            f"{image_dir}: JPEG frames must align with MANO and calibration. "
            f"Missing {sorted(expected - actual)[:5]}, extra {sorted(actual - expected)[:5]}"
        )
    return intrinsics, world_to_cam, cam_to_world, image_wh


def build_contact4d_ground_truth(
    data_dir: str | Path,
    output_path: str | Path,
    sequences: Sequence[str] | None = None,
) -> Path:
    """Build and atomically publish the packed ground-truth artifact.

    Parameters
    ----------
    data_dir : str or Path
        Contact4D root with the camera selection and selected Exo data.
    output_path : str or Path
        Destination HDF5. Its existing contents survive a failed build.
    sequences : sequence of str, optional
        Qualified session/sequence names for a temporary build. By default,
        use every sequence included in the camera selection manifest.

    Returns
    -------
    pathlib.Path
        Path to the published artifact.
    """
    root = Path(data_dir)
    output_path = Path(output_path)
    pending = root / PENDING_CROP_FILENAME
    if pending.exists():
        raise RuntimeError(f"Contact4D JPEG crop in progress: {pending}")
    crop_path = root / "exo_image_crops.json"
    if crop_path.is_file():
        from _rundir.Contact4D.exo_images import _image_crops as crop_tools
    else:
        crop_tools = None
    image_crops = None
    output_sizes = None
    selections = json.loads((root / "exo_camera_selection.json").read_text())[
        "session"
    ]
    manifest = {}
    for session, content in sorted(selections.items()):
        views = tuple(content["names"])
        if len(views) != 5 or len(set(views)) != 5:
            raise ValueError(
                f"{session}: expected five distinct selected Exo cameras"
            )
        for name in sorted(content["full"]):
            manifest[f"{session}/{name}"] = views
    sequence_names = (
        tuple(manifest) if sequences is None else tuple(sorted(set(sequences)))
    )
    sequence_views = [manifest[sequence] for sequence in sequence_names]
    if not sequence_names:
        raise ValueError("No Contact4D sequences selected")
    view_names = tuple(sorted({view for views in sequence_views for view in views}))
    view_indices = {view: idx for idx, view in enumerate(view_names)}
    sequence_view_indices = [
        [view_indices[view] for view in views] for views in sequence_views
    ]
    frame_names, frame_indexmap = [], []
    hand_crop_valid = []
    frame_image_sizes = []
    frame_image_crops = []
    frame_source_intrinsics = []
    image_size = None
    with AtomicH5Writer(output_path) as store:
        for seq_idx, sequence in enumerate(
            tqdm(sequence_names, desc="Contact4D sequences")
        ):
            mano_dir = root / sequence / "processed_data/mano"
            frame_ids = sorted(int(path.stem) for path in mano_dir.glob("*.npy"))
            if (
                not frame_ids
                or frame_ids[0] < 1
                or len(set(frame_ids)) != len(frame_ids)
            ):
                raise ValueError(
                    f"{mano_dir}: expected distinct positive source frame IDs"
                )
            views = sequence_views[seq_idx]
            cameras = [
                _camera_rows(root, sequence, view, frame_ids) for view in views
            ]
            for view, (_, _, _, image_wh) in zip(views, cameras, strict=True):
                if image_size is None:
                    image_size = image_wh
                    if crop_tools is not None:
                        image_crops = crop_tools.load_image_crops(
                            crop_path, (int(image_wh[0]), int(image_wh[1]))
                        )
                        output_sizes = crop_tools.load_output_sizes(
                            crop_path, image_crops
                        )
                if not np.array_equal(image_wh, image_size) or (image_wh <= 0).any():
                    raise ValueError(
                        f"{sequence}/{view}: inconsistent image size {image_wh}"
                    )
            session = sequence.split("/")[0]
            for frame_row, frame_id in enumerate(frame_ids):
                fit = np.load(
                    mano_dir / f"{frame_id:05d}.npy", allow_pickle=True
                ).item()
                for view, (intrinsics, world_to_cam, cam_to_world, image_wh) in zip(
                    views, cameras, strict=True
                ):
                    frame_name = f"{sequence}/exo/{view}/images/{frame_id:05d}.jpg"
                    frame_names.append(frame_name)
                    frame_indexmap.append((seq_idx, view_indices[view], frame_id))
                    parameters = intrinsics[frame_row]
                    intrinsics_K, distortion = fisheye_parameters(parameters)
                    installed_K, installed_wh = (
                        crop_calibration(intrinsics_K, image_crops[session][view])
                        if image_crops is not None
                        else (intrinsics_K, image_wh)
                    )
                    payload = {
                        "camera": pack_camera(parameters, cam_to_world[frame_row])
                    }
                    if (
                        crop_tools is not None
                        and output_sizes is not None
                        and image_crops is not None
                    ):
                        box = image_crops[session][view]
                        jpeg_K, jpeg_wh = crop_calibration(
                            intrinsics_K, box, output_sizes[session][view]
                        )
                        payload["camera"][:4] = crop_tools.intrinsics_parameters(
                            jpeg_K
                        )
                        frame_image_sizes.append(jpeg_wh)
                        frame_image_crops.append(box)
                        frame_source_intrinsics.append(
                            crop_tools.intrinsics_parameters(intrinsics_K)
                        )
                    rotation = world_to_cam[frame_row, :3, :3]
                    translation = world_to_cam[frame_row, :3, 3]
                    crop_valid = [False, False]
                    for side, column in HAND_SIDES.items():
                        hand = fit.get(side)
                        if hand is None:
                            continue
                        joints_cam = np.asarray(
                            hand["joints"] @ rotation.T + translation,
                            dtype=np.float32,
                        )
                        fit_rot_mats = hand["rot_mats"].copy()
                        fit_rot_mats[0] = rotation @ fit_rot_mats[0]
                        model_trans_cam = rotation @ hand["transl"] + translation
                        _, _, crop_valid[column] = hand_projection(
                            joints_cam, installed_K, distortion, installed_wh
                        )
                        payload[f"hand_{side}"] = pack_hand(
                            side == "right",
                            joints_cam,
                            fit_rot_mats,
                            hand["betas"],
                            model_trans_cam,
                        )
                    write_h5_tree(store, frame_name, payload)
                    hand_crop_valid.append(crop_valid)
        write_h5_tree(
            store,
            "metadata",
            {
                "frame_names": np.asarray(frame_names, dtype=object),
                "frame_indexmap": np.asarray(frame_indexmap, dtype=np.int64),
                "sequence_names": np.asarray(sequence_names, dtype=object),
                "view_names": np.asarray(view_names, dtype=object),
                "sequence_view_indices": np.asarray(
                    sequence_view_indices, dtype=np.int64
                ),
                "image_size": np.asarray(image_size, dtype=np.int64),
                "frame_hand_crop_valid": np.asarray(hand_crop_valid, dtype=np.bool_),
            },
        )
        if output_sizes is not None:
            write_h5_tree(
                store,
                "metadata",
                {
                    "frame_image_sizes_wh": np.asarray(
                        frame_image_sizes, dtype=np.int64
                    ),
                    "frame_image_crops_xyxy": np.asarray(
                        frame_image_crops, dtype=np.int64
                    ),
                    "frame_source_intrinsics": np.asarray(
                        frame_source_intrinsics, dtype=np.float32
                    ),
                },
            )
    return output_path


def main() -> None:
    """Build using the settings in ``H5AnnotationBuildConfig``."""
    config = H5AnnotationBuildConfig()
    print(
        build_contact4d_ground_truth(
            config.data_dir, config.output_path, config.sequences
        )
    )


if __name__ == "__main__":
    main()
