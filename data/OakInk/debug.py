"""OakInk frame-level dataset validation and ground-truth packaging.

End-to-end checks for ``OakInkFrameDataset``: raw IO fidelity, augmentation
consistency, and MANO reconstruction error reporting. Also provides a helper to
dump the full ground-truth set into a pickle file for downstream evaluation.

OakInk is the project's only multi-hand dataset, so the raw IO and augmentation
tests sample from two different index spaces:

- The raw IO test indexes ``OakInkDatasetIndex`` leaf frames and maps them to
  global reader rows carrying ``hand_0`` and optionally ``hand_1``.
- The augmentation test (``test_frame_augmentation``) indexes the flattened
  single-hand pseudo-frames and drives the same transform pipeline explicitly.

The current OakInk annotations are right-hand only, so no left-hand ratio is
reported; handedness remains a native payload field validated by the reader.
"""

import os
import pickle
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, os.getcwd())

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.kinematics import RotMatrixManolayer, RotVectorManolayer
from common.training import KeypointHeatmapProcessor
from common.utils.geometry import RotationCvt
from common.utils import WebPlot
from data.OakInk.dataset_frame import OakInkFrameDataset
from data.OakInk.frame_ops import project_camera_points
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

DATA_DIR = str(PATH_MNG.oakink.root)
MANO_MODEL_DIR = str(PATH_MNG.mano_model_dir)
DEFAULT_VALIDATION_SEED = 20260725
MAX_MANO_ERROR_MM = 0.01
MAX_REPROJECTION_ERROR_PX = 0.01


def test_frame_data_fetch(
    dataset: OakInkFrameDataset,
    iterations: int = 1000,
    *,
    seed: int = DEFAULT_VALIDATION_SEED,
    max_mano_error_mm: float = MAX_MANO_ERROR_MM,
    max_reprojection_error_px: float = MAX_REPROJECTION_ERROR_PX,
) -> None:
    """Validate raw global-reader IO through the leaf-frame index.

    Samples leaf-frame indices and reconstructs 3D joints per hand slot via the
    MANO layer (camera-space axis-angle). The check fails when the maximum MANO
    or reprojection error exceeds its tolerance.

    Parameters
    ----------
    dataset : OakInkFrameDataset
        OakInk frame dataset instance whose reader and index are exercised.
    iterations : int, default=1000
        Number of random leaf frames to draw.
    seed : int, default=DEFAULT_VALIDATION_SEED
        Seed controlling leaf-frame selection.
    max_mano_error_mm : float, default=MAX_MANO_ERROR_MM
        Maximum permitted per-joint MANO reconstruction error in millimetres.
    max_reprojection_error_px : float, default=MAX_REPROJECTION_ERROR_PX
        Maximum permitted per-joint reprojection error in pixels.

    Raises
    ------
    AssertionError
        If no hands are checked, errors are non-finite, or a tolerance is
        exceeded.
    ValueError
        If an iteration count or tolerance is not positive.
    """
    _validate_test_arguments(
        iterations, max_mano_error_mm, max_reprojection_error_px
    )
    manolayer = RotVectorManolayer(MANO_MODEL_DIR, "right")
    reader = dataset.reader
    index = dataset.index
    rng = np.random.default_rng(seed)

    mano_errors_mm: list[NDArray[np.floating[Any]]] = []
    reprojection_errors_px: list[NDArray[np.floating[Any]]] = []

    with torch.inference_mode():
        for _ in tqdm(range(iterations), ascii=True, desc="frame-fetch"):
            sample_idx = int(rng.integers(0, len(index)))
            annotation_idx = index.annotation_index(sample_idx)
            ground_truth = reader.read_ground_truth(annotation_idx)
            reader.read_image(annotation_idx)
            camera_K = ground_truth["camera"]["intrinsics"]

            for hand in ground_truth["hands"].values():
                mano_rvc = (
                    torch.from_numpy(hand["mano_pose"])
                    .reshape(1, 16, 3)
                    .to(dtype=torch.float32)
                )
                mano_shape = torch.from_numpy(hand["mano_shape"])[None].to(
                    dtype=torch.float32
                )
                mano_trans = torch.from_numpy(hand["mano_trans"])[None].to(
                    dtype=torch.float32
                )

                _, j3d = manolayer(
                    mano_rvc[:, :1], mano_rvc[:, 1:], mano_shape, mano_trans
                )
                mano_j3d = j3d.squeeze(0).cpu().numpy()
                real_j3d = hand["joint3d"]
                mano_j2d = project_camera_points(mano_j3d, camera_K)
                real_j2d = project_camera_points(real_j3d, camera_K)
                mano_errors_mm.append(
                    np.linalg.norm(mano_j3d - real_j3d, axis=1) * 1000.0
                )
                reprojection_errors_px.append(
                    np.linalg.norm(mano_j2d - real_j2d, axis=1)
                )

    _report_and_require_errors(
        "Frame IO",
        mano_errors_mm,
        reprojection_errors_px,
        max_mano_error_mm,
        max_reprojection_error_px,
    )


def test_frame_augmentation(
    dataset: OakInkFrameDataset,
    iterations: int = 1000,
    visualize: bool = False,
    *,
    seed: int = DEFAULT_VALIDATION_SEED,
    max_mano_error_mm: float = MAX_MANO_ERROR_MM,
    max_reprojection_error_px: float = MAX_REPROJECTION_ERROR_PX,
) -> None:
    """Validate the OakInk transformation pipeline deterministically.

    Samples pseudo-frames and injects one seeded generator into augmentation.
    The check fails when the maximum MANO or root-anchor reprojection error
    exceeds its tolerance. Root projection is the relevant invariant because
    geometric augmentation deliberately re-anchors 3D translation at the
    transformed root while the 2D affine transform acts on every joint.

    Parameters
    ----------
    dataset : OakInkFrameDataset
        OakInk frame dataset instance.
    iterations : int, default=1000
        Number of random pseudo-frames to draw.
    visualize : bool, default=False
        Whether to save an HTML visualization of the first sample.
    seed : int, default=DEFAULT_VALIDATION_SEED
        Seed controlling pseudo-frame selection and augmentation parameters.
    max_mano_error_mm : float, default=MAX_MANO_ERROR_MM
        Maximum permitted per-joint MANO reconstruction error in millimetres.
    max_reprojection_error_px : float, default=MAX_REPROJECTION_ERROR_PX
        Maximum permitted root-anchor reprojection error in pixels.

    Raises
    ------
    AssertionError
        If no hands are checked, errors are non-finite, or a tolerance is
        exceeded.
    ValueError
        If an iteration count or tolerance is not positive.
    """
    _validate_test_arguments(
        iterations, max_mano_error_mm, max_reprojection_error_px
    )
    manolayer = RotMatrixManolayer(MANO_MODEL_DIR, "right")
    rng = np.random.default_rng(seed)

    mano_errors_mm: list[NDArray[np.floating[Any]]] = []
    reprojection_errors_px: list[NDArray[np.floating[Any]]] = []

    with torch.inference_mode():
        for step in tqdm(range(iterations), ascii=True, desc="frame-aug"):
            data_idx = int(rng.integers(0, len(dataset)))
            source = dataset.fetch_frame_data(data_idx, get_img=True, get_obj=False)
            cropped = dataset.crop_and_augment_hand(
                source, flip_left_hand=dataset.flip_left_hand, rng=rng
            )

            mano_rmt = RotationCvt.rvc_2_rmt(
                torch.from_numpy(cropped["mano_rvc"])
            ).to(dtype=torch.float32)
            hand_shape = torch.from_numpy(source["mano_shape"])[None].to(
                dtype=torch.float32
            )
            hand_trans = torch.from_numpy(cropped["joint3d"][0])[None].to(
                dtype=torch.float32
            )
            v3d, j3d = manolayer(
                mano_rmt[None, :1], mano_rmt[None, 1:], hand_shape, hand_trans
            )

            mano_j3d = j3d.squeeze(0).cpu().numpy()
            mano_j2d = project_camera_points(mano_j3d, cropped["proj_K"])
            mano_errors_mm.append(
                np.linalg.norm(mano_j3d - cropped["joint3d"], axis=1) * 1000.0
            )
            reprojection_errors_px.append(
                np.linalg.norm(mano_j2d[:1] - cropped["joint2d"][:1], axis=1)
            )

            if visualize and step == 0:
                _visualize_single_frame(
                    data_idx,
                    cropped,
                    v3d.squeeze(0).cpu().numpy(),
                    manolayer.faces.reshape(-1, 3).cpu().numpy(),
                )

    _report_and_require_errors(
        "Frame Aug",
        mano_errors_mm,
        reprojection_errors_px,
        max_mano_error_mm,
        max_reprojection_error_px,
    )


def package_ground_truth(
    dataset: OakInkFrameDataset,
    output_path: str,
    batch_size: int = 32,
    num_workers: int = 8,
) -> None:
    """Dump the full pseudo-frame dataset into a pickle for downstream evaluation.

    Parameters
    ----------
    dataset : OakInkFrameDataset
        OakInk frame dataset instance.
    output_path : str
        Destination pickle file path.
    batch_size : int, default=32
        DataLoader batch size.
    num_workers : int, default=8
        Number of DataLoader workers.

    Side Effects
    ------------
    Writes a pickle file to *output_path*.
    """
    len_data = len(dataset)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    gts = {
        "is_right": np.zeros((len_data,)),
        "joint3d": np.zeros((len_data, 21, 3)),
        "joint2d": np.zeros((len_data, 21, 2)),
        "mano_rvc": np.zeros((len_data, 16, 3)),
        "mano_shape": np.zeros((len_data, 10)),
        "mano_trans": np.zeros((len_data, 3)),
        "proj_K": np.zeros((len_data, 3, 3)),
        "hand_valid": np.zeros((len_data,)),
    }

    counter = 0
    for batch in tqdm(dataloader, ascii=True, desc="package-gt"):
        bsize = batch["image"].shape[0]
        sl = slice(counter, counter + bsize)

        gts["is_right"][sl] = batch["is_right"].cpu().numpy()
        gts["joint3d"][sl] = batch["joint3d"].cpu().numpy()
        gts["joint2d"][sl] = batch["joint2d"].cpu().numpy()
        gts["mano_rvc"][sl] = (
            RotationCvt.rmt_2_rvc(
                torch.cat([batch["root_rmt"], batch["hand_rmt"]], dim=1)
            )
            .cpu()
            .numpy()
        )
        gts["mano_shape"][sl] = batch["hand_shape"].cpu().numpy()
        gts["mano_trans"][sl] = batch["hand_trans"].cpu().numpy()
        gts["proj_K"][sl] = batch["proj_K"].cpu().numpy()
        gts["hand_valid"][sl] = batch["hand_supervision_valid"].cpu().numpy()

        counter += bsize

    gts["seq_frame_indices"] = dataset.sequence_frame_indices()

    with open(output_path, "wb") as f:
        pickle.dump(gts, f)

    print(f"[GT] Saved annotations to {output_path}")


def _visualize_single_frame(
    data_idx: int,
    frame_data: Mapping[str, Any],
    mano_vertices: np.ndarray,
    mano_faces: np.ndarray,
) -> None:
    """Save an HTML visualisation of a single augmented pseudo-frame.

    Parameters
    ----------
    data_idx : int
        Flat pseudo-frame index.
    frame_data : dict[str, Any]
        Transformed NumPy frame dictionary.
    mano_vertices : np.ndarray
        Reconstructed MANO vertex coordinates. Shape: ``(V, 3)``.
    mano_faces : np.ndarray
        MANO face indices. Shape: ``(F, 3)``.

    Side Effects
    ------------
    Writes ``frame_{data_idx}.html`` under the project cache root.
    """
    joint2d_tensor = torch.from_numpy(frame_data["joint2d"]).to(dtype=torch.float32)
    target_hm, _ = KeypointHeatmapProcessor.construct_target_heatmaps(
        128, joint2d_tensor[None] * 0.5, sigma=0.04 * 128
    )
    integrated_hm = target_hm.sum(1).squeeze(0).cpu().numpy()

    image = np.asarray(frame_data["img"], dtype=np.float32) / 255.0
    joint2d = np.asarray(frame_data["joint2d"], dtype=np.float32)

    plot = WebPlot(3, 1)
    plot.add_image(image, pos=(1, 1), name=f"data_{data_idx}")
    plot.add_points2d(joint2d, pos=(1, 1))
    plot.add_heatmap(integrated_hm, pos=(2, 1), name=f"heatmap_{data_idx}")
    plot.add_mesh3d(mano_vertices, mano_faces, pos=(3, 1), name=f"mano_{data_idx}")
    output_dir = Path(PATH_MNG.cache_root) / "oakink_debug"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot.write_html(str(output_dir / f"frame_{data_idx}.html"))


def _validate_test_arguments(
    iterations: int, max_mano_error_mm: float, max_reprojection_error_px: float
) -> None:
    if iterations <= 0:
        raise ValueError(f"iterations must be positive, got {iterations}")
    if max_mano_error_mm <= 0:
        raise ValueError(
            f"max_mano_error_mm must be positive, got {max_mano_error_mm}"
        )
    if max_reprojection_error_px <= 0:
        raise ValueError(
            "max_reprojection_error_px must be positive, got "
            f"{max_reprojection_error_px}"
        )


def _report_and_require_errors(
    label: str,
    mano_errors_mm: list[NDArray[np.floating[Any]]],
    reprojection_errors_px: list[NDArray[np.floating[Any]]],
    max_mano_error_mm: float,
    max_reprojection_error_px: float,
) -> None:
    if not mano_errors_mm or not reprojection_errors_px:
        raise AssertionError(f"[{label}] no hand joints were checked")
    mano_error = np.concatenate(mano_errors_mm)
    reprojection_error = np.concatenate(reprojection_errors_px)
    if not np.isfinite(mano_error).all():
        raise AssertionError(f"[{label}] MANO errors contain non-finite values")
    if not np.isfinite(reprojection_error).all():
        raise AssertionError(
            f"[{label}] reprojection errors contain non-finite values"
        )

    mano_max = float(mano_error.max())
    reprojection_max = float(reprojection_error.max())
    print(f"[{label}] Checked Hands: {len(mano_errors_mm)}")
    print(
        f"[{label}] MANO Error: mean={mano_error.mean():.6f} mm, "
        f"max={mano_max:.6f} mm"
    )
    print(
        f"[{label}] Reprojection Error: "
        f"mean={reprojection_error.mean():.6f} px, "
        f"max={reprojection_max:.6f} px"
    )
    if mano_max > max_mano_error_mm:
        raise AssertionError(
            f"[{label}] MANO max {mano_max:.6f} mm exceeds "
            f"{max_mano_error_mm:.6f} mm"
        )
    if reprojection_max > max_reprojection_error_px:
        raise AssertionError(
            f"[{label}] reprojection max {reprojection_max:.6f} px exceeds "
            f"{max_reprojection_error_px:.6f} px"
        )


def main() -> None:
    """Create a training-mode frame dataset and run validation tests."""
    frame_dataset = OakInkFrameDataset(
        data_dir=DATA_DIR,
        mode="train",
        resolution=256,
        flip_left_hand=True,
        num_hypotheses=100,
    )
    print(f"Pseudo-Frame Dataset Length: {len(frame_dataset)}")
    print(f"Index Leaf-Frame Length: {len(frame_dataset.index)}")

    hand_mask = frame_dataset.index.frame_hand_mask
    twohand_leaf_count = int(hand_mask[:, 1].sum())
    singlehand_leaf_count = int(len(hand_mask) - twohand_leaf_count)
    print(
        f"Leaf Composition: single-hand={singlehand_leaf_count}, "
        f"handover(two-hand)={twohand_leaf_count}"
    )

    test_frame_augmentation(frame_dataset, iterations=1000, visualize=False)
    test_frame_data_fetch(frame_dataset, iterations=1000)


if __name__ == "__main__":
    main()
