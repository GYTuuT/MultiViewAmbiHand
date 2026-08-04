"""HO3Dv3 frame-level dataset validation and ground-truth packaging.

End-to-end checks for Ho3dv3TrainFrameDataset and Ho3dv3EvalFrameDataset:
raw IO fidelity, augmentation consistency, and MANO reconstruction error
reporting.  Also provides a helper to dump the full ground-truth set into
a pickle file for downstream evaluation.
"""

import os
import sys

sys.path.insert(0, os.getcwd())

import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.kinematics import RotMatrixManolayer, RotVectorManolayer
from common.training import KeypointHeatmapProcessor
from common.utils import RotationCvt, WebPlot
from data.HO3Dv3.dataset_frame import Ho3dv3EvalFrameDataset, Ho3dv3TrainFrameDataset
from data.HO3Dv3.dataset_reader_h5 import open_ho3dv3_ground_truth_reader
from data.HO3Dv3.frame_ops import compute_joint_validity, project_camera_points
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

DATA_DIR = str(PATH_MNG.ho3dv3.root)
MANO_MODEL_DIR = str(PATH_MNG.mano_model_dir)
DEBUG_SEED = 20260725


# ------------------------------
def test_frame_data_fetch(
    dataset: Ho3dv3TrainFrameDataset,
    iterations: int = 1000,
    seed: int = DEBUG_SEED,
) -> None:
    """Validate raw IO outputs produced by ``fetch_frame_data``.

    Reconstructs 3D joints via the MANO layer and reports mean joint error
    and reprojection error against the annotation ground truth.

    Parameters
    ----------
    dataset : Ho3dv3TrainFrameDataset
        HO3Dv3 frame dataset instance.
    iterations : int, optional
        Number of random samples to test. Default: 1000.
    seed : int, optional
        Seed controlling sample selection. Default: ``DEBUG_SEED``.
    """
    manolayer = RotVectorManolayer(MANO_MODEL_DIR, "right")
    sample_rng = random.Random(seed)
    _validate_no_image_contract(dataset)

    remano_err = 0.0
    reproj_err = 0.0
    valid_num = 0.0

    for _ in tqdm(range(iterations), ascii=True, desc="frame-fetch"):
        data_idx = sample_rng.randrange(len(dataset))
        frame_data = dataset.fetch_frame_data(data_idx, get_img=True, get_obj=False)

        if not bool(frame_data["is_right"]):
            raise ValueError(
                "HO3Dv3 dataset should only contain right-hand samples."
            )

        mano_rvc = torch.from_numpy(frame_data["mano_rvc"])[None].to(
            dtype=torch.float32
        )
        mano_shape = torch.from_numpy(frame_data["mano_shape"])[None].to(
            dtype=torch.float32
        )
        mano_trans = torch.from_numpy(frame_data["mano_trans"])[None].to(
            dtype=torch.float32
        )

        _, j3d = manolayer(mano_rvc[:, :1], mano_rvc[:, 1:], mano_shape, mano_trans)
        mano_j3d = j3d.squeeze(0).cpu().numpy()
        real_j3d = frame_data["joint3d"].copy()

        # Perspective projection to image plane
        mano_j2d = (mano_j3d / (mano_j3d[:, 2:3] + 1e-8) @ frame_data["camera_K"].T)[
            :, :2
        ]
        real_j2d = frame_data["joint2d"].copy()

        euc_j3d = np.linalg.norm(mano_j3d - real_j3d, axis=1).mean()
        euc_j2d = np.linalg.norm(mano_j2d - real_j2d, axis=1).mean()

        remano_err += euc_j3d
        reproj_err += euc_j2d
        valid_num += 1.0

    if valid_num > 0:
        remano_err /= valid_num
        reproj_err /= valid_num

    print(f"[Frame IO] Valid Frames: {valid_num}")
    print(f"[Frame IO] Average Reprojection Error: {reproj_err:.4f}")
    print(f"[Frame IO] Average MANO Error: {remano_err * 1000:.2f} mm")


# ------------------------------
def test_frame_augmentation(
    dataset: Ho3dv3TrainFrameDataset,
    iterations: int = 1000,
    visualize: bool = False,
    seed: int = DEBUG_SEED,
) -> None:
    """Validate augmented outputs from ``__getitem__``.

    Reconstructs 3D joints via the MANO layer (rotation-matrix variant) and
    reports mean joint error and reprojection error after augmentation.

    Parameters
    ----------
    dataset : Ho3dv3TrainFrameDataset
        HO3Dv3 frame dataset instance.
    iterations : int, optional
        Number of random samples to test. Default: 1000.
    visualize : bool, optional
        Whether to dump one HTML visualization of the first frame. Default: False.
    seed : int, optional
        Seed controlling sample selection. Default: ``DEBUG_SEED``.
    """
    manolayer = RotMatrixManolayer(MANO_MODEL_DIR, "right")
    sample_rng = random.Random(seed)

    valid_list = []
    remano_errs = []
    reproj_errs = []
    is_right_list = []

    for step in tqdm(range(iterations), ascii=True, desc="frame-aug"):
        data_idx = sample_rng.randrange(len(dataset))
        frame_data = dataset[data_idx]

        if not frame_data["is_right"].item():
            raise ValueError(
                "HO3Dv3 dataset should only contain right-hand samples."
            )

        root_rmt = frame_data["root_rmt"][None].to(dtype=torch.float32)
        hand_rmt = frame_data["hand_rmt"][None].to(dtype=torch.float32)
        hand_shape = frame_data["hand_shape"][None].to(dtype=torch.float32)
        hand_trans = frame_data["hand_trans"][None].to(dtype=torch.float32)

        v3d, j3d = manolayer(root_rmt, hand_rmt, hand_shape, hand_trans)
        proj = frame_data["proj_K"][None].to(dtype=torch.float32)
        # Perspective projection to image plane
        j2d = (j3d / (j3d[..., 2:3] + 1e-8) @ proj.transpose(-1, -2))[..., :2]

        mano_j3d = j3d.squeeze(0).cpu().numpy()
        mano_v3d = v3d.squeeze(0).cpu().numpy()
        mano_faces = manolayer.faces.reshape(-1, 3).cpu().numpy()
        mano_j2d = j2d.squeeze(0).cpu().numpy()

        joint3d = frame_data["joint3d"].cpu().numpy()
        joint2d = frame_data["joint2d"].cpu().numpy()
        valid = float(frame_data["hand_valid"])

        remano_errs.append(np.linalg.norm(mano_j3d - joint3d, axis=1).mean() * valid)
        reproj_errs.append(np.linalg.norm(mano_j2d - joint2d, axis=1).mean() * valid)
        valid_list.append(valid)
        is_right_list.append(frame_data["is_right"].item())

        if visualize and step == 0:
            _visualize_single_frame(data_idx, frame_data, mano_v3d, mano_faces)

    valid_arr = np.array(valid_list)
    remano_arr = np.array(remano_errs) * 1000.0
    reproj_arr = np.array(reproj_errs)
    is_right_arr = np.array(is_right_list)
    mask = valid_arr > 0

    print(f"[Frame Aug] Valid Frames: {valid_arr.sum()}")
    if mask.any():
        print(f"[Frame Aug] Avg Reprojection: {reproj_arr[mask].mean():.4f}")
        print(f"[Frame Aug] Avg MANO: {remano_arr[mask].mean():.2f} mm")
    print(f"[Frame Aug] Right Ratio: {is_right_arr.mean():.2%}")


# ------------------------------
def test_evaluation_frame_dataset(
    dataset: Ho3dv3EvalFrameDataset,
    iterations: int = 100,
    seed: int = DEBUG_SEED,
) -> None:
    """Validate the owner-specific evaluation frame contract and projection.

    Evaluation has joints and vertices but no MANO or AmbiHand fields. The
    crop/resize pipeline may change image coordinates and intrinsics, while its
    camera-space geometry must remain unchanged.

    Parameters
    ----------
    dataset : Ho3dv3EvalFrameDataset
        Official-evaluation frame dataset.
    iterations : int, optional
        Number of samples to validate. Default: 100.
    seed : int, optional
        Seed controlling sample selection. Default: ``DEBUG_SEED``.
    """
    sample_rng = random.Random(seed)
    forbidden_keys = {
        "root_rmt",
        "hand_rmt",
        "multi_rmt",
        "multi_depth",
        "hand_shape",
        "joint_vis",
    }
    _validate_no_image_contract(dataset)

    for _ in tqdm(range(iterations), ascii=True, desc="evaluation"):
        data_idx = sample_rng.randrange(len(dataset))
        native = dataset.fetch_frame_data(data_idx)
        sample = dataset[data_idx]

        unexpected_keys = forbidden_keys.intersection(sample)
        if unexpected_keys:
            raise AssertionError(
                "HO3Dv3 evaluation sample exposes unavailable fields: "
                f"{sorted(unexpected_keys)}"
            )
        if tuple(sample["image"].shape) != (3, dataset.resolution, dataset.resolution):
            raise AssertionError(
                f"Unexpected evaluation image shape: {tuple(sample['image'].shape)}"
            )
        if not bool(sample["hand_valid"]):
            raise AssertionError("HO3Dv3 evaluation frame must be hand-valid")

        joint3d = sample["joint3d"].cpu().numpy()
        vert3d = sample["vert3d"].cpu().numpy()
        joint2d = sample["joint2d"].cpu().numpy()
        proj_k = sample["proj_K"].cpu().numpy()
        np.testing.assert_array_equal(joint3d, native["joint3d"])
        np.testing.assert_array_equal(vert3d, native["vert3d"])
        np.testing.assert_allclose(
            project_camera_points(joint3d, proj_k),
            joint2d,
            rtol=1e-5,
            atol=1e-4,
        )
        expected_valid = compute_joint_validity(
            joint3d, joint2d, (dataset.resolution, dataset.resolution)
        )
        np.testing.assert_array_equal(
            sample["joint_valid"].cpu().numpy(), expected_valid
        )

    print(f"[Evaluation] Validated {iterations} owner-specific samples")


def test_layout_equivalence(
    data_dir: str | Path,
    samples_per_owner: int = 16,
    ambihand_samples: int = 8,
    seed: int = DEBUG_SEED,
) -> None:
    """Compare compact and packed readers across both annotation owners.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        HO3Dv3 root containing both GroundTruth layouts.
    samples_per_owner : int, optional
        Number of train and evaluation rows to compare. Default: 16.
    ambihand_samples : int, optional
        Number of train-only AmbiHand rows to compare. Default: 8.
    seed : int, optional
        Seed controlling row selection. Default: ``DEBUG_SEED``.
    """
    dataset_root = Path(data_dir)
    annotation_dir = dataset_root / "H5Annotation"
    compact_reader = open_ho3dv3_ground_truth_reader(
        annotation_dir / "HO3Dv3_GroundTruth.h5", dataset_root
    )
    packed_reader = open_ho3dv3_ground_truth_reader(
        annotation_dir / "HO3Dv3_GroundTruth_packed.h5", dataset_root
    )
    rng = np.random.default_rng(seed)

    try:
        if compact_reader.frame_names != packed_reader.frame_names:
            raise AssertionError("HO3Dv3 compact and packed frame orders differ")
        owner_rows = {
            owner: np.asarray(
                [
                    annotation_idx
                    for annotation_idx, frame_name in enumerate(
                        compact_reader.frame_names
                    )
                    if frame_name.startswith(f"{owner}/")
                ],
                dtype=np.int64,
            )
            for owner in ("train", "evaluation")
        }
        for owner, rows in owner_rows.items():
            selected = rng.choice(
                rows, size=min(samples_per_owner, len(rows)), replace=False
            )
            for annotation_idx in selected:
                _assert_same_value(
                    compact_reader.read_ground_truth(int(annotation_idx)),
                    packed_reader.read_ground_truth(int(annotation_idx)),
                    path=f"{owner}/{int(annotation_idx)}",
                )

        train_rows = owner_rows["train"]
        selected_train = rng.choice(
            train_rows, size=min(ambihand_samples, len(train_rows)), replace=False
        )
        for annotation_idx in selected_train:
            row = int(annotation_idx)
            _assert_same_value(
                compact_reader.read_joint_visibility(row),
                packed_reader.read_joint_visibility(row),
                path=f"AmbiHand/{row}/jvis",
            )
            _assert_same_value(
                compact_reader.read_amb_finger_pose(row),
                packed_reader.read_amb_finger_pose(row),
                path=f"AmbiHand/{row}/pose",
            )
    finally:
        compact_reader.close_h5_handle()
        packed_reader.close_h5_handle()

    print(
        "[Layout] Compact/packed equivalence: "
        f"{samples_per_owner} rows per owner, {ambihand_samples} AmbiHand rows"
    )


def _validate_no_image_contract(
    dataset: Ho3dv3TrainFrameDataset | Ho3dv3EvalFrameDataset,
) -> None:
    frame_data = dataset.fetch_frame_data(0, get_img=False)
    unexpected_keys = {"img", "joint_valid"}.intersection(frame_data)
    if unexpected_keys:
        raise AssertionError(
            "Image-free frame data must omit image-bound fields: "
            f"{sorted(unexpected_keys)}"
        )


def _assert_same_value(left: Any, right: Any, *, path: str) -> None:
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            raise AssertionError(
                f"{path} key mismatch: {left.keys()} != {right.keys()}"
            )
        for key in left:
            _assert_same_value(left[key], right[key], path=f"{path}/{key}")
        return
    if isinstance(left, tuple) and isinstance(right, tuple):
        if len(left) != len(right):
            raise AssertionError(
                f"{path} tuple length mismatch: {len(left)} != {len(right)}"
            )
        for index, (left_value, right_value) in enumerate(
            zip(left, right, strict=True)
        ):
            _assert_same_value(
                left_value, right_value, path=f"{path}/{index}"
            )
        return
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        if left.shape != right.shape or left.dtype != right.dtype:
            raise AssertionError(
                f"{path} array contract mismatch: "
                f"{left.shape}/{left.dtype} != {right.shape}/{right.dtype}"
            )
        np.testing.assert_array_equal(left, right, err_msg=path)
        return
    if left != right:
        raise AssertionError(f"{path} value mismatch: {left!r} != {right!r}")


# ------------------------------
def package_ground_truth(
    dataset: Ho3dv3TrainFrameDataset,
    output_path: str,
    batch_size: int = 32,
    num_workers: int = 8,
) -> None:
    """Dump the full frame-level dataset into a pickle for downstream evaluation.

    Parameters
    ----------
    dataset : Ho3dv3TrainFrameDataset
        HO3Dv3 frame dataset instance.
    output_path : str
        Path to the output pickle file.
    batch_size : int, optional
        DataLoader batch size. Default: 32.
    num_workers : int, optional
        Number of DataLoader workers. Default: 8.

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
        gts["hand_valid"][sl] = batch["hand_valid"].cpu().numpy()

        counter += bsize

    with open(output_path, "wb") as f:
        pickle.dump(gts, f)

    print(f"[GT] Saved annotations to {output_path}")


# ------------------------------
def _visualize_single_frame(
    data_idx: int,
    frame_data: dict[str, torch.Tensor],
    mano_vertices: np.ndarray,
    mano_faces: np.ndarray,
) -> None:
    """Render image, heatmap, and mesh into an HTML file for visual inspection.

    Side Effects
    ------------
    Writes ``ho3dv3_frame_{data_idx}.html`` to the current directory.
    """
    target_hm, _ = KeypointHeatmapProcessor.construct_target_heatmaps(
        128, frame_data["joint2d"][None] * 0.5, sigma=0.04 * 128
    )
    integrated_hm = target_hm.sum(1).squeeze(0).cpu().numpy()

    image = frame_data["image"].permute(1, 2, 0).cpu().numpy()
    joint2d = frame_data["joint2d"].cpu().numpy()

    plot = WebPlot(3, 1)
    plot.add_image(image, pos=(1, 1), name=f"data_{data_idx}")
    plot.add_points2d(joint2d, pos=(1, 1))
    plot.add_heatmap(integrated_hm, pos=(2, 1), name=f"heatmap_{data_idx}")
    plot.add_mesh3d(mano_vertices, mano_faces, pos=(3, 1), name=f"mano_{data_idx}")
    plot.write_html(f"ho3dv3_frame_{data_idx}.html")


def main() -> None:
    """Run HO3Dv3 frame-level dataset validation tests."""
    frame_dataset = Ho3dv3TrainFrameDataset(
        data_dir=DATA_DIR,
        mode="train",
        resolution=256,
        num_hypotheses=100,
        hypothesis_seed=DEBUG_SEED,
    )
    evaluation_dataset = Ho3dv3EvalFrameDataset(
        data_dir=DATA_DIR, mode="evaluation", resolution=256
    )
    print(f"Frame Dataset Length: {len(frame_dataset)}")
    print(f"Evaluation Dataset Length: {len(evaluation_dataset)}")

    sequences_indices = frame_dataset.sequence_frame_indices()
    print("Number of Sequences:", len(sequences_indices))
    len_each_seq = [len(indices) for indices in sequences_indices]
    print(
        f"Sequence Lengths: min={min(len_each_seq)}, max={max(len_each_seq)}, mean={np.mean(len_each_seq):.2f}"
    )

    test_layout_equivalence(DATA_DIR)
    test_frame_augmentation(
        frame_dataset, iterations=1000, visualize=False, seed=DEBUG_SEED
    )
    test_frame_data_fetch(frame_dataset, iterations=1000, seed=DEBUG_SEED)
    test_evaluation_frame_dataset(
        evaluation_dataset, iterations=100, seed=DEBUG_SEED
    )


if __name__ == "__main__":
    main()
