import os
import pickle
import random
import sys

sys.path.insert(0, os.getcwd())

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.kinematics import RotMatrixManolayer, RotVectorManolayer, flip_mano_pose
from common.training import KeypointHeatmapProcessor
from common.utils.geometry import RotationCvt
from common.utils import WebPlot
from data.DexYCB.dataset_frame import DexycbFrameDataset
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

# Constants definition
DATA_DIR = str(PATH_MNG.dexycb.root)
MANO_MODEL_DIR = str(PATH_MNG.mano_model_dir)


# ------------------------------
def test_frame_data_fetch(
    dataset: DexycbFrameDataset, iterations: int = 1000
) -> None:
    """Validate raw IO outputs produced by ``DexycbFrameDataset.fetch_frame_data``.

    Parameters
    ----------
    dataset : DexycbFrameDataset
        DexYCB frame dataset instance.
    iterations : int, default=1000
        Number of random samples to draw.
    """

    # Initialize MANO layers for hand pose reconstruction
    manolayers = {
        "left": RotVectorManolayer(MANO_MODEL_DIR, "left", fix_left_shapedirs=False),
        "right": RotVectorManolayer(MANO_MODEL_DIR, "right"),
    }

    # Initialize error statistics variables
    remano_err = 0.0  # MANO model error
    reproj_err = 0.0  # Reprojection error
    valid_num = 0.0  # Number of valid frames

    # Random sampling and error calculation
    for _ in tqdm(range(iterations), ascii=True, desc="frame-fetch"):
        data_idx = random.randint(0, len(dataset) - 1)
        frame_data = dataset.fetch_frame_data(data_idx)

        # Convert data format
        mano_rvc = torch.from_numpy(frame_data["mano_rvc"])[None].to(
            dtype=torch.float32
        )
        mano_shape = torch.from_numpy(frame_data["mano_shape"])[None].to(
            dtype=torch.float32
        )
        mano_trans = torch.from_numpy(frame_data["mano_trans"])[None].to(
            dtype=torch.float32
        )

        # Select corresponding MANO layer based on left/right hand
        manolayer = (
            manolayers["right"] if frame_data["is_right"] else manolayers["left"]
        )
        _, j3d = manolayer(mano_rvc[:, :1], mano_rvc[:, 1:], mano_shape, mano_trans)
        mano_j3d = j3d.squeeze(0).cpu().numpy()
        real_j3d = frame_data["joint3d"].copy()

        # Calculate 2D joint point projection
        mano_j2d = (mano_j3d / (mano_j3d[:, 2:3] + 1e-8) @ frame_data["camera_K"].T)[
            :, :2
        ]
        real_j2d = frame_data["joint2d"].copy()

        # Calculate Euclidean distance error
        euc_j3d = np.linalg.norm(mano_j3d - real_j3d, axis=1).mean()
        euc_j2d = np.linalg.norm(mano_j2d - real_j2d, axis=1).mean()

        # Accumulate errors (only for valid frames)
        valid = 1.0
        remano_err += euc_j3d * valid
        reproj_err += euc_j2d * valid
        valid_num += valid

    # Calculate average errors
    if valid_num > 0:
        remano_err /= valid_num
        reproj_err /= valid_num

    # Output results
    print(f"[Frame IO] Valid Frames: {valid_num}")
    print(f"[Frame IO] Average Reprojection Error: {reproj_err:.4f}")
    print(f"[Frame IO] Average MANO Error: {remano_err * 1000:.2f} mm")


# ------------------------------
def test_frame_augmentation(
    dataset: DexycbFrameDataset, iterations: int = 1000, visualize: bool = False
) -> None:
    """Validate augmented outputs from ``DexycbFrameDataset.__getitem__``.

    Reconstructs 3D joints via MANO and measures reprojection and MANO
    reconstruction errors across random samples.

    Parameters
    ----------
    dataset : DexycbFrameDataset
        DexYCB frame dataset instance.
    iterations : int, default=1000
        Number of random samples to draw.
    visualize : bool, default=False
        Whether to save an HTML visualisation of the first sample.
    """
    # Initialize MANO layer for hand pose reconstruction
    left_manolayer = RotMatrixManolayer(MANO_MODEL_DIR, "left")
    right_manolayer = RotMatrixManolayer(MANO_MODEL_DIR, "right")

    # Initialize statistics lists
    is_right_list = []  # Left/right hand flag list
    valid_list = []  # Validity flag list
    remano_errs = []  # MANO error list
    reproj_errs = []  # Reprojection error list

    # Random sampling and error calculation
    for step in tqdm(range(iterations), ascii=True, desc="frame-aug"):
        data_idx = random.randint(0, len(dataset) - 1)
        frame_data = dataset[data_idx]

        # Extract hand pose parameters
        is_right = frame_data["is_right"].item()
        root_rmt = frame_data["root_rmt"][None].to(dtype=torch.float32)
        hand_rmt = frame_data["hand_rmt"][None].to(dtype=torch.float32)
        hand_shape = frame_data["hand_shape"][None].to(dtype=torch.float32)
        hand_trans = frame_data["hand_trans"][None].to(dtype=torch.float32)

        # Reconstruct 3D hand model using MANO layer
        if is_right:
            v3d, j3d = right_manolayer(root_rmt, hand_rmt, hand_shape, hand_trans)
        # @note: For left hand, need to flip the pose and then flip back the x-axis of joints
        else:
            root_rmt = flip_mano_pose(root_rmt, "rmt")
            hand_rmt = flip_mano_pose(hand_rmt, "rmt")
            v3d, j3d = left_manolayer(root_rmt, hand_rmt, hand_shape)
            j3d[..., 0] *= -1  # Flip x-axis
            j3d += hand_trans
        proj = frame_data["proj_K"][None].to(dtype=torch.float32)
        j2d = (j3d / (j3d[..., 2:3] + 1e-8) @ proj.transpose(-1, -2))[..., :2]

        # Convert to numpy arrays
        mano_j3d = j3d.squeeze(0).cpu().numpy()
        mano_v3d = v3d.squeeze(0).cpu().numpy()
        mano_faces = right_manolayer.faces.reshape(-1, 3).cpu().numpy()
        mano_j2d = j2d.squeeze(0).cpu().numpy()

        # Get ground truth values
        joint3d = frame_data["joint3d"].cpu().numpy()
        joint2d = frame_data["joint2d"].cpu().numpy()
        valid = float(frame_data["hand_supervision_valid"])

        # Calculate and record errors
        remano_errs.append(np.linalg.norm(mano_j3d - joint3d, axis=1).mean() * valid)
        reproj_errs.append(np.linalg.norm(mano_j2d - joint2d, axis=1).mean() * valid)
        valid_list.append(valid)
        is_right_list.append(frame_data["is_right"].item())

        # Visualize first frame
        if visualize and step == 0:
            _visualize_single_frame(data_idx, frame_data, mano_v3d, mano_faces)

    # Convert to numpy arrays and calculate statistics
    is_right_arr = np.array(is_right_list)
    valid_arr = np.array(valid_list)
    remano_arr = np.array(remano_errs) * 1000.0  # Convert to millimeters
    reproj_arr = np.array(reproj_errs)
    mask = valid_arr > 0  # Valid frame mask

    # Output statistical results
    print(f"[Frame Aug] Valid Frames: {valid_arr.sum()}")
    if mask.any():
        print(
            f"[Frame Aug] Avg Reprojection: {reproj_arr[mask].mean():.4f} (L={reproj_arr[~is_right_arr & mask].mean():.4f}, R={reproj_arr[is_right_arr & mask].mean():.4f})"
        )
        print(
            f"[Frame Aug] Avg MANO: {remano_arr[mask].mean():.2f} mm (L={remano_arr[~is_right_arr & mask].mean():.2f}, R={remano_arr[is_right_arr & mask].mean():.2f})"
        )
    print(f"[Frame Aug] Left Ratio: {(~is_right_arr).sum() / len(is_right_arr):.2%}")
    print(f"[Frame Aug] Right Ratio: {(is_right_arr).sum() / len(is_right_arr):.2%}")


# ------------------------------
def package_ground_truth(
    dataset: DexycbFrameDataset,
    output_path: str,
    batch_size: int = 32,
    num_workers: int = 8,
) -> None:
    """Dump the full dataset into a pickle file for downstream evaluation.

    Parameters
    ----------
    dataset : DexycbFrameDataset
        DexYCB frame dataset instance.
    output_path : str
        Destination pickle file path.
    batch_size : int, default=32
        DataLoader batch size.
    num_workers : int, default=8
        Number of DataLoader workers.
    """
    # Get dataset length and create data loader
    len_data = len(dataset)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    # Initialize ground truth data dictionary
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

    # Batch process data and fill ground truth dictionary
    counter = 0
    for batch in tqdm(dataloader, ascii=True, desc="package-gt"):
        bsize = batch["image"].shape[0]
        sl = slice(counter, counter + bsize)

        # Save various data to ground truth dictionary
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

    # Add sequence frame indices
    gts["seq_frame_indices"] = dataset.sequence_frame_indices()

    # Save to pickle file
    with open(output_path, "wb") as f:
        pickle.dump(gts, f)

    print(f"[GT] Saved annotations to {output_path}")


def _stack_sequence_images(images: torch.Tensor) -> np.ndarray:
    """Stack a sequence of CHW images vertically into a uint8 RGB array.

    Parameters
    ----------
    images : torch.Tensor
        Image sequence with shape ``(T, C, H, W)``.

    Returns
    -------
    np.ndarray
        Vertically stacked image with shape ``(T*H, W, 3)`` and dtype uint8.
    """
    # Convert tensor format and to numpy array
    np_images = images.permute(0, 2, 3, 1).cpu().numpy()
    np_images = np.clip(np_images, 0.0, 1.0)  # Clamp pixel values

    # Vertically stack images
    stacked = np_images.reshape(
        np_images.shape[0] * np_images.shape[1], np_images.shape[2], 3
    )
    stacked = (stacked * 255).astype(np.uint8)  # Convert to 8-bit integer
    return stacked


def _visualize_single_frame(
    data_idx: int,
    frame_data: dict[str, torch.Tensor],
    mano_vertices: np.ndarray,
    mano_faces: np.ndarray,
) -> None:
    """Save an HTML visualisation of a single augmented frame.

    Parameters
    ----------
    data_idx : int
        Flat frame index.
    frame_data : dict[str, torch.Tensor]
        Frame dictionary from ``DexycbFrameDataset.__getitem__``.
    mano_vertices : np.ndarray
        Reconstructed MANO vertex coordinates. Shape: ``(V, 3)``.
    mano_faces : np.ndarray
        MANO face indices. Shape: ``(F, 3)``.
    """
    # Generate target heatmaps
    target_hm, _ = KeypointHeatmapProcessor.construct_target_heatmaps(
        128, frame_data["joint2d"][None] * 0.5, sigma=0.04 * 128
    )
    integrated_hm = target_hm.sum(1).squeeze(0).cpu().numpy()

    # Extract image and joint data
    image = frame_data["image"].permute(1, 2, 0).cpu().numpy()
    joint2d = frame_data["joint2d"].cpu().numpy()

    # Create visualization plotter
    plot = WebPlot(3, 1)
    plot.add_image(image, pos=(1, 1), name=f"data_{data_idx}")
    plot.add_points2d(joint2d, pos=(1, 1))
    plot.add_heatmap(integrated_hm, pos=(2, 1), name=f"heatmap_{data_idx}")
    plot.add_mesh3d(mano_vertices, mano_faces, pos=(3, 1), name=f"mano_{data_idx}")
    os.makedirs("_cache/dexycb_debug", exist_ok=True)
    plot.write_html(f"_cache/dexycb_debug/frame_{data_idx}.html")


def _visualize_sequence_frame(
    seq_data: dict[str, torch.Tensor],
    frame_idx: int,
    mano_layer: RotMatrixManolayer,
    sequence_idx: int,
) -> None:
    """Save an HTML visualisation of one frame from a temporal sample.

    Parameters
    ----------
    seq_data : dict[str, torch.Tensor]
        Sequence dictionary from ``DexycbSequenceDataset.__getitem__``.
    frame_idx : int
        Temporal frame index within the sequence.
    mano_layer : RotMatrixManolayer
        MANO layer used to reconstruct the hand mesh.
    sequence_idx : int
        Sequence sample index (used in the output filename).
    """
    # Extract image and 3D joints
    image = seq_data["image"][frame_idx].permute(1, 2, 0).cpu().numpy()
    j3d = seq_data["joint3d"][frame_idx].cpu().numpy()

    # Extract hand pose parameters
    root_rmt = seq_data["root_rmt"][frame_idx : frame_idx + 1]
    hand_rmt = seq_data["hand_rmt"][frame_idx : frame_idx + 1]
    mano_shape = seq_data["hand_shape"][frame_idx : frame_idx + 1]

    # Reconstruct 3D hand model using MANO layer
    v3d, _ = mano_layer(root_rmt, hand_rmt, mano_shape)
    v3d = v3d[0].cpu().numpy()
    face = mano_layer.faces.cpu().numpy()

    # Create visualization plotter
    plot = WebPlot(3, 1)
    plot.add_image(image, pos=(1, 1), name=f"{sequence_idx}_{frame_idx}")

    # Draw finger bone connections
    for finger in [
        [0, 1, 2, 3, 4],  # Thumb
        [0, 5, 6, 7, 8],  # Index finger
        [0, 9, 10, 11, 12],  # Middle finger
        [0, 13, 14, 15, 16],  # Ring finger
        [0, 17, 18, 19, 20],
    ]:  # Pinky finger
        plot.add_line3d(j3d[finger], show_markers=True, marker_size=5, pos=(2, 1))

    # Draw 3D hand mesh
    plot.add_mesh3d(v3d, face, pos=(3, 1))
    os.makedirs("_cache/dexycb_debug", exist_ok=True)
    plot.write_html(f"_cache/dexycb_debug/seq_{sequence_idx}_frame_{frame_idx}.html")


def main() -> None:
    """Create a training-mode frame dataset and run augmentation validation."""
    # Create frame dataset instance
    frame_dataset = DexycbFrameDataset(
        data_dir=DATA_DIR,
        mode="train",
        resolution=256,
        flip_left_hand=True,
        num_hypotheses=100,
        ambihand_mode="none",
        decimation=None,
    )
    print(f"Frame Dataset Length: {len(frame_dataset)}")

    # ----- Test frame data augmentation -----
    test_frame_augmentation(frame_dataset, iterations=1000, visualize=False)

    # ----- Other available tests (commented out) -----
    # test_frame_data_fetch(frame_dataset)  # Test raw data fetching
    # # package_ground_truth(frame_dataset, '_cache/dexycb_gt.pkl')  # Package ground truth data


if __name__ == "__main__":
    main()
