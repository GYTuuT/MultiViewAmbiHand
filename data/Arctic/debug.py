"""Run bounded checks over the ARCTIC HDF5 reader, index, and frame wrapper."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.getcwd())

import torch

from common.kinematics import RotVectorManolayer
from data.Arctic.dataset_frame import ArcticFrameDataset
from ProjectPathManager import PROJECT_PATH_MANAGER

CONFIG: dict[str, Any] = {
    "data_dir": PROJECT_PATH_MANAGER.arctic.root,
    "packed_h5": PROJECT_PATH_MANAGER.arctic.annotation_dir
    / "Arctic_GroundTruth_packed.h5",
    "split_dir": PROJECT_PATH_MANAGER.arctic.annotation_dir / "splits",
    "protocol": "p2",
    "mode": "val",
    "rows": 8,
    "mano_model_dir": PROJECT_PATH_MANAGER.mano_model_dir,
    "mano_tolerance_m": 2e-4,
}


def check_frame_path(
    data_dir: str | Path,
    annotation_h5_path: str | Path,
    split_dir: str | Path,
    *,
    protocol: str,
    mode: str,
) -> None:
    """Fetch one model-ready sample for each intrinsic hand identity."""
    for hand_type in ("left", "right"):
        dataset = ArcticFrameDataset(
            data_dir,
            protocol=protocol,  # type: ignore[arg-type]
            mode=mode,  # type: ignore[arg-type]
            hand_type=hand_type,
            ambihand_mode="visibility",
            annotation_h5_path=annotation_h5_path,
            split_dir=split_dir,
        )
        sample = dataset[0]
        if sample["image"].shape[0] != 3 or sample["joint3d"].shape != (21, 3):
            raise ValueError(f"Unexpected ARCTIC frame tensors for {hand_type}")


def check_mano_reconstruction(
    data_dir: str | Path,
    annotation_h5_path: str | Path,
    split_dir: str | Path,
    mano_model_dir: str | Path,
    *,
    protocol: str,
    mode: str,
    rows: int = 8,
    tolerance_m: float = 2e-4,
) -> None:
    """Check source MANO against native joints with SMPL-X fingertips.

    ARCTIC source joints use the repository natural order together with the
    SMPL-X fingertip vertices. Each named hand is reconstructed from its native
    pose, shape, and translation before any crop or augmentation.
    """
    for hand_type in ("left", "right"):
        dataset = ArcticFrameDataset(
            data_dir,
            protocol=protocol,  # type: ignore[arg-type]
            mode=mode,  # type: ignore[arg-type]
            hand_type=hand_type,
            ambihand_mode="none",
            annotation_h5_path=annotation_h5_path,
            split_dir=split_dir,
        )
        mano = RotVectorManolayer(
            str(mano_model_dir),
            hand_type,
            finger_tips_mode="smplx",
            fix_left_shapedirs=False,
        )
        for sample_idx in range(min(rows, len(dataset))):
            frame = dataset.fetch_frame_data(sample_idx, get_img=False)
            _, reconstructed = mano(
                torch.from_numpy(frame["mano_rvc"][None, :1]),
                torch.from_numpy(frame["mano_rvc"][None, 1:]),
                torch.from_numpy(frame["mano_shape"][None]),
                torch.from_numpy(frame["mano_trans"][None]),
            )
            error_m = float(
                torch.linalg.vector_norm(
                    reconstructed[0] - torch.from_numpy(frame["joint3d"]), dim=1
                )
                .mean()
                .item()
            )
            if error_m > tolerance_m:
                raise ValueError(
                    f"ARCTIC {hand_type} MANO reconstruction error "
                    f"{error_m:.6f} m exceeds {tolerance_m:.6f} m"
                )


def main() -> None:
    """Run configured bounded reader and frame checks."""
    check_frame_path(
        CONFIG["data_dir"],
        CONFIG["packed_h5"],
        CONFIG["split_dir"],
        protocol=str(CONFIG["protocol"]),
        mode=str(CONFIG["mode"]),
    )
    check_mano_reconstruction(
        CONFIG["data_dir"],
        CONFIG["packed_h5"],
        CONFIG["split_dir"],
        CONFIG["mano_model_dir"],
        protocol=str(CONFIG["protocol"]),
        mode=str(CONFIG["mode"]),
        rows=int(CONFIG["rows"]),
        tolerance_m=float(CONFIG["mano_tolerance_m"]),
    )
    print("ARCTIC bounded HDF5 checks passed")


if __name__ == "__main__":
    main()
