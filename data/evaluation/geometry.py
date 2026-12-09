"""MANO decoding and geometric alignment for hand-pose evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from tqdm import tqdm

from common.kinematics import RotMatrixManolayer
from common.utils.geometry import RotationCvt, apply_procrustes_alignment

__all__ = ["AlignedData", "decode_mano", "make_alignment"]


@dataclass(frozen=True)
class AlignedData:
    """Carry root- and Procrustes-aligned hand geometry in millimetres."""

    ra_j3d: NDArray[np.float32]
    pa_j3d: NDArray[np.float32]
    ra_v3d: NDArray[np.float32]
    pa_v3d: NDArray[np.float32]
    gt_j3d: NDArray[np.float32]
    gt_v3d: NDArray[np.float32]


def decode_mano(
    is_right: NDArray[np.bool_],
    mano_pose: NDArray[np.float32],
    mano_shape: NDArray[np.float32],
    left_mano: RotMatrixManolayer,
    right_mano: RotMatrixManolayer,
    *,
    batch_size: int = 2000,
    verbose: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Decode camera-space MANO parameters into joints and vertices.

    Parameters
    ----------
    is_right : numpy.ndarray
        Handedness flags. Shape: ``(N,)``.
    mano_pose : numpy.ndarray
        Axis-angle rotations in radians. Shape: ``(N, 16, 3)``.
    mano_shape : numpy.ndarray
        MANO shape coefficients. Shape: ``(N, 10)``.
    left_mano, right_mano : RotMatrixManolayer
        MANO layers using the repository's natural joint order.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Joints with shape ``(N, 21, 3)`` and vertices with shape
        ``(N, 778, 3)`` in metres.
    """
    num_samples = mano_pose.shape[0]
    output_joints = np.zeros((num_samples, 21, 3), dtype=np.float32)
    output_vertices = np.zeros((num_samples, 778, 3), dtype=np.float32)
    right_mask = np.asarray(is_right, dtype=np.bool_)
    left_mask = ~right_mask

    for batch_index in tqdm(
        range(math.ceil(num_samples / batch_size)),
        desc="Processing MANO parameters",
        disable=not verbose,
        ascii=True,
    ):
        start = batch_index * batch_size
        end = min(start + batch_size, num_samples)
        batch_left = torch.from_numpy(left_mask[start:end])
        batch_right = torch.from_numpy(right_mask[start:end])
        batch_pose = RotationCvt.rvc_2_rmt(torch.from_numpy(mano_pose[start:end]))
        batch_shape = torch.from_numpy(mano_shape[start:end])

        if batch_left.any():
            vertices, joints = left_mano(
                batch_pose[batch_left, :1],
                batch_pose[batch_left, 1:],
                batch_shape[batch_left],
            )
            indices = torch.where(batch_left)[0]
            output_vertices[start + indices] = vertices.numpy().astype(np.float32)
            output_joints[start + indices] = joints.numpy().astype(np.float32)
        if batch_right.any():
            vertices, joints = right_mano(
                batch_pose[batch_right, :1],
                batch_pose[batch_right, 1:],
                batch_shape[batch_right],
            )
            indices = torch.where(batch_right)[0]
            output_vertices[start + indices] = vertices.numpy().astype(np.float32)
            output_joints[start + indices] = joints.numpy().astype(np.float32)

    return output_joints, output_vertices


def make_alignment(
    pred_j3d: NDArray[np.float32],
    gt_j3d: NDArray[np.float32],
    pred_v3d: NDArray[np.float32],
    gt_v3d: NDArray[np.float32],
    *,
    verbose: bool = True,
) -> AlignedData:
    """Root-align and Procrustes-align predicted hand geometry."""
    pred_joints = _root_align(
        pred_j3d, pred_j3d[:, 0], "Generate Root Aligned Joints", verbose
    )
    pred_vertices = _root_align(
        pred_v3d, pred_j3d[:, 0], "Generate Root Aligned Vertices", verbose
    )
    gt_joints = _root_align(
        gt_j3d, gt_j3d[:, 0], "Generate GT Root Aligned Joints", verbose
    )
    gt_vertices = _root_align(
        gt_v3d, gt_j3d[:, 0], "Generate GT Root Aligned Vertices", verbose
    )
    return AlignedData(
        ra_j3d=pred_joints,
        pa_j3d=_procrustes_align(
            pred_joints, gt_joints, "Generate Procrustes Aligned Joints", verbose
        ),
        ra_v3d=pred_vertices,
        pa_v3d=_procrustes_align(
            pred_vertices,
            gt_vertices,
            "Generate Procrustes Aligned Vertices",
            verbose,
        ),
        gt_j3d=gt_joints,
        gt_v3d=gt_vertices,
    )


def _root_align(
    points: NDArray[np.float32],
    root: NDArray[np.float32],
    description: str,
    verbose: bool,
) -> NDArray[np.float32]:
    return np.concatenate(
        [
            (points[index : index + 1] - root[index : index + 1, None]) * 1000.0
            for index in tqdm(
                range(points.shape[0]),
                ascii=True,
                desc=description,
                disable=not verbose,
            )
        ],
        axis=0,
    ).astype(np.float32, copy=False)


def _procrustes_align(
    source: NDArray[np.float32],
    target: NDArray[np.float32],
    description: str,
    verbose: bool,
) -> NDArray[np.float32]:
    return np.concatenate(
        [
            apply_procrustes_alignment(
                source[index : index + 1], target[index : index + 1]
            )[0]
            for index in tqdm(
                range(source.shape[0]),
                ascii=True,
                desc=description,
                disable=not verbose,
            )
        ],
        axis=0,
    ).astype(np.float32, copy=False)
