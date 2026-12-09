"""Read global HanCo ground truth and background-specific RGB images.

Packed artifacts use one frame identity and one logical return
contract. Background selection affects only source-image resolution; annotation
frames and physical hand/camera truth remain unchanged.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

from common.utils.io import H5ReadOnlyStore, open_h5_readonly, read_image_rgb
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin

NUM_JOINTS = 21
MANO_POSE_DIM = 16
MANO_POSE_SIZE = 48
MANO_SHAPE_DIM = 10
CAMERA_PAYLOAD_SIZE = 25
HAND_PAYLOAD_SIZE = 167

ImageBackground = Literal["green", "homo"]


class HancoCameraGroundTruth(TypedDict):
    """Frame-local camera calibration for camera-coordinate hand truth."""

    intrinsics: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


class HancoHandGroundTruth(TypedDict):
    """Frame-local right-hand annotations in project MANO semantics."""

    is_right: bool
    joint2d: NDArray[np.float32]
    joint3d: NDArray[np.float32]
    mano_pose: NDArray[np.float32]
    mano_shape: NDArray[np.float32]
    mano_trans: NDArray[np.float32]


class HancoGroundTruth(TypedDict):
    """Storage-layout-independent camera and hand truth for one HanCo row."""

    camera: HancoCameraGroundTruth
    hand: HancoHandGroundTruth


__all__ = [
    "CAMERA_PAYLOAD_SIZE",
    "HAND_PAYLOAD_SIZE",
    "MANO_POSE_DIM",
    "ImageBackground",
    "HancoCameraGroundTruth",
    "HancoGroundTruth",
    "HancoGroundTruthReader",
    "HancoHandGroundTruth",
    "HancoPackedGroundTruthReader",
    "open_hanco_ground_truth_reader",
    "pack_hanco_camera_payload",
    "pack_hanco_hand_payload",
    "unpack_hanco_camera_payload",
    "unpack_hanco_hand_payload",
]


class HancoGroundTruthReader(ProcessLocalH5HandleMixin, ABC):
    """Read one complete HanCo GroundTruth HDF5 by global row index.

    Keeping layout decoding and background path selection at this boundary lets
    indexes and model-frame datasets use the same stable annotation identity.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact packed HanCo GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        HanCo root containing ``rgb`` and ``rgb_homo``.
    img_background : {"green", "homo"}
        Source image family. It does not select or reorder annotation rows.

    Attributes
    ----------
    frame_names : tuple[str, ...]
        Per-frame group keys aligned with global ``annotation_idx``.

    Notes
    -----
    Three-dimensional values use OpenCV camera coordinates and metres. Two-
    dimensional values use pixels in the original 224 by 224 source image.
    """

    def __init__(
        self,
        annotation_h5_path: str | Path,
        dataset_root: str | Path,
        *,
        img_background: ImageBackground,
    ) -> None:
        annotation_path = Path(annotation_h5_path)
        if img_background not in {"green", "homo"}:
            raise ValueError(f"Unsupported HanCo img_background: {img_background!r}")

        with open_h5_readonly(annotation_path) as store:
            frame_names = _read_string_table(store, "metadata/frame_names")

        self.dataset_root = Path(dataset_root)
        self.img_background: ImageBackground = img_background
        self.frame_names = frame_names
        super().__init__(annotation_path)

    def __len__(self) -> int:
        """Return the number of global annotation rows."""
        return len(self.frame_names)

    def frame_name(self, annotation_idx: int) -> str:
        """Return the semantic frame key for one global annotation row."""
        if annotation_idx < 0 or annotation_idx >= len(self):
            raise IndexError(
                f"annotation_idx {annotation_idx} out of range [0, {len(self)})"
            )
        return self.frame_names[annotation_idx]

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve one global row to its selected background image."""
        image_dir = "rgb" if self.img_background == "green" else "rgb_homo"
        return self.dataset_root / image_dir / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read one selected RGB image as uint8 HWC data.

        Parameters
        ----------
        annotation_idx : int
            Global row in ``metadata/frame_names``.

        Returns
        -------
        numpy.ndarray
            RGB image. Shape: (H, W, 3). Dtype: uint8.

        Raises
        ------
        FileNotFoundError
            If the selected background image is absent.
        ValueError
            If the encoded image cannot be decoded.
        """
        return read_image_rgb(self.get_image_path(annotation_idx))

    def read_ground_truth(self, annotation_idx: int) -> HancoGroundTruth:
        """Read layout-independent native truth for one global row.

        Parameters
        ----------
        annotation_idx : int
            Global row in ``metadata/frame_names``.

        Returns
        -------
        HancoGroundTruth
            Camera and hand arrays with the documented project semantics.
        """
        return self._read_ground_truth(self.frame_name(annotation_idx))

    @abstractmethod
    def _read_ground_truth(self, frame_name: str) -> HancoGroundTruth:
        """Read and normalize one layout-specific frame payload."""


class HancoPackedGroundTruthReader(HancoGroundTruthReader):
    """Read the per-frame packed camera and hand vector layout."""

    def _read_ground_truth(self, frame_name: str) -> HancoGroundTruth:
        camera = unpack_hanco_camera_payload(
            self.h5_handle.read(f"{frame_name}/camera")
        )
        hand = unpack_hanco_hand_payload(self.h5_handle.read(f"{frame_name}/hand"))
        return {"camera": camera, "hand": hand}


def open_hanco_ground_truth_reader(
    annotation_h5_path: str | Path,
    dataset_root: str | Path,
    *,
    img_background: ImageBackground,
) -> HancoGroundTruthReader:
    """Open the concrete reader matching one HanCo artifact.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact packed GroundTruth HDF5 path.
    dataset_root : str or pathlib.Path
        HanCo root used to resolve selected background images.
    img_background : {"green", "homo"}
        Image family selected independently from truth frame identity.

    Returns
    -------
    HancoGroundTruthReader
        Packed GroundTruth reader.
    """
    annotation_path = Path(annotation_h5_path)
    with open_h5_readonly(annotation_path) as store:
        frame_names = _read_string_table(store, "metadata/frame_names")
        store.get_dataset(f"{frame_names[0]}/camera")
    return HancoPackedGroundTruthReader(
        annotation_path, dataset_root, img_background=img_background
    )


def pack_hanco_camera_payload(
    intrinsics: NDArray[np.floating], camera_to_world: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Pack camera calibration into the physical 25-value row layout."""
    return np.concatenate(
        (
            np.asarray(intrinsics, dtype=np.float32).reshape(9),
            np.asarray(camera_to_world, dtype=np.float32).reshape(16),
        )
    ).astype(np.float32, copy=False)


def unpack_hanco_camera_payload(
    camera: NDArray[np.floating],
) -> HancoCameraGroundTruth:
    """Unpack the physical 25-value camera row into named fields."""
    payload = np.asarray(camera, dtype=np.float32).reshape(CAMERA_PAYLOAD_SIZE)
    return {
        "intrinsics": payload[:9].reshape(3, 3),
        "camera_to_world": payload[9:].reshape(4, 4),
    }


def pack_hanco_hand_payload(hand: HancoHandGroundTruth) -> NDArray[np.float32]:
    """Pack named hand truth into the physical 167-value row layout."""
    return np.concatenate(
        (
            np.asarray([hand["is_right"]], dtype=np.float32),
            np.asarray(hand["joint2d"], dtype=np.float32).reshape(42),
            np.asarray(hand["joint3d"], dtype=np.float32).reshape(63),
            np.asarray(hand["mano_pose"], dtype=np.float32).reshape(48),
            np.asarray(hand["mano_shape"], dtype=np.float32).reshape(10),
            np.asarray(hand["mano_trans"], dtype=np.float32).reshape(3),
        )
    ).astype(np.float32, copy=False)


def unpack_hanco_hand_payload(hand: NDArray[np.floating]) -> HancoHandGroundTruth:
    """Unpack the physical 167-value hand row into named fields."""
    payload = np.asarray(hand, dtype=np.float32).reshape(HAND_PAYLOAD_SIZE)
    return {
        "is_right": bool(payload[0]),
        "joint2d": payload[1:43].reshape(NUM_JOINTS, 2),
        "joint3d": payload[43:106].reshape(NUM_JOINTS, 3),
        "mano_pose": payload[106:154].reshape(MANO_POSE_SIZE),
        "mano_shape": payload[154:164].reshape(MANO_SHAPE_DIM),
        "mano_trans": payload[164:167].reshape(3),
    }


def _read_string_table(store: H5ReadOnlyStore, path: str) -> tuple[str, ...]:
    values = np.asarray(store.read(path, asstr=True))
    if values.ndim != 1 or values.shape[0] == 0:
        raise ValueError(f"{path} must be a non-empty one-dimensional string table")
    return tuple(str(value) for value in values.tolist())
