"""Read SynGraspXL image-keyed camera and source-MANO packed annotations."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from common.utils.io import open_h5_readonly, read_image_rgb
from common.utils.io.h5_handle_mixin import ProcessLocalH5HandleMixin

__all__ = [
    "SynGraspXLCameraGroundTruth",
    "SynGraspXLHandGroundTruth",
    "SynGraspXLGroundTruth",
    "SynGraspXLGroundTruthReader",
    "open_syngraspxl_ground_truth_reader",
]


class SynGraspXLCameraGroundTruth(TypedDict):
    """Pixel intrinsics and OpenCV camera-to-centred-scene calibration."""

    intrinsics: NDArray[np.float32]
    camera_to_world: NDArray[np.float32]


class SynGraspXLHandGroundTruth(TypedDict):
    """Right source-MANO truth: natural joints, absolute pose and camera wrist."""

    is_right: bool
    joint2d: NDArray[np.float32]
    joint3d: NDArray[np.float32]
    mano_pose: NDArray[np.float32]
    mano_shape: NDArray[np.float32]
    mano_trans: NDArray[np.float32]


class SynGraspXLGroundTruth(TypedDict):
    """Camera and single-hand annotations independent of packed-vector offsets."""

    camera: SynGraspXLCameraGroundTruth
    hand: SynGraspXLHandGroundTruth


class SynGraspXLGroundTruthReader(ProcessLocalH5HandleMixin):
    """Read one immutable view of the image keys stored in a SynGraspXL H5.

    The H5 image keys define membership and row identity. Both rendering
    models store source-MANO supervision in camera coordinates with absolute
    pose. The H5 and its corresponding JPEG tree supply the reader inputs.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact packed H5 containing JPEG-path groups with camera25/hand167.
    dataset_root : str or pathlib.Path
        Root resolving the complete relative JPEG keys.

    Attributes
    ----------
    frame_names : tuple[str, ...]
        Lexicographically sorted complete JPEG keys. Positions define global
        annotation rows within this H5.
    dataset_root : pathlib.Path
        Root of the associated JPEG tree.

    Notes
    -----
    Initialization lists the JPEG groups directly under each camera group.
    Payload handles open lazily per process and are dropped before pickling.
    Camera-to-world maps into the centred synthetic scene, in metres.
    Hand 3D values use OpenCV camera metres and natural 21-joint order;
    joint2d uses source pixels, pose uses absolute MANO axis angles in radians,
    and mano_trans is the wrist for root-centred MANO decoding.
    """

    def __init__(
        self, annotation_h5_path: str | Path, dataset_root: str | Path
    ) -> None:
        super().__init__(annotation_h5_path)
        self.dataset_root = Path(dataset_root)
        names: list[str] = []
        with open_h5_readonly(self.annotation_h5_path) as store:
            cameras = (
                camera
                for shard in store.get_group("rendered").values()
                for scale in shard.values()
                for object_group in scale.values()
                for sequence in object_group.values()
                for camera in sequence.values()
            )
            for camera in cameras:
                prefix = camera.name.removeprefix("/")
                names.extend(
                    f"{prefix}/{frame}" for frame in camera if frame.endswith(".jpg")
                )
        self.frame_names = tuple(sorted(names))

    def __len__(self) -> int:
        """Return the number of global annotation rows."""
        return len(self.frame_names)

    def frame_name(self, annotation_idx: int) -> str:
        """Resolve a nonnegative global row to its complete JPEG key.

        Parameters
        ----------
        annotation_idx : int
            Position in this reader's frame_names.

        Returns
        -------
        str
            Dataset-root-relative image and H5 frame key.

        Raises
        ------
        IndexError
            If the row is negative or beyond the stored rows.
        """
        if annotation_idx < 0:
            raise IndexError(f"annotation_idx must be nonnegative: {annotation_idx}")
        return self.frame_names[annotation_idx]

    def get_image_path(self, annotation_idx: int) -> Path:
        """Resolve one global row to its JPEG path.

        Parameters
        ----------
        annotation_idx : int
            Global row in frame_names.

        Returns
        -------
        pathlib.Path
            Image path under dataset_root.
        """
        return self.dataset_root / self.frame_name(annotation_idx)

    def read_image(self, annotation_idx: int) -> NDArray[np.uint8]:
        """Read one RGB model-source image, including stored grayscale JPEGs.

        Parameters
        ----------
        annotation_idx : int
            Global annotation row.

        Returns
        -------
        numpy.ndarray
            RGB uint8 data, shape (H, W, 3). Stored grayscale has equal channels.
        """
        return read_image_rgb(self.get_image_path(annotation_idx))

    def read_ground_truth(self, annotation_idx: int) -> SynGraspXLGroundTruth:
        """Decode one camera25/hand167 pair into named source-MANO fields.

        Parameters
        ----------
        annotation_idx : int
            Global annotation row, independent of any selected index view.

        Returns
        -------
        SynGraspXLGroundTruth
            Float32 camera intrinsics (3,3), camera_to_world (4,4), natural
            joint2d (21,2), joint3d (21,3), absolute MANO pose (48,),
            shape (10,) and camera-space wrist (3,), plus boolean is_right.
            Projection does not encode occlusion visibility.
        """
        key = self.frame_name(annotation_idx)
        camera = np.asarray(
            self.h5_handle.read(f"{key}/camera"), dtype=np.float32
        ).reshape(25)
        hand = np.asarray(
            self.h5_handle.read(f"{key}/hand"), dtype=np.float32
        ).reshape(167)
        return {
            "camera": {
                "intrinsics": camera[:9].reshape(3, 3),
                "camera_to_world": camera[9:].reshape(4, 4),
            },
            "hand": {
                "is_right": bool(hand[0]),
                "joint2d": hand[1:43].reshape(21, 2),
                "joint3d": hand[43:106].reshape(21, 3),
                "mano_pose": hand[106:154],
                "mano_shape": hand[154:164],
                "mano_trans": hand[164:167],
            },
        }


def open_syngraspxl_ground_truth_reader(
    annotation_h5_path: str | Path, dataset_root: str | Path
) -> SynGraspXLGroundTruthReader:
    """Open the image-keyed packed reader without source production assets.

    Parameters
    ----------
    annotation_h5_path : str or pathlib.Path
        Exact path of a packed SynGraspXL H5.
    dataset_root : str or pathlib.Path
        Root containing the rendered JPEG paths stored in that H5.

    Returns
    -------
    SynGraspXLGroundTruthReader
        Reader whose sorted frame_names define its global integer rows.
    """
    return SynGraspXLGroundTruthReader(annotation_h5_path, dataset_root)
