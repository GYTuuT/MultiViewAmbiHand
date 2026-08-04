"""PyTorch OakInk frame wrapper with one sample per annotated hand slot.

OakInk leaf frames may contain ``hand_0`` and ``hand_1``. The wrapper creates a
separate pseudo-frame domain so single-hand networks receive one sample for each
present slot while the reader and index retain native leaf-frame semantics.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from common.training import (
    AugmentPipeline,
    AugmentState,
    ColorOp,
    CropResizeOp,
    GeometricOp,
    NoiseOp,
)
from common.training.dataprocessing.augmentation import AugmentOp
from common.utils import RotationCvt, inverse_perspective_projection

from .dataset_index import OakInkDatasetIndex, normalize_split_protocol
from .dataset_reader_h5 import (
    MANO_POSE_DIM,
    OakInkGroundTruth,
    OakInkGroundTruthReader,
    open_oakink_ground_truth_reader,
)
from .frame_ops import (
    compute_joint_validity,
    project_camera_points,
    transform_object_vertices,
)

_DEFAULT_IMAGE_HW = (480, 848)


class OakInkFrameDataset(Dataset[dict[str, torch.Tensor]]):
    """Provide model-ready single-hand pseudo-frames from OakInk leaf frames.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        OakInk root containing source images and the default H5 directory.
    mode : str
        ``train``, ``val``, or ``test`` split name.
    resolution : int, default=256
        Square model-input resolution in pixels.
    flip_left_hand : bool, default=True
        Mirror left hands into a right-hand image convention.
    num_hypotheses : int, default=100
        Number of repeated complete GT pose hypotheses.
    bbox_expansion : float, default=1.5
        Crop expansion relative to the projected joint bounding box.
    augment_pipeline : collections.abc.Sequence[str]
        Training-only augmentation operation names.
    annotation_h5_path : str or pathlib.Path or None, default=None
        Exact compact or packed GroundTruth path. ``None`` selects packed.
    split_dir : str or pathlib.Path or None, default=None
        Directory containing ``sp1`` and ``sp2`` split subdirectories.
    split_protocol : str, default="sp2"
        ``sp1``/``sp2`` or official ``split1``/``split2`` alias.
    decimation : int or None, default=None
        Optional positive stride over split-local leaf frames.

    Attributes
    ----------
    reader : OakInkGroundTruthReader
        Global native annotation and RGB reader.
    index : OakInkDatasetIndex
        Protocol split view over leaf frames.
    pseudo_frame_table : numpy.ndarray
        ``(pseudo_idx, 2)`` rows of ``(sample_idx, hand_idx)``. Shape: (P, 2).

    Notes
    -----
    ``sample_idx`` belongs to the leaf-frame index. ``pseudo_idx`` belongs to
    this dataset and identifies exactly one hand slot.
    """

    def __init__(
        self,
        data_dir: str | Path,
        mode: str,
        resolution: int = 256,
        flip_left_hand: bool = True,
        num_hypotheses: int = 100,
        bbox_expansion: float = 1.5,
        augment_pipeline: Sequence[str] = ("geometric", "color", "noise"),
        annotation_h5_path: str | Path | None = None,
        split_dir: str | Path | None = None,
        split_protocol: str = "sp2",
        decimation: int | None = None,
    ) -> None:
        super().__init__()
        if mode not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported OakInk mode: {mode!r}")
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if num_hypotheses <= 0:
            raise ValueError(
                f"num_hypotheses must be positive, got {num_hypotheses}"
            )
        if decimation is not None and decimation <= 0:
            raise ValueError(f"decimation must be positive, got {decimation}")

        dataset_root = Path(data_dir)
        annotation_path = (
            Path(annotation_h5_path)
            if annotation_h5_path is not None
            else dataset_root / "H5Annotation" / "OakInk_GroundTruth_packed.h5"
        )
        split_root = (
            Path(split_dir)
            if split_dir is not None
            else annotation_path.parent / "splits"
        )
        protocol = normalize_split_protocol(split_protocol)
        reader = open_oakink_ground_truth_reader(annotation_path, dataset_root)
        dataset_index = OakInkDatasetIndex.from_split(
            annotation_path,
            split_root / protocol / f"{mode}.txt",
            split_protocol=protocol,
            split=mode,
        )
        if decimation is not None:
            dataset_index = dataset_index.select(
                np.arange(0, len(dataset_index), decimation, dtype=np.int64)
            )
        if (
            reader.annotation_h5_path.resolve()
            != dataset_index.annotation_h5_path.resolve()
        ):
            raise ValueError("OakInk reader and index must reference the same HDF5")

        self.reader: OakInkGroundTruthReader = reader
        self.index = dataset_index
        self.mode = mode
        self.resolution = resolution
        self.flip_left_hand = flip_left_hand
        self.num_hypotheses = num_hypotheses
        self.bbox_expansion = bbox_expansion
        self.pseudo_frame_table = _build_pseudo_frame_table(
            dataset_index.frame_hand_mask
        )

        augment_ops: list[AugmentOp[Any]] = [
            CropResizeOp((resolution, resolution), bbox_expansion)
        ]
        operation_names = augment_pipeline if mode == "train" else ()
        for operation_name in operation_names:
            if operation_name == "geometric":
                augment_ops.append(GeometricOp(probability=0.50))
            elif operation_name == "color":
                augment_ops.append(ColorOp(probability=0.50))
            elif operation_name == "noise":
                augment_ops.append(NoiseOp(probability=0.25))
            else:
                raise ValueError(f"Unknown augmentation operation: {operation_name}")
        self.frame_augment_pipeline = AugmentPipeline(augment_ops)

    def __len__(self) -> int:
        """Return the number of single-hand pseudo-frames."""
        return len(self.pseudo_frame_table)

    def __getitem__(self, pseudo_idx: int) -> dict[str, torch.Tensor]:
        """Load and tensorize one model-ready single-hand pseudo-frame.

        The wrapper resolves the hand slot before applying the configured image
        pipeline, so repeated GT hypotheses and root depth remain aligned with
        the transformed image geometry. OakInk has no source joint-visibility
        annotation, so the result does not synthesize ``joint_vis``.

        Parameters
        ----------
        pseudo_idx : int
            Single-hand row in ``pseudo_frame_table``.

        Returns
        -------
        dict[str, torch.Tensor]
            Float32 image and geometry tensors plus bool ``is_right``,
            ``joint_valid``, and ``hand_valid``. Image shape:
            ``(3, resolution, resolution)`` with values scaled by ``1/255``.

        Raises
        ------
        IndexError
            If ``pseudo_idx`` is outside the pseudo-frame domain.
        ValueError
            If stored/indexed hand slots disagree or transformation invariants
            fail.
        """
        frame_data = self.fetch_frame_data(pseudo_idx, get_img=True, get_obj=False)
        frame_data = self.apply_transform_pipeline(
            frame_data, flip_left_hand=self.flip_left_hand
        )
        dtype = torch.float32
        mano_rmt = RotationCvt.rvc_2_rmt(
            torch.from_numpy(frame_data["mano_rvc"])
        ).to(dtype=dtype)
        multi_rvc = np.repeat(
            frame_data["mano_rvc"][None], self.num_hypotheses, axis=0
        )
        multi_rmt = RotationCvt.rvc_2_rmt(
            torch.from_numpy(multi_rvc).to(dtype=dtype)
        ).reshape(self.num_hypotheses, MANO_POSE_DIM, 3, 3)
        multi_depth = np.repeat(
            frame_data["joint3d"][None, :1, 2], self.num_hypotheses, axis=0
        )

        return {
            "image": torch.from_numpy(frame_data["img"])
            .permute(2, 0, 1)
            .to(dtype=dtype)
            / 255.0,
            "is_right": torch.tensor(frame_data["is_right"], dtype=torch.bool),
            "joint_valid": torch.from_numpy(frame_data["joint_valid"]),
            "hand_valid": torch.tensor(True, dtype=torch.bool),
            "root_rmt": mano_rmt[:1],
            "hand_rmt": mano_rmt[1:],
            "multi_rmt": multi_rmt,
            "multi_depth": torch.from_numpy(multi_depth).to(dtype=dtype),
            "hand_shape": torch.from_numpy(frame_data["mano_shape"]).to(dtype=dtype),
            "hand_trans": torch.from_numpy(frame_data["joint3d"][0]).to(dtype=dtype),
            "root_depth": torch.from_numpy(frame_data["joint3d"][0, 2:]).to(
                dtype=dtype
            ),
            "joint3d": torch.from_numpy(frame_data["joint3d"]).to(dtype=dtype),
            "joint2d": torch.from_numpy(frame_data["joint2d"]).to(dtype=dtype),
            "proj_K": torch.from_numpy(frame_data["proj_K"]).to(dtype=dtype),
            "image_size": torch.tensor(
                [self.resolution, self.resolution], dtype=dtype
            ),
        }

    def fetch_frame_data(
        self, pseudo_idx: int, get_img: bool = True, get_obj: bool = False
    ) -> dict[str, Any]:
        """Assemble one single-hand pseudo-frame before image transforms.

        The pseudo index is mapped to a split-local leaf sample and hand slot,
        then to the global reader row. Image-space joints and validity are
        derived here rather than persisted by the native reader. Requiring the
        index mask to equal the payload hand set prevents pseudo-frame identity
        from silently selecting stale metadata.

        Parameters
        ----------
        pseudo_idx : int
            Single-hand row in ``pseudo_frame_table``.
        get_img : bool, default=True
            Include the source RGB uint8 HWC image as ``img``.
        get_obj : bool, default=False
            Include the validated canonical object mesh transformed into camera
            space, together with its identity and faces.

        Returns
        -------
        dict[str, Any]
            Mutable NumPy frame data in source-image coordinates. Continuous
            annotation arrays use float32.

        Raises
        ------
        IndexError
            If ``pseudo_idx`` is outside the pseudo-frame domain.
        ValueError
            If the index hand mask differs from the frame payload.
        """
        sample_idx, hand_idx = self.pseudo_frame_identity(pseudo_idx)
        annotation_idx = self.index.annotation_index(sample_idx)
        ground_truth = self.reader.read_ground_truth(annotation_idx)
        image = self.reader.read_image(annotation_idx) if get_img else None
        expected_hand_keys = {
            f"hand_{hand_slot}"
            for hand_slot in np.flatnonzero(
                self.index.frame_hand_mask[sample_idx]
            ).tolist()
        }
        actual_hand_keys = set(ground_truth["hands"])
        if actual_hand_keys != expected_hand_keys:
            raise ValueError(
                "OakInk frame_hand_mask disagrees with frame payload at "
                f"sample_idx={sample_idx}: expected={sorted(expected_hand_keys)}, "
                f"actual={sorted(actual_hand_keys)}"
            )
        hand_key = f"hand_{hand_idx}"
        frame_data = _assemble_hand_frame_data(ground_truth, hand_key, image)
        if get_obj:
            obj = ground_truth["obj"]
            model = self.reader.read_object_model(obj["object_id"])
            frame_data["object_index"] = obj["object_index"]
            frame_data["object_id"] = obj["object_id"]
            frame_data["obj_transform"] = obj["transform"].copy()
            frame_data["obj_verts"] = transform_object_vertices(
                model["verts"], obj["transform"]
            )
            frame_data["obj_faces"] = model["faces"].copy()
        return frame_data

    def pseudo_frame_identity(self, pseudo_idx: int) -> tuple[int, int]:
        """Return ``(sample_idx, hand_idx)`` for one pseudo-frame."""
        if pseudo_idx < 0 or pseudo_idx >= len(self):
            raise IndexError(
                f"pseudo_idx {pseudo_idx} out of range [0, {len(self)})"
            )
        sample_idx, hand_idx = self.pseudo_frame_table[pseudo_idx]
        return int(sample_idx), int(hand_idx)

    @property
    def sequence_frame_indices(self) -> tuple[NDArray[np.int64], ...]:
        """Group pseudo indices by sequence, view, and hand slot over time."""
        groups: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
        for pseudo_idx, (sample_idx, hand_idx) in enumerate(self.pseudo_frame_table):
            seq_idx, view_idx, frame_idx = self.index.frame_indexmap[sample_idx]
            groups.setdefault(
                (int(seq_idx), int(view_idx), int(hand_idx)), []
            ).append((int(frame_idx), pseudo_idx))
        return tuple(
            _freeze_int64(
                np.asarray(
                    [pseudo_idx for _frame_idx, pseudo_idx in sorted(groups[key])],
                    dtype=np.int64,
                )
            )
            for key in sorted(groups)
        )

    def apply_transform_pipeline(
        self,
        frame_data: dict[str, Any],
        flip_left_hand: bool = False,
        *,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """Apply crop, augmentation, and optional handedness normalization.

        The input dictionary is mutated. Geometry changes keep root depth while
        reprojecting its x/y camera coordinates through the updated intrinsics.
        Horizontal mirroring maps discrete pixel centers with ``x' = W - 1 - x``.

        Parameters
        ----------
        frame_data : dict[str, Any]
            Source-image hand data returned by :meth:`fetch_frame_data`.
        flip_left_hand : bool, default=False
            Mirror a left-hand sample into the right-hand image convention.
        rng : numpy.random.Generator | None, default=None
            Explicit augmentation generator. ``None`` creates an independent
            generator, preserving stochastic training behavior.

        Returns
        -------
        dict[str, Any]
            The same dictionary with model-space image and geometry fields.

        Side Effects
        ------------
        Mutates and returns ``frame_data`` and advances ``rng`` when supplied.
        """
        frame_state_before_aug = AugmentState(
            image=frame_data["img"],
            pts2d=frame_data["joint2d"],
            pts3d=frame_data["joint3d"],
            cam_K=frame_data["camera_K"],
            global_rotation=RotationCvt.rvc_2_rmt(frame_data["mano_rvc"][0]),
            rng=np.random.default_rng() if rng is None else rng,
        )
        frame_state_after_aug = self.frame_augment_pipeline.run(
            frame_state_before_aug
        )
        if (
            frame_state_after_aug.pts2d is None
            or frame_state_after_aug.pts3d is None
        ):
            raise ValueError("Augment pipeline must preserve 2D/3D joints")
        if (
            frame_state_after_aug.cam_K is None
            or frame_state_after_aug.global_rotation is None
        ):
            raise ValueError(
                "Augment pipeline must preserve intrinsics and root rotation"
            )

        geometric_augmented = (
            frame_state_after_aug.extras.get("geometric_transform") is not None
        )
        frame_data["img"] = frame_state_after_aug.image
        frame_data["joint2d"] = frame_state_after_aug.pts2d
        frame_data["joint3d"] = frame_state_after_aug.pts3d
        frame_data["proj_K"] = frame_state_after_aug.cam_K
        frame_data["mano_rvc"][0] = RotationCvt.rmt_2_rvc(
            frame_state_after_aug.global_rotation
        )

        if geometric_augmented:
            root_3d = inverse_perspective_projection(
                frame_data["joint2d"][None, :1],
                frame_data["joint3d"][None, :1, 2:],
                frame_data["proj_K"][None],
            ).reshape(1, 3)
            frame_data["joint3d"] = (
                frame_data["joint3d"] - frame_data["joint3d"][:1] + root_3d
            )

        if flip_left_hand and not frame_data["is_right"]:
            frame_data["img"] = cv2.flip(frame_data["img"], 1)
            image_width = frame_data["img"].shape[1]
            frame_data["joint2d"][:, 0] = (
                image_width - 1 - frame_data["joint2d"][:, 0]
            )
            frame_data["joint3d"][:, 0] *= -1
            frame_data["mano_rvc"][..., 1:] *= -1
            frame_data["proj_K"][0, 2] = image_width - 1 - frame_data["proj_K"][0, 2]
        frame_data["joint_valid"] = compute_joint_validity(
            frame_data["joint3d"], frame_data["joint2d"], frame_data["img"].shape[:2]
        )
        return frame_data


def _assemble_hand_frame_data(
    ground_truth: OakInkGroundTruth, hand_key: str, image: NDArray[np.uint8] | None
) -> dict[str, Any]:
    hand = ground_truth["hands"][hand_key]
    camera = ground_truth["camera"]
    joint3d = hand["joint3d"].copy()
    joint2d = project_camera_points(joint3d, camera["intrinsics"])
    image_hw = image.shape[:2] if image is not None else _DEFAULT_IMAGE_HW
    frame_data: dict[str, Any] = {
        "joint3d": joint3d,
        "joint2d": joint2d,
        "joint_valid": compute_joint_validity(joint3d, joint2d, image_hw),
        "mano_rvc": hand["mano_pose"].reshape(MANO_POSE_DIM, 3).copy(),
        "mano_shape": hand["mano_shape"].copy(),
        "mano_trans": hand["mano_trans"].copy(),
        "is_right": hand["is_right"],
        "camera_K": camera["intrinsics"].copy(),
        "camera_to_world": camera["camera_to_world"].copy(),
    }
    if image is not None:
        frame_data["img"] = image
    return frame_data


def _build_pseudo_frame_table(
    frame_hand_mask: NDArray[np.bool_],
) -> NDArray[np.int64]:
    table = np.argwhere(frame_hand_mask).astype(np.int64, copy=False)
    table.setflags(write=False)
    return table


def _freeze_int64(value: NDArray[np.integer]) -> NDArray[np.int64]:
    array = np.asarray(value, dtype=np.int64).copy()
    array.setflags(write=False)
    return array
