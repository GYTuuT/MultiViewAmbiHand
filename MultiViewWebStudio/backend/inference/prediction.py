"""Run Swarm on one time-ordered view and hand slot at a time."""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import torch

from common.kinematics import flip_mano_pose
from common.utils.geometry.rotation_conversions import matrix_to_quaternion
from common.utils.io.h5_store import (
    DatasetCreationOptions,
    H5ReadWriteStore,
    atomic_replace_h5,
    open_h5_readonly,
)
from PerViewMethods.AmbiHypoHandSwarm.factory import (
    create_heatmap_trans,
    create_pose_dynamics,
)
from PerViewMethods.AmbiHypoHandSwarm.HeatmapTrans.estimator import HeatmapTrans
from PerViewMethods.AmbiHypoHandSwarm.PoseDynamics.estimator import PoseDynamics
from PerViewMethods.AmbiHypoHandSwarm.PoseDynamics.frame_pose import (
    project_weak_perspective,
)
from PerViewMethods.AmbiHypoHandSwarm.PoseDynamics.memory import MotionMemory
from ProjectPathManager import PROJECT_PATH_MANAGER

from ..run import Capture
from .crop import CROP_SIZE, crop_hand

__all__ = ["POSE_WEIGHTS", "HEATMAP_WEIGHTS", "POSE_COUNT", "predict"]

_MODEL_DIR = (
    PROJECT_PATH_MANAGER.repo_root
    / "checkpoints/PerViewMethods/AmbiHypoHandSwarm-VitLarge"
)
POSE_WEIGHTS = _MODEL_DIR / "PoseDynamics-261201173600/model_weights.pt"
HEATMAP_WEIGHTS = _MODEL_DIR / "HeatmapTrans-261128200853/model_weights.pt"
POSE_COUNT = 30
_CHUNK = 8
_HEATMAP_SIZE = 64


def _quats(matrices: torch.Tensor, is_right: bool) -> np.ndarray:
    if not is_right:
        matrices = cast(torch.Tensor, flip_mano_pose(matrices, "rmt"))
    return matrix_to_quaternion(matrices).cpu().numpy()


def _track_spans(
    segments: np.ndarray,
    observation_valid: np.ndarray,
    times: np.ndarray,
    gap_s: float,
):
    active = np.flatnonzero(observation_valid)
    if not len(active):
        return
    splits = (
        np.flatnonzero(
            (np.diff(segments[active]) != 0) | (np.diff(times[active]) > gap_s)
        )
        + 1
    )
    for span in np.split(active, splits):
        yield int(span[0]), int(span[-1]) + 1


def _load_model(
    is_pose: bool, pose_weights: Path, heatmap_weights: Path, target: torch.device
) -> PoseDynamics | HeatmapTrans:
    model = (
        create_pose_dynamics(
            backbone_type="vit_large", pretrained_backbone_source=None, flow_steps=3
        )
        if is_pose
        else create_heatmap_trans(
            backbone_type="vit_large",
            pretrained_backbone_source=None,
            heatmap_decode_backend="python",
        )
    )
    model.load_state_dict(
        torch.load(
            pose_weights if is_pose else heatmap_weights,
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
    )
    model.to(target).eval()
    return model


def _create_datasets(
    store: H5ReadWriteStore, valid: np.ndarray, is_pose: bool
) -> None:
    pose_fields = {
        "frame_pose_camera": (16, 4),
        "pose_samples_camera": (POSE_COUNT, 16, 4),
        "mano_betas": (10,),
        "sample0_joints_crop_px": (21, 2),
        "root_delta_camera": (4,),
        "finger_root_delta": (15, 4),
    }
    heatmap_fields = {
        "joint_crop_px": (21, 2),
        "confidence": (21,),
        "depth_m": (),
        "root_camera_m": (3,),
    }
    fields = {
        "image_to_crop": (3, 3),
        "crop_K": (3, 3),
        **(pose_fields if is_pose else heatmap_fields),
    }
    counts = valid.shape
    store.create_dataset("valid", data=valid)
    for name, shape in fields.items():
        store.create_dataset(name, shape=(*counts, *shape), dtype=np.float32)
    if is_pose:
        store.create_dataset("pair_valid", shape=counts, dtype=np.bool_)
    else:
        store.create_dataset(
            "heatmap_u8",
            shape=(*counts, 21, _HEATMAP_SIZE, _HEATMAP_SIZE),
            dtype=np.uint8,
            options=DatasetCreationOptions(
                compression="lzf", chunks=(1, 1, 1, 21, _HEATMAP_SIZE, _HEATMAP_SIZE)
            ),
        )


def _crop_chunk(
    capture: Capture,
    view: int,
    start: int,
    boxes_xyxy: np.ndarray,
    view_valid: np.ndarray,
    camera_k: np.ndarray,
    is_right: bool,
    target: torch.device,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    images = np.zeros((len(view_valid), CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
    image_to_crop = np.zeros((len(view_valid), 3, 3), dtype=np.float32)
    crop_k = np.broadcast_to(camera_k.astype(np.float32), image_to_crop.shape).copy()
    for i in np.flatnonzero(view_valid):
        images[i], image_to_crop[i], crop_k[i] = crop_hand(
            capture.image(start + int(i), view), boxes_xyxy[i], camera_k, is_right
        )
    crops = torch.from_numpy(images).to(target).permute(0, 3, 1, 2).float().div_(255)
    return crops, image_to_crop, crop_k


def _pose_chunk(
    model: PoseDynamics,
    crops: torch.Tensor,
    view_valid: np.ndarray,
    is_right: bool,
    state: MotionMemory | None,
) -> tuple[dict[str, np.ndarray], MotionMemory]:
    observed = torch.from_numpy(view_valid).to(crops.device)
    frame, motion, state = model.forward_chunk(
        crops[None],
        torch.tensor([not is_right], device=crops.device),
        torch.ones_like(observed[None]),
        observed[None],
        state=state,
        num_pose_samples=POSE_COUNT,
    )
    sample0_px = project_weak_perspective(
        frame["joint_samples_m"][0, :, 0], frame["weak_camera"][0]
    )
    return {
        "frame_pose_camera": _quats(frame["mano_pose"][0], is_right),
        "pose_samples_camera": _quats(frame["pose_samples"][0], is_right),
        "mano_betas": frame["mano_betas"][0].cpu().numpy(),
        "sample0_joints_crop_px": sample0_px.cpu().numpy(),
        "root_delta_camera": _quats(motion["root_delta"][0], is_right),
        "finger_root_delta": _quats(
            motion["finger_root_relative_delta"][0], is_right
        ),
        "pair_valid": motion["pair_valid"][0].cpu().numpy(),
    }, state


def _heatmap_chunk(
    model: HeatmapTrans, crops: torch.Tensor, crop_k: np.ndarray, is_right: bool
) -> dict[str, np.ndarray]:
    heat = model.predict_frame(crops, torch.from_numpy(crop_k).to(crops.device))
    root_camera = heat["pred_trans"][:, 0].clone()
    if not is_right:
        root_camera[:, 0] *= -1
    return {
        "joint_crop_px": heat["pred_hm_j2d"].cpu().numpy(),
        "confidence": heat["pred_hm_cfd"].cpu().numpy(),
        "depth_m": heat["pred_depth"][:, 0].cpu().numpy(),
        "root_camera_m": root_camera.cpu().numpy(),
        "heatmap_u8": heat["pred_hm"]
        .clamp(0, 1)
        .mul(255)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy(),
    }


@torch.inference_mode()
def predict(
    capture: Capture,
    stage: str,
    detection_path: Path,
    destination: Path,
    device: str,
    progress: Callable[[str], None],
    pose_weights: Path = POSE_WEIGHTS,
    heatmap_weights: Path = HEATMAP_WEIGHTS,
    *,
    progress_fraction: Callable[[float], None] | None = None,
) -> None:
    """Write one Swarm branch on the detection run's (T,V,2) grid.

    Pose sample 0 uses the pose model's weak camera in canonical crop
    pixels. Heatmaps use the same canonical crops. Rotations and root
    translations use the physical optical camera, wxyz and metres.
    """
    is_pose = stage == "pose"
    k, _ = capture.matrices
    with open_h5_readonly(detection_path) as detection:
        valid = detection.read("slots/valid")
        boxes = detection.read("slots/bbox_xyxy")
        segments = detection.read("slots/segment_id")
    _, num_views, num_sides = valid.shape
    target = torch.device(device)
    cuda_devices = (
        [target.index if target.index is not None else torch.cuda.current_device()]
        if target.type == "cuda"
        else []
    )
    with (
        torch.random.fork_rng(devices=cuda_devices),
        atomic_replace_h5(destination) as store,
    ):
        _create_datasets(store, valid, is_pose)
        if not valid.any():
            return
        model = _load_model(is_pose, pose_weights, heatmap_weights, target)
        torch.default_generator.manual_seed(43)
        if cuda_devices:
            torch.cuda.default_generators[cuda_devices[0]].manual_seed(43)

        times = capture.camera_seconds
        gap_s = max(0.3, 2.5 / float(capture.rate))
        for v in range(num_views):
            for side in range(num_sides):
                is_right = bool(side)
                track_valid = valid[:, v, side]
                for first, stop in _track_spans(
                    segments[:, v, side], track_valid, times[:, v], gap_s
                ):
                    state = None
                    for start in range(first, stop, _CHUNK):
                        end = min(start + _CHUNK, stop)
                        view_valid = track_valid[start:end]
                        time_selection = (slice(start, end), v, side)
                        crops, image_to_crop, crop_k = _crop_chunk(
                            capture,
                            v,
                            start,
                            boxes[start:end, v, side],
                            view_valid,
                            k[v],
                            is_right,
                            target,
                        )
                        payload = {"image_to_crop": image_to_crop, "crop_K": crop_k}
                        if isinstance(model, PoseDynamics):
                            predictions, state = _pose_chunk(
                                model, crops, view_valid, is_right, state
                            )
                            payload.update(predictions)
                        elif view_valid.any():
                            payload.update(
                                _heatmap_chunk(model, crops, crop_k, is_right)
                            )
                        for name, values in payload.items():
                            values[~view_valid] = 0
                            store.write(name, values, time_selection, flush=False)
                progress(
                    f"单视角估计 · {capture.names[v]} · {'右手' if is_right else '左手'}"
                )
                if progress_fraction is not None:
                    progress_fraction(
                        (v * num_sides + side + 1) / (num_views * num_sides)
                    )
