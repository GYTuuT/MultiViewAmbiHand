"""Decode selected hand meshes for video overlays and interactive playback."""

import json
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from common.kinematics.mano import RotMatrixManolayer
from common.utils.geometry.camera_models import PinholeCameraNumpy
from common.utils.geometry.rotation_conversions import quaternion_to_matrix
from common.utils.io.h5_store import open_h5_readonly
from ProjectPathManager import PROJECT_PATH_MANAGER

from ..artifacts import HAND_NAMES, STAGE_FILES
from ..run import Capture

__all__ = [
    "MeshSequence",
    "SelectionMeshRenderer",
    "decode_mesh_sequence",
    "mesh_overlay",
]


@dataclass(frozen=True)
class MeshSequence:
    """Reference-space metres on the sampled frame grid, with left then right."""

    vertices: np.ndarray
    valid: np.ndarray
    faces: tuple[np.ndarray, np.ndarray]
    lower_reference_m: np.ndarray
    upper_reference_m: np.ndarray


def mesh_overlay(
    image: np.ndarray,
    vertices_camera_m: np.ndarray,
    faces: np.ndarray,
    face_colors_bgr: np.ndarray,
    camera_k: np.ndarray,
) -> np.ndarray:
    """Paint flat triangle colors and the silhouette of their visible union."""
    pixels, in_front = PinholeCameraNumpy.project(vertices_camera_m, camera_k)
    visible = in_front[faces].all(axis=1)
    faces = faces[visible]
    if not len(faces):
        return image

    triangles = vertices_camera_m[faces]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    shade = 0.65 + 0.35 * np.abs(normals[:, 2]) / np.maximum(
        np.linalg.norm(normals, axis=1), 1e-12
    )
    face_colors = np.rint(face_colors_bgr[visible] * shade[:, None]).astype(np.uint8)
    height, width = image.shape[:2]
    xy = pixels[faces]
    lower = np.ceil(xy.min(axis=1)).clip([0, 0], [width, height]).astype(int)
    upper = (
        np.floor(xy.max(axis=1)).clip([-1, -1], [width - 1, height - 1]).astype(int)
    )
    inverse_depth = np.zeros((height, width), dtype=np.float64)
    result = image.copy()
    rows, cols = np.ogrid[:height, :width]
    for triangle, lower_px, upper_px, inv_z, color in zip(
        xy, lower, upper, 1 / triangles[:, :, 2], face_colors, strict=True
    ):
        x0, y0 = lower_px
        x1, y1 = upper_px
        if x0 > x1 or y0 > y1:
            continue
        (ax, ay), (bx, by), (cx, cy) = triangle
        area = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(area) < 1e-8:
            continue
        dy = rows[y0 : y1 + 1] - cy
        dx = cols[:, x0 : x1 + 1] - cx
        wa = ((by - cy) * dx + (cx - bx) * dy) / area
        wb = ((cy - ay) * dx + (ax - cx) * dy) / area
        wc = 1 - wa - wb
        # Reciprocal camera depth is linear in screen-space barycentric coordinates.
        pixel_inv_z = wa * inv_z[0] + wb * inv_z[1] + wc * inv_z[2]
        region = inverse_depth[y0 : y1 + 1, x0 : x1 + 1]
        paint = (
            (wa >= -1e-9) & (wb >= -1e-9) & (wc >= -1e-9) & (pixel_inv_z > region)
        )
        region[paint] = pixel_inv_z[paint]
        result[y0 : y1 + 1, x0 : x1 + 1][paint] = color

    foreground = (inverse_depth > 0).astype(np.uint8)
    radius = max(1, round(min(height, width) * 2 / 512))
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    outline = cv2.dilate(foreground, kernel) > foreground
    result[outline] = (30, 30, 30)
    return result


def _demo_vertices(joints_reference_m: np.ndarray) -> np.ndarray:
    """Make a simple surface from the demo's synthetic joint tracks."""
    fingers = joints_reference_m[1:].reshape(5, 4, 3)
    direction = fingers[:, -1] - fingers[:, 0]
    across = np.cross(direction, [0.0, 0.0, 1.0])
    across /= np.linalg.norm(across, axis=-1, keepdims=True)
    offset = across[:, None] * np.array([0.012, 0.010, 0.007, 0.004])[None, :, None]
    strips = np.stack((fingers - offset, fingers + offset), axis=2).reshape(-1, 3)
    return np.vstack((joints_reference_m[0], strips))


def _demo_faces() -> np.ndarray:
    # The palm fan connects the root to the row of finger bases.
    palm = np.r_[0, 1 + 8 * np.arange(5), 34]
    palm_faces = np.column_stack((np.zeros(5, dtype=np.int64), palm[1:-1], palm[2:]))
    segment_faces = (
        np.array([[0, 1, 2], [2, 1, 3]]) + 2 * np.arange(3)[:, None, None]
    )
    finger_faces = segment_faces[None] + (1 + 8 * np.arange(5))[:, None, None, None]
    return np.vstack((palm_faces, finger_faces.reshape(-1, 3)))


def _mano_layers() -> dict[str, RotMatrixManolayer]:
    return {
        side: RotMatrixManolayer(
            str(PROJECT_PATH_MANAGER.mano_model_dir), side, backend="native"
        ).eval()
        for side in HAND_NAMES
    }


def _mano_vertices(
    layer: RotMatrixManolayer,
    pose_wxyz: np.ndarray,
    betas: np.ndarray,
    root_reference_m: np.ndarray,
) -> np.ndarray:
    rotations = quaternion_to_matrix(torch.from_numpy(pose_wxyz))
    mesh, _ = layer(
        rotations[:, :1],
        rotations[:, 1:],
        torch.from_numpy(betas),
        torch.from_numpy(root_reference_m),
    )
    return mesh.numpy()


@torch.inference_mode()
def decode_mesh_sequence(
    selection: Path, count: int, demo: bool, progress: Callable[[int], bool]
) -> MeshSequence | None:
    """Prepare every sampled frame in memory. A false progress callback stops work."""
    layers = {} if demo else _mano_layers()
    faces = (
        layers["left"].faces.numpy() if layers else _demo_faces(),
        layers["right"].faces.numpy() if layers else _demo_faces(),
    )
    vertex_count = max(int(indices.max()) for indices in faces) + 1
    vertices = np.zeros((count, 2, vertex_count, 3), dtype="<f4")
    valid = np.zeros((count, 2), dtype=np.uint8)
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    with (
        open_h5_readonly(selection / STAGE_FILES["selection"])
        if not demo
        else nullcontext() as store
    ):
        for start in range(0, count, 120):
            end = min(start + 120, count)
            if store is None:
                for row in range(start, end):
                    hands = json.loads((selection / f"{row}.json").read_text())[
                        "hands"
                    ]
                    for slot, side in enumerate(HAND_NAMES):
                        joints = hands[side]["xyz_m"]
                        if joints is not None:
                            valid[row, slot] = 1
                            vertices[row, slot] = _demo_vertices(np.asarray(joints))
            else:
                rows = slice(start, end)
                for slot, side in enumerate(HAND_NAMES):
                    mask = store.read(f"{side}/valid", rows).astype(bool)
                    valid[rows, slot] = mask
                    if mask.any():
                        vertices[rows, slot][mask] = _mano_vertices(
                            layers[side],
                            store.read(f"{side}/mano_pose_reference", rows)[mask],
                            store.read(f"{side}/mano_betas", rows)[mask],
                            store.read(f"{side}/root_reference_m", rows)[mask],
                        )
            visible = vertices[start:end][valid[start:end].astype(bool)]
            if len(visible):
                lower = np.minimum(lower, visible.min(axis=(0, 1)))
                upper = np.maximum(upper, visible.max(axis=(0, 1)))
            if not progress(end):
                return None
    if not valid.any():
        lower, upper = np.full(3, -0.1), np.full(3, 0.1)
    return MeshSequence(vertices, valid, faces, lower, upper)


class SelectionMeshRenderer:
    """Decode one mesh per valid hand and reuse it across the captured views."""

    def __init__(self, capture: Capture, demo: bool):
        self.intrinsics, camera_to_reference = capture.matrices
        self.reference_to_camera = np.linalg.inv(camera_to_reference)
        self.layers = {} if demo else _mano_layers()
        self.demo_faces = _demo_faces() if demo else None

    @torch.inference_mode()
    def render(
        self,
        images: list[np.ndarray],
        hands: dict,
        colors_bgr: tuple[tuple[int, int, int], ...],
    ) -> list[np.ndarray]:
        """Overlay selected poses; a hand without a valid result is omitted."""
        vertices, faces, colors = [], [], []
        offset = 0
        for side, color in zip(("left", "right"), colors_bgr, strict=True):
            hand = hands[side]
            if hand["xyz_m"] is None:
                continue
            if self.demo_faces is None:
                layer = self.layers[side]
                hand_vertices_reference_m = _mano_vertices(
                    layer,
                    hand["pose_wxyz"][None],
                    hand["betas"][None],
                    hand["root_reference_m"][None],
                )[0]
                hand_faces = layer.faces.numpy()
            else:
                hand_vertices_reference_m = _demo_vertices(np.asarray(hand["xyz_m"]))
                hand_faces = self.demo_faces
            vertices.append(hand_vertices_reference_m)
            faces.append(hand_faces + offset)
            colors.append(np.broadcast_to(color, (len(hand_faces), 3)))
            offset += len(hand_vertices_reference_m)
        if not vertices:
            return images
        vertices_reference_m = np.concatenate(vertices)
        scene_faces, scene_colors = np.concatenate(faces), np.concatenate(colors)
        return [
            mesh_overlay(
                image,
                vertices_reference_m @ transform[:3, :3].T + transform[:3, 3],
                scene_faces,
                scene_colors,
                k,
            )
            for image, k, transform in zip(
                images, self.intrinsics, self.reference_to_camera, strict=True
            )
        ]
