"""Deterministic bilateral hand fixtures and stage observations for the studio."""

from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from .artifacts import HAND_NAMES
from .capture.calibration import Camera
from .capture.media import probe, video_writer
from .reports.overlays import COLORS, skeleton

__all__ = ["calibrations", "make_demo", "detect", "estimate", "select", "points3d"]


def calibrations(sizes: list[tuple[int, int]]) -> list[Camera]:
    """Create synthetic translated pinhole cameras for the demonstration."""
    output: list[Camera] = []
    for i, (w, h) in enumerate(sizes):
        transform = np.eye(4)
        transform[:2, 3] = (0.045 * np.sin(i * 1.7), 0.025 * np.cos(i * 1.7))
        f = min(w, h) * 1.3
        output.append(
            {
                "K": [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]],
                "camera_to_reference": transform.tolist(),
                "size": [w, h],
            }
        )
    return output


def points3d(t: float, side: int) -> np.ndarray:
    """Return synthetic MANO-natural-order joint positions in reference metres."""
    xs = [-0.041, -0.030, -0.008, 0.015, 0.035]
    lengths = [0.067, 0.096, 0.109, 0.101, 0.081]
    points = [[0.0, 0.054, 0.0]]
    for finger, (x, length) in enumerate(zip(xs, lengths, strict=True)):
        bend = 0.5 + 0.4 * np.sin(t * 3 + finger + side)
        for k in range(4):
            u = k / 3
            points.append(
                [
                    x * (1 + u * 0.7),
                    0.008 - length * u * (1 - 0.22 * bend) + (finger == 0) * 0.023,
                    -0.007 - u**2 * 0.045 * bend,
                ]
            )
    xyz = np.array(points)
    xyz[:, 0] *= 1 if side else -1
    return xyz + [
        (side - 0.5) * 0.18 + 0.022 * np.sin(t * 2 + side),
        0.014 * np.cos(t * 2.6 + side),
        0.62 + 0.02 * np.sin(t + side),
    ]


def _project(points: np.ndarray, camera: Camera) -> np.ndarray:
    c2r = np.asarray(camera["camera_to_reference"])
    camera_xyz = (points - c2r[:3, 3]) @ c2r[:3, :3]
    pixels = camera_xyz @ np.asarray(camera["K"]).T
    return pixels[:, :2] / pixels[:, 2:]


def make_demo(
    folder: Path, frame_rates: tuple[int, int, int, int] = (30, 30, 30, 30)
) -> tuple[list[Path], list[Camera]]:
    """Create four aligned, four-second videos at the specified camera rates."""
    folder.mkdir(parents=True, exist_ok=True)
    w, h = 384, 240
    cameras = calibrations([(w, h)] * 4)
    paths = []
    for v, (camera, fps) in enumerate(zip(cameras, frame_rates, strict=True)):
        path = folder / f"CAM-{v + 1:02}.mp4"
        paths.append(path)
        if path.exists() and probe(path, path.stem).rate == fps:
            continue
        with video_writer(path, Fraction(fps), w, h) as write:
            for i in range(4 * fps):
                img = np.full((h, w, 3), (40 + 3 * v, 47 + 2 * v, 39), np.uint8)
                img[::24] += 5
                img[:, ::24] += 5
                for side, color in enumerate(COLORS):
                    uv = _project(points3d(i / fps, side), camera)
                    palm = uv[[0, 1, 5, 9, 13, 17]].astype(np.int32)
                    cv2.fillConvexPoly(
                        img,
                        cv2.convexHull(palm),
                        tuple(c // 2 for c in color),
                        cv2.LINE_AA,
                    )
                    skeleton(img, uv, color, 5)
                cv2.putText(
                    img,
                    f"CAM {v + 1:02}   {i / fps:05.2f} s",
                    (12, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (190, 199, 194),
                    1,
                    cv2.LINE_AA,
                )
                write(img)
    return paths, cameras


def detect(t: float, elapsed: float, cameras: list[Camera]) -> dict:
    views = []
    for v, camera in enumerate(cameras):
        w, h = camera["size"]
        hands = {}
        for side, name in enumerate(HAND_NAMES):
            uv = _project(points3d(t, side), camera)
            lo = np.maximum(0, np.floor(uv.min(0) - 8)).astype(int)
            hi = np.minimum([w, h], np.ceil(uv.max(0) + 9)).astype(int)
            missing = (side == 0 and v == 1 and 1.2 <= elapsed < 1.5) or (
                side == 1 and 2.2 <= elapsed < 2.3
            )
            filled = missing and side == 0 and elapsed < 1.3
            valid = bool((hi > lo).all() and (not missing or filled))
            box = [*lo.tolist(), *hi.tolist()]
            raw = (
                [box[0] + 1, box[1] + 2, box[2], box[3]]
                if valid and not missing
                else None
            )
            hands[name] = {
                "box": box if valid else None,
                "raw_box": raw,
                "source": "filled"
                if filled and valid
                else "measured"
                if valid
                else "missing",
                "score": 0.93 if raw else None,
            }
        views.append(hands)
    return {"views": views}


def estimate(
    stage: str,
    t: float,
    elapsed: float,
    cameras: list[Camera],
    detection: dict,
    previous: dict | None,
) -> dict:
    views = []
    for v, camera in enumerate(cameras):
        hands = {}
        for side, name in enumerate(HAND_NAMES):
            obs = detection["views"][v][name]
            if obs["box"] is None:
                hands[name] = None
                continue
            uv = _project(points3d(t, side), camera).round(2)
            if stage == "pose":
                alt = uv.copy()
                alt[6:9, 0] += np.array([2, 5, 8])
                hands[name] = {
                    "candidates_px": [uv.tolist(), alt.tolist()],
                    "motion_valid": previous is not None
                    and previous["views"][v][name]["box"] is not None,
                }
            else:
                if v == 1 and side == 0 and 1.5 <= elapsed < 1.9:
                    uv[8] += [14, -5]
                hands[name] = {
                    "box": obs["box"],
                    "heatmap_centers_px": uv.tolist(),
                    "heatmap_sigma_px": max(
                        2.0, min(np.subtract(obs["box"][2:], obs["box"][:2])) * 0.065
                    ),
                    "confidence": [0.91] * 21,
                }
        views.append(hands)
    return {"views": views}


def select(
    t: float, cameras: list[Camera], predictions: dict, candidate: int
) -> dict:
    hands = {}
    for side, name in enumerate(HAND_NAMES):
        xyz = points3d(t, side)
        if candidate:
            xyz[6:9, 0] += [0.002, 0.005, 0.008]
        views = [_project(xyz, cam).round(2).tolist() for cam in cameras]
        eligible = [
            v
            for v, pair in enumerate(predictions["views"])
            if pair[name] is not None
        ]
        errors = [
            float(
                np.linalg.norm(
                    np.array(views[v][0])
                    - predictions["views"][v][name]["heatmap_centers_px"][0]
                )
            )
            for v in eligible
        ]
        hands[name] = {
            "xyz_m": xyz.round(6).tolist(),
            "projections_px": views,
            "views": eligible,
            "source": "observed" if len(eligible) >= 2 else "recovered",
            "candidate": candidate,
            "root_error_px": float(np.median(errors)) if errors else None,
        }
    return {"hands": hands}
