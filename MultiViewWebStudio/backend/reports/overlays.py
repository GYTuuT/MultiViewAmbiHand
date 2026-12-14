"""Draw hand observations and compose diagnostic frames on calibrated images."""

import math

import cv2
import numpy as np

from ..artifacts import HAND_NAMES
from ..inference.crop import CROP_SIZE

__all__ = [
    "COLORS",
    "FINGER_COLORS_BGR",
    "overlay",
    "report_frame",
    "skeleton",
    "thumbnail",
]

COLORS = ((180, 120, 70), (140, 120, 205))  # OpenCV BGR, left then right.
FINGER_COLORS_BGR = (
    (80, 100, 255),
    (70, 200, 255),
    (100, 230, 90),
    (255, 190, 70),
    (255, 110, 215),
)


def _stroke_px(image: np.ndarray, reference_px: int) -> int:
    return max(1, round(reference_px * image.shape[1] / 640))


def skeleton(
    image: np.ndarray,
    xy: np.ndarray,
    color: tuple[int, int, int] | None = None,
    width: int | None = None,
) -> None:
    """Draw natural-order MANO joints, omitting segments without projection."""
    line_width = _stroke_px(image, 3) if width is None else width
    radius = _stroke_px(image, 4) if width is None else width
    root_radius = _stroke_px(image, 5) if width is None else width + 1
    finite = np.isfinite(xy).all(axis=-1)
    pixels = (
        np.where(finite[:, None], xy, 0)
        .clip(-1_000_000, 1_000_000)
        .round()
        .astype(np.int32)
    )
    for start, finger_color in zip(
        (1, 5, 9, 13, 17), FINGER_COLORS_BGR, strict=True
    ):
        stroke = color or finger_color
        chain = (0, start, start + 1, start + 2, start + 3)
        for left, right in zip(chain[:-1], chain[1:], strict=True):
            if finite[left] and finite[right]:
                cv2.line(
                    image,
                    tuple(pixels[left]),
                    tuple(pixels[right]),
                    stroke,
                    line_width,
                )
        for joint in chain[1:]:
            if finite[joint]:
                cv2.circle(image, tuple(pixels[joint]), radius, stroke, -1)
    if finite[0]:
        cv2.circle(
            image, tuple(pixels[0]), root_radius, color or (255, 255, 255), -1
        )


def thumbnail(image: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    resized = cv2.resize(
        image,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    out = np.full((height, width, 3), (30, 34, 30), np.uint8)
    rh, rw = resized.shape[:2]
    y, x = (height - rh) // 2, (width - rw) // 2
    out[y : y + rh, x : x + rw] = resized
    return out


def _text(image, label, x=10, y=22):
    cv2.putText(
        image,
        label,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (238, 245, 237),
        1,
        cv2.LINE_AA,
    )


def _box_label(image: np.ndarray, label: str, x: int, y: int) -> None:
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.75 * width / 640
    stroke = _stroke_px(image, 2)
    outline = stroke + 2 * _stroke_px(image, 1)
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, scale, outline
    )
    margin = _stroke_px(image, 3)
    above = y - margin - baseline
    text_y = above if above >= text_height + margin else y + margin + text_height
    origin = (
        max(margin, min(x, width - margin - text_width)),
        max(text_height + margin, min(text_y, height - margin - baseline)),
    )
    cv2.putText(
        image, label, origin, font, scale, (30, 30, 30), outline, cv2.LINE_AA
    )
    cv2.putText(
        image, label, origin, font, scale, (248, 248, 248), stroke, cv2.LINE_AA
    )


def _detection_box(image: np.ndarray, box, color: tuple[int, int, int]) -> None:
    x, y, x1, y1 = np.rint(box).astype(int)
    cv2.rectangle(image, (x, y), (x1 - 1, y1 - 1), color, _stroke_px(image, 3))


def _source_joints(hand: dict, field: str) -> np.ndarray:
    inverse = np.linalg.inv(hand["image_to_crop"])
    return hand[field] @ inverse[:2, :2].T + inverse[:2, 2]


def _heatmap_overlay(image: np.ndarray, hands: dict) -> None:
    intensity = np.zeros(image.shape[:2], np.uint8)
    markers = []
    for hand in hands.values():
        if hand is None:
            continue
        if "image_to_crop" in hand:
            response = hand["heatmap_u8"].max(axis=0)
            height, width = response.shape
            cell_to_crop = np.diag([CROP_SIZE / width, CROP_SIZE / height, 1.0])
            cell_to_image = np.linalg.inv(hand["image_to_crop"]) @ cell_to_crop
            projected = cv2.warpAffine(
                response, cell_to_image[:2], image.shape[1::-1]
            )
            np.maximum(intensity, projected, out=intensity)
            points = _source_joints(hand, "joint_crop_px")
        else:
            x0, y0, x1, y1 = hand["box"]
            region = intensity[y0:y1, x0:x1]
            yy, xx = np.ogrid[y0:y1, x0:x1]
            points = np.asarray(hand["heatmap_centers_px"])
            variance = hand["heatmap_sigma_px"] ** 2
            for x, y in points:
                response = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * variance))
                np.maximum(
                    region, np.rint(255 * response).astype(np.uint8), out=region
                )
        markers.extend(points[np.isfinite(points).all(axis=-1)])
    colors = cv2.applyColorMap(intensity, cv2.COLORMAP_TURBO)
    alpha = (0.75 / 255 * intensity.astype(np.float32))[..., None]
    image[:] = np.rint(image * (1 - alpha) + colors * alpha).astype(np.uint8)
    for point in markers:
        cv2.circle(
            image,
            tuple(np.rint(point).astype(int)),
            _stroke_px(image, 2),
            (245, 245, 245),
            -1,
            cv2.LINE_AA,
        )


def overlay(
    image: np.ndarray,
    stage: str,
    obs: dict,
    view: int,
    raw: bool = False,
    *,
    detection_boxes=None,
) -> np.ndarray:
    image = image.copy()
    if stage == "detection" and raw and "raw" in obs:
        for box, points, scores, side in obs["raw"][view]:
            x0, y0, x1, y1 = np.rint(box).astype(int)
            color = COLORS[side]
            cv2.rectangle(
                image, (x0, y0), (x1 - 1, y1 - 1), color, _stroke_px(image, 2)
            )
            for point in points[scores >= 0.5]:
                cv2.circle(
                    image,
                    tuple(np.rint(point).astype(int)),
                    _stroke_px(image, 4),
                    color,
                    -1,
                )
        return image
    hands = obs["views"][view]
    if stage == "heatmap":
        _heatmap_overlay(image, hands)
    for side, name in enumerate(HAND_NAMES):
        hand = hands[name]
        if stage == "detection":
            box = hand["raw_box" if raw else "box"]
            if box:
                _detection_box(image, box, COLORS[side])
                _box_label(
                    image, f"{name[0].upper()} {hand['source']}", box[0], box[1]
                )
        elif stage == "pose" and hand:
            points = (
                _source_joints(hand, "sample0_joints_crop_px")
                if "image_to_crop" in hand
                else np.asarray(hand["candidates_px"][0])
            )
            skeleton(image, points)
    if detection_boxes is not None:
        for side, name in enumerate(HAND_NAMES):
            if hands[name] is not None:
                _detection_box(image, detection_boxes[side], COLORS[side])
    return image


def report_frame(
    images: list[np.ndarray],
    names: list[str],
    stage: str,
    obs: dict,
    index: int,
    seconds: float,
    *,
    demo: bool = True,
) -> np.ndarray:
    tiles = []
    for v, image in enumerate(images):
        if stage == "detection" and "raw" in obs:
            image = overlay(image, stage, obs, v, raw=True)
        tile = thumbnail(
            overlay(image, stage, obs, v) if stage == "detection" else image,
            320,
            158,
        )
        bar = np.full((28, 320, 3), (38, 48, 40), np.uint8)
        _text(bar, f"{v + 1:02}  {names[v]}", y=19)
        if stage == "detection":
            _text(
                bar,
                " / ".join(obs["views"][v][n]["source"] for n in HAND_NAMES),
                116,
                19,
            )
        tiles.append(np.vstack((bar, tile)))
    if stage == "selection":
        tile = np.full((186, 320, 3), (39, 45, 42), np.uint8)
        _text(tile, "3D / reference")
        hands = obs["hands"]
        sketch = {}
        for name in HAND_NAMES:
            if hands[name]["xyz_m"] is not None:
                xyz = np.asarray(hands[name]["xyz_m"])
                sketch[name] = xyz[:, :2] + xyz[:, 2, None] * [0.65, -0.45]
        if sketch:
            points = np.concatenate(list(sketch.values()))
            lower, upper = points.min(axis=0), points.max(axis=0)
            scale = min(
                280 / max(0.04, upper[0] - lower[0]),
                123 / max(0.04, upper[1] - lower[1]),
            )
            for side, name in enumerate(HAND_NAMES):
                if name in sketch:
                    origin = (
                        np.array([0.62 * 0.65, -0.62 * 0.45])
                        if demo
                        else (lower + upper) * 0.5
                    )
                    xy = (sketch[name] - origin) * (720 if demo else scale) + [
                        156,
                        96,
                    ]
                    skeleton(tile, xy, COLORS[side])
                _text(
                    tile,
                    f"{name[0].upper()} {hands[name]['source']}",
                    8 + side * 150,
                    178,
                )
        else:
            _text(tile, "NO 3D ESTIMATE", y=96)
        tiles.append(tile)
    cols = math.ceil(math.sqrt(len(tiles)))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack(
        [np.hstack(tiles[n : n + cols]) for n in range(0, len(tiles), cols)]
    )
    bar = np.full((32, grid.shape[1], 3), (25, 34, 28), np.uint8)
    label = f"MOCK / {stage.upper()}" if demo else stage.upper()
    _text(bar, f"{label}      #{index:04}    {seconds:.3f} s")
    return np.vstack((grid, bar))
